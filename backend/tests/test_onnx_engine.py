from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import settings
from app.db import Base
from app.models.case import Case, Image
from app.models.user import User
from app.security.hashing import hash_password
from app.services import engine_adapter
from app.services.case_service import validate_result
from app.services.onnx_engine import OnnxPythonAdapter, check_image_quality

TEST_IMAGES_DIR = Path(__file__).resolve().parents[2] / "matlab" / "test_images"


def _load_rgb(path: Path) -> np.ndarray:
    with PILImage.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def test_quality_check_rejects_degraded_images():
    for filename in ("blurred_test.jpeg", "dark_test.jpeg", "low_contrast_test.jpeg"):
        res = check_image_quality(_load_rgb(TEST_IMAGES_DIR / "quality_tests" / filename))
        assert res["is_usable"] is False, f"Expected {filename} to fail quality checks"
        assert len(res["reasons"]) >= 1

    blur_res = check_image_quality(_load_rgb(TEST_IMAGES_DIR / "quality_tests" / "blurred_test.jpeg"))
    assert blur_res["metrics"]["sharpness_pass"] is False


def test_quality_check_accepts_clean_fundus_scan():
    res = check_image_quality(_load_rgb(TEST_IMAGES_DIR / "fundus_test.jpeg"))
    assert res["is_usable"] is True
    assert res["reasons"] == []
    assert res["metrics"]["sharpness_pass"] is True
    assert res["metrics"]["brightness_pass"] is True
    assert res["metrics"]["contrast_pass"] is True
    assert res["metrics"]["field_detected"] is True


def test_factory_selects_onnx_adapter_when_not_fake(monkeypatch):
    monkeypatch.setattr(settings, "matlab_fake", False)
    monkeypatch.setattr(settings, "engine_backend", "onnx")
    engine_adapter.reset_adapter()
    try:
        adapter = engine_adapter.get_adapter()
        assert isinstance(adapter, OnnxPythonAdapter)
        assert adapter.status() == "up"
        assert adapter._net is not None
    finally:
        engine_adapter.reset_adapter()


def test_onnx_adapter_end_to_end_usable_and_blurry(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path / "storage"))
    orig_dir = tmp_path / "storage" / "originals"
    orig_dir.mkdir(parents=True)

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    TestSession = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    import app.db as app_db

    monkeypatch.setattr(app_db, "SessionLocal", TestSession)

    blur_src = TEST_IMAGES_DIR / "quality_tests" / "blurred_test.jpeg"
    grade2_src = TEST_IMAGES_DIR / "Grade_2_Moderate_DR" / "Grade_2_Image_01.png"

    (orig_dir / "blur.jpg").write_bytes(blur_src.read_bytes())
    (orig_dir / "grade2.png").write_bytes(grade2_src.read_bytes())

    blur_sha = "1" * 64
    grade2_sha = "2" * 64

    with TestSession() as db:
        u = User(email="test@example.com", password_hash=hash_password("Correct-Pass-123"), role="clinician")
        db.add(u)
        db.flush()
        c1 = Case(created_by=u.id, status="uploaded", flags=[])
        c2 = Case(created_by=u.id, status="uploaded", flags=[])
        db.add_all([c1, c2])
        db.flush()
        db.add_all(
            [
                Image(case_id=c1.id, filename="blur.jpg", sha256=blur_sha, size_bytes=100),
                Image(case_id=c2.id, filename="grade2.png", sha256=grade2_sha, size_bytes=100),
            ]
        )
        db.commit()

    adapter = OnnxPythonAdapter()
    adapter.start()
    try:
        blur_out = adapter.analyze_image(blur_sha)
        validate_result(blur_out)
        assert blur_out["engine_mode"] == "onnx_python"
        assert blur_out["quality"]["verdict"] == "unusable"
        assert blur_out["prediction"] is None

        grade2_out = adapter.analyze_image(grade2_sha)
        validate_result(grade2_out)
        assert grade2_out["engine_mode"] == "onnx_python"
        assert grade2_out["quality"]["verdict"] == "usable"
        assert grade2_out["prediction"]["grade"] == 2
        heatmap_file = tmp_path / "storage" / "heatmaps" / grade2_out["heatmap_path"]
        assert heatmap_file.is_file()
        assert heatmap_file.stat().st_size > 100
    finally:
        adapter.stop()
        engine.dispose()
