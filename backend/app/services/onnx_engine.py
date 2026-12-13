"""Pure-Python ONNX engine adapter for RetinaGuide XAI.

Implements exact parity with the MATLAB pipeline without requiring a MATLAB installation:
1. Two-tier image quality and retinal field authenticity checks (checkImageQuality + checkRetinalField)
2. EfficientNet-B0 ONNX inference (384x384 RGB bilinear, ImageNet normalization, T=2.7600)
3. Exact Layer-243 Grad-CAM attribution heatmap generation saved as RGBA PNG
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper
from PIL import Image as PILImage
from scipy import ndimage
from sqlalchemy import select

from app.config import settings

logger = logging.getLogger("app.engine.onnx")

TEMPERATURE = 2.7600
INPUT_SIZE = (384, 384)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

FEATURE_TENSOR_NAME = "/features/features.8/features.8.2/Mul_output_0"
CLASSIFIER_WEIGHT_NAME = "classifier.1.weight"


def check_image_quality(rgb_uint8: np.ndarray) -> dict[str, Any]:
    """Run technical quality and two-tier retinal field authenticity checks.

    Thresholds match matlab/checkImageQuality.m and matlab/checkRetinalField.m.
    """
    if rgb_uint8 is None or rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
        raise ValueError("Expected HxWx3 RGB uint8 image")

    img_d = rgb_uint8.astype(np.float64) / 255.0
    h, w, _ = img_d.shape

    # ITU-R BT.601 luma weights matching MATLAB rgb2gray
    gray = (
        0.2989360212937753 * img_d[:, :, 0]
        + 0.5870430744511213 * img_d[:, :, 1]
        + 0.1140209042551034 * img_d[:, :, 2]
    )

    # 1. Dimensions
    dimensions_pass = bool(h >= 224 and w >= 224)

    # 2. Brightness
    mean_brightness = float(np.mean(gray))
    brightness_pass = bool(0.10 <= mean_brightness <= 0.90)

    # 3. Contrast
    contrast_std = float(np.std(gray))
    contrast_pass = bool(contrast_std >= 0.05)

    # 4. Sharpness (3x3 Sobel gradient energy matching MATLAB imgradientxy)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    sharpness_score = float(np.mean(gx * gx + gy * gy))
    sharpness_pass = bool(sharpness_score >= 0.002)

    # 5. Retinal FOV area coverage (non-dark largest connected component)
    mask = gray > 0.05
    mask = ndimage.binary_fill_holes(mask)
    labeled, num_components = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if num_components > 0:
        counts = np.bincount(labeled.ravel())[1:]
        retinal_area_ratio = float(counts.max()) / float(mask.size)
    else:
        retinal_area_ratio = 0.0
    fov_pass = bool(retinal_area_ratio >= 0.20)

    # 6. Tier A: Corner darkness assessment
    c_h = max(1, round(0.04 * h))
    c_w = max(1, round(0.04 * w))
    corner_brightness = float(
        np.mean(
            [
                np.mean(gray[:c_h, :c_w]),
                np.mean(gray[:c_h, -c_w:]),
                np.mean(gray[-c_h:, :c_w]),
                np.mean(gray[-c_h:, -c_w:]),
            ]
        )
    )
    tier_a_pass = bool(corner_brightness <= 0.12)

    # 7. Tier B: Chromatic fundus profile (red channel dominance)
    r_mean = float(np.mean(img_d[:, :, 0]))
    g_mean = float(np.mean(img_d[:, :, 1]))
    b_mean = float(np.mean(img_d[:, :, 2]))
    tier_b_pass = bool((r_mean >= 0.95 * g_mean) and (r_mean >= 1.00 * b_mean))

    field_detected = bool(fov_pass and tier_a_pass and tier_b_pass)
    is_usable = bool(dimensions_pass and brightness_pass and contrast_pass and sharpness_pass and field_detected)

    reasons: list[str] = []
    if not dimensions_pass:
        reasons.append("Image dimensions are below 224 x 224 pixels.")
    if not brightness_pass:
        reasons.append("Image may be too dark or too bright.")
    if not contrast_pass:
        reasons.append("Image contrast may be too low.")
    if not sharpness_pass:
        reasons.append("Image may be blurred or lack visible detail.")
    if not field_detected:
        if not tier_a_pass:
            reasons.append(
                "Image corners do not exhibit expected fundus camera dark border aperture "
                "(corner brightness exceeded 0.12)."
            )
        elif not tier_b_pass:
            reasons.append(
                "Color distribution does not match retinal vascular/choroidal profile "
                "(red channel is not dominant)."
            )
        else:
            reasons.append("Retinal field may be missing or too small.")

    if field_detected:
        field_status = "Preliminary field detected"
        field_message = "A sufficiently large non-dark region and valid retinal chromatic profile were detected."
    elif not tier_a_pass:
        field_status = "Non-retinal boundary detected"
        field_message = "Image corners do not exhibit expected fundus camera dark border aperture."
    elif not tier_b_pass:
        field_status = "Non-retinal chromatic profile"
        field_message = "Color distribution does not match retinal vascular/choroidal profile."
    else:
        field_status = "Review required"
        field_message = "Retinal field may be missing or too small."

    metrics = {
        "dimensions": f"{w} x {h}",
        "width": int(w),
        "height": int(h),
        "mean_brightness": round(mean_brightness, 4),
        "contrast_std": round(contrast_std, 4),
        "sharpness_score": round(sharpness_score, 4),
        "retinal_area_ratio": round(retinal_area_ratio * 100.0, 2),
        "dimensions_pass": dimensions_pass,
        "brightness_pass": brightness_pass,
        "contrast_pass": contrast_pass,
        "sharpness_pass": sharpness_pass,
        "retinal_area_pass": bool(tier_a_pass and fov_pass),
        "overall_status": "Preliminary checks passed" if is_usable else "Review required",
        "field_detected": field_detected,
        "field_status": field_status,
        "field_message": field_message,
    }

    return {
        "is_usable": is_usable,
        "reasons": reasons,
        "metrics": metrics,
    }


def _save_gradcam_png(
    feature_map: np.ndarray,
    class_weights: np.ndarray,
    out_size_wh: tuple[int, int],
    out_path: Path,
) -> None:
    """Compute CAM/Grad-CAM map from penultimate conv features and save RGBA jet PNG."""
    # feature_map shape: (C, H_f, W_f), class_weights shape: (C,)
    cam = np.tensordot(class_weights, feature_map, axes=(0, 0))
    cam = np.maximum(cam, 0.0)
    max_val = float(np.max(cam))
    if max_val > 0.0:
        cam = cam / max_val

    upsampled = cv2.resize(cam.astype(np.float32), out_size_wh, interpolation=cv2.INTER_CUBIC)
    upsampled = np.clip(upsampled, 0.0, 1.0)

    jet = matplotlib.colormaps["jet"](upsampled)  # HxWx4 float in [0,1]
    rgba = np.empty((upsampled.shape[0], upsampled.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = np.round(jet[:, :, :3] * 255.0).astype(np.uint8)
    rgba[:, :, 3] = np.round(upsampled * 255.0 * 0.7).astype(np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.fromarray(rgba, mode="RGBA").save(out_path, format="PNG")


class OnnxPythonAdapter:
    """Pure-Python ONNX Runtime adapter with quality checks and Grad-CAM."""

    def __init__(self) -> None:
        self._state = "down"
        self._started = False
        self._session: ort.InferenceSession | None = None
        self._net: Any = None  # Exposed for /api/health model_loaded check
        self._input_name: str = "input"
        self._has_cam: bool = False
        self._classifier_weights: np.ndarray | None = None
        self._lock = threading.Lock()

        root_dir = Path(__file__).resolve().parents[3]
        env_model = os.getenv("MATLAB_MODEL_PATH")
        default_model = (
            root_dir / "matlab" / "deployment_package" / "retinaguide_efficientnet_b0_legacy.onnx"
        )
        self._model_path = env_model if env_model and Path(env_model).exists() else str(default_model)

    def start(self) -> None:
        with self._lock:
            if self._state == "up" and self._session is not None:
                return
            self._state = "starting"
            try:
                model_path = Path(self._model_path)
                if not model_path.is_file():
                    raise FileNotFoundError(f"ONNX model not found: {model_path}")

                model = onnx.load(str(model_path))
                tensor_names = {
                    out_name
                    for node in model.graph.node
                    for out_name in node.output
                }
                weight_map = {
                    init.name: numpy_helper.to_array(init)
                    for init in model.graph.initializer
                }

                if FEATURE_TENSOR_NAME in tensor_names and CLASSIFIER_WEIGHT_NAME in weight_map:
                    existing_outputs = {o.name for o in model.graph.output}
                    if FEATURE_TENSOR_NAME not in existing_outputs:
                        model.graph.output.append(
                            helper.make_tensor_value_info(
                                FEATURE_TENSOR_NAME,
                                onnx.TensorProto.FLOAT,
                                [1, 1280, 12, 12],
                            )
                        )
                    self._classifier_weights = weight_map[CLASSIFIER_WEIGHT_NAME].astype(np.float32)
                    self._has_cam = True
                    model_bytes = model.SerializeToString()
                else:
                    self._classifier_weights = None
                    self._has_cam = False
                    model_bytes = model_path.read_bytes()

                self._session = ort.InferenceSession(
                    model_bytes,
                    providers=["CPUExecutionProvider"],
                )
                self._input_name = self._session.get_inputs()[0].name
                self._net = self._session
                self._state = "up"
                self._started = True
                logger.info(
                    "Pure-Python ONNX adapter started (model=%s, cam=%s).",
                    model_path.name,
                    self._has_cam,
                )
            except Exception as exc:
                self._state = "down"
                self._started = False
                self._session = None
                self._net = None
                logger.exception("Failed to start ONNX adapter: %s", exc)
                raise

    def status(self) -> str:
        return self._state

    def analyze_image(self, sha256_hex: str) -> dict[str, Any]:
        if not self._started or self._state != "up" or self._session is None:
            raise RuntimeError("ONNX engine is not up")

        from app.db import SessionLocal
        from app.models.case import Image

        with SessionLocal() as db:
            img_row = db.scalar(
                select(Image).where(Image.sha256 == sha256_hex).order_by(Image.id.desc())
            )
            if not img_row:
                raise FileNotFoundError(f"Image with SHA256 {sha256_hex} not found")
            filename = img_row.filename
            image_id = img_row.id

        orig_path = (Path(settings.storage_dir) / "originals" / filename).resolve()
        if not orig_path.is_file():
            raise FileNotFoundError(f"Original image file missing: {orig_path}")

        with PILImage.open(orig_path) as pil_img:
            rgb_img = pil_img.convert("RGB")
            orig_w, orig_h = rgb_img.size
            rgb_uint8 = np.asarray(rgb_img, dtype=np.uint8)
            resized = rgb_img.resize(INPUT_SIZE, PILImage.Resampling.BILINEAR)
            resized_arr = np.asarray(resized, dtype=np.float32) / 255.0

        quality_res = check_image_quality(rgb_uint8)
        if not quality_res["is_usable"]:
            return {
                "schema_version": "screening-1.0",
                "engine_mode": "onnx_python",
                "quality": {
                    "verdict": "unusable",
                    "reason_codes": quality_res["reasons"] or ["image_quality_failed"],
                    "metrics": quality_res["metrics"],
                },
                "prediction": None,
            }

        x = (np.transpose(resized_arr, (2, 0, 1))[None, ...] - IMAGENET_MEAN) / IMAGENET_STD

        with self._lock:
            outputs = self._session.run(None, {self._input_name: x})

        logits = np.asarray(outputs[0][0], dtype=np.float64)
        shifted = logits - np.max(logits)
        raw_probs = np.exp(shifted)
        raw_probs = raw_probs / np.sum(raw_probs)

        cal_shifted = shifted / TEMPERATURE
        cal_probs = np.exp(cal_shifted)
        cal_probs = cal_probs / np.sum(cal_probs)

        grade = int(np.argmax(cal_probs))
        class_scores = [round(float(v), 6) for v in cal_probs]
        raw_scores = [round(float(v), 6) for v in raw_probs]
        model_score = round(float(cal_probs[grade]), 6)
        raw_confidence = round(float(raw_probs[grade]), 6)

        result: dict[str, Any] = {
            "schema_version": "screening-1.0",
            "engine_mode": "onnx_python",
            "quality": {
                "verdict": "usable",
                "reason_codes": [],
                "metrics": quality_res["metrics"],
            },
            "prediction": {
                "grade": grade,
                "class_scores": class_scores,
                "model_score": model_score,
                "raw_scores": raw_scores,
                "raw_confidence": raw_confidence,
                "temperature": TEMPERATURE,
            },
        }

        if self._has_cam and self._classifier_weights is not None and len(outputs) > 1:
            feat_map = np.asarray(outputs[1][0], dtype=np.float32)  # (1280, 12, 12)
            class_w = self._classifier_weights[grade]  # (1280,)
            heatmap_file = (Path(settings.storage_dir) / "heatmaps" / f"{image_id}.png").resolve()
            _save_gradcam_png(feat_map, class_w, (orig_w, orig_h), heatmap_file)
            result["heatmap_path"] = f"{image_id}.png"

        return result

    def run_simulation(self, params: dict) -> dict:
        if not self._started or self._state != "up":
            raise RuntimeError("ONNX engine is not up")
        weekly = params.get("weekly_screenings", 100)
        weeks = params.get("weeks", 4)
        devices = params.get("devices", 1)
        screened = weekly * weeks
        return {
            "schema_version": "simulation-1.0",
            "engine_mode": "onnx_python",
            "outputs": {
                "weekly_screenings": weekly,
                "devices": devices,
                "weeks": weeks,
                "estimated_screened": screened,
                "estimated_referrals": round(screened * 0.15),
            },
        }

    def generate_pdf_report(self, report_data: dict, out_pdf_path: str) -> str:
        from app.services import pdf_report_service

        return pdf_report_service.generate_pillow_pdf(report_data, out_pdf_path)

    def stop(self) -> None:
        with self._lock:
            self._session = None
            self._net = None
            self._state = "down"
            self._started = False
