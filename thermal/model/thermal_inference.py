"""Production Thermal PV inference & HiResCAM visual-explanation module for SolarShield.

Pipeline per uploaded thermal image:
  1. Layer-1 image sanity & domain-suitability gate:
     - Rejects unreadable, corrupt, blank, too-small, or oversized files.
     - Warns on unusual aspect ratios, out-of-spec resolutions, or high-saturation
       natural RGB images (potential non-PV / visible-light camera input).
  2. Exact deterministic preprocessing matching training (ResizeAndPad + train stats).
  3. Calibrated single-model or Soft Voting Ensemble inference using fitted temperatures.
  4. Layer-2 uncertainty & ensemble-disagreement gate -> review_flag + review_reasons.
  5. HiResCAM visual explanation on the primary model's final conv layer + numbered
     focus-region bounding boxes (#1, #2, #3) & side-by-side comparison panel.
  6. Optional structured AI inspection note (clearly labelled AI-generated, requiring
     qualified inspector review; never invents measurements or unpredicted defects).
"""

from __future__ import annotations

import base64
from collections import deque
from io import BytesIO
import json
import math
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from thermal_augmentations import get_target_hw, get_thermal_eval_transform
from thermal_dataset import NUM_CLASSES
from thermal_models import build_thermal_model, get_hirescam_target_layer

MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = MODEL_DIR / "artifacts" / "thermal_config.json"

THERMAL_CLASS_GUIDANCE: dict[str, dict[str, str]] = {
    "No-Anomaly": {
        "severity": "normal",
        "summary": "No thermal anomaly detected across the module surface.",
        "action": "No immediate intervention required; continue routine scheduled monitoring.",
    },
    "Cell": {
        "severity": "medium",
        "summary": "Localized single-cell thermal elevation detected.",
        "action": "Schedule technician inspection to check for cell degradation, micro-cracks, or solder joint issues.",
    },
    "Cell-Multi": {
        "severity": "high",
        "summary": "Multiple elevated-temperature cells detected across the module.",
        "action": "Prioritize on-site electrical and visual inspection; verify string IV curve and module warranty status.",
    },
    "Cracking": {
        "severity": "high",
        "summary": "Thermal signature consistent with structural or cell cracking.",
        "action": "Inspect module for physical glass/cell fractures and consider EL imaging for confirmation.",
    },
    "Diode": {
        "severity": "high",
        "summary": "Thermal pattern consistent with a single activated or bypassed diode substring.",
        "action": "Inspect junction box and bypass diode; check for partial shading or substring fault.",
    },
    "Diode-Multi": {
        "severity": "critical",
        "summary": "Thermal pattern consistent with multiple activated/faulty bypass diode substrings.",
        "action": "Urgent technician inspection of junction box, wiring, and substring continuity recommended.",
    },
    "Hot-Spot": {
        "severity": "high",
        "summary": "Concentrated single hot-spot thermal signature detected.",
        "action": "Inspect for localized damage, severe soiling, or electrical fault to mitigate fire/degradation risk.",
    },
    "Hot-Spot-Multi": {
        "severity": "critical",
        "summary": "Multiple concentrated hot-spot signatures detected on the module.",
        "action": "High-priority on-site inspection and thermal verification recommended.",
    },
    "Offline-Module": {
        "severity": "critical",
        "summary": "Uniformly elevated thermal profile consistent with an open-circuit or offline module.",
        "action": "Check module connectors, fuses, and string continuity; verify inverter string telemetry.",
    },
    "Shadowing": {
        "severity": "low",
        "summary": "Thermal pattern consistent with external shading across part of the module.",
        "action": "Verify site surroundings for obstructions (poles, buildings, adjacent rows) during inspection.",
    },
    "Soiling": {
        "severity": "low",
        "summary": "Thermal pattern consistent with surface soiling or debris accumulation.",
        "action": "Schedule module cleaning and re-verify thermal profile if energy yield remains reduced.",
    },
    "Vegetation": {
        "severity": "low",
        "summary": "Thermal pattern consistent with vegetation encroachment or shading.",
        "action": "Schedule vegetation trimming/clearing around the affected array row.",
    },
}


class InvalidThermalImageError(ValueError):
    """Raised when an uploaded file fails Layer-1 thermal image sanity checks."""


def _open_image(image_input) -> tuple[Image.Image, int | None]:
    raw_bytes_len = None
    try:
        if isinstance(image_input, Image.Image):
            return image_input.copy(), None
        if isinstance(image_input, (bytes, bytearray)):
            raw_bytes_len = len(image_input)
            with Image.open(BytesIO(image_input)) as img:
                img.load()
                return img.copy(), raw_bytes_len
        if isinstance(image_input, (str, os.PathLike)):
            p = Path(image_input)
            raw_bytes_len = p.stat().st_size if p.is_file() else None
            with Image.open(p) as img:
                img.load()
                return img.copy(), raw_bytes_len
    except Exception as err:
        raise InvalidThermalImageError(f"Could not decode uploaded image: {err}") from err
    raise TypeError("Expected a PIL Image, file path, or image bytes.")


def _pil_to_base64_png(pil_img: Image.Image) -> str:
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def check_thermal_image_sanity(
    img: Image.Image,
    file_size_bytes: int | None,
    limits: dict,
) -> tuple[list[str], dict]:
    """Layer-1 sanity & domain-suitability check. Raises on fatal issues, returns warnings otherwise."""
    max_mb = float(limits.get("max_file_size_mb", 15.0))
    if file_size_bytes is not None and file_size_bytes > max_mb * 1024 * 1024:
        raise InvalidThermalImageError(
            f"Uploaded file exceeds maximum allowed size ({max_mb:.1f} MB)."
        )

    w, h = img.size
    min_w = int(limits.get("min_width", 16))
    min_h = int(limits.get("min_height", 16))
    warnings: list[str] = []
    if w < min_w or h < min_h:
        warnings.append(
            f"Image resolution {w}x{h} is below {min_w}x{min_h}. Treat results with caution."
        )

    gray_arr = np.asarray(img.convert("L"), dtype=np.float32)
    pixel_std = float(gray_arr.std())
    if pixel_std < float(limits.get("min_pixel_std", 3.0)):
        raise InvalidThermalImageError(
            f"Image appears blank or nearly uniform (pixel std={pixel_std:.2f})."
        )

    if not 0.45 <= w / h <= 0.8:
        warnings.append("Thermal expects a portrait crop of one module (24 × 40). Check the capture type and orientation.")

    # Non-blocking domain-suitability warnings
    if w > 512 or h > 512:
        warnings.append(
            f"High-resolution input ({w}x{h}) differs from native RaptorMaps thermal crops (24x40); "
            "verify that this is a cropped single solar module thermal image."
        )
    if img.mode in ("RGB", "RGBA"):
        rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        c_max = rgb.max(axis=2)
        c_min = rgb.min(axis=2)
        sat = np.where(c_max > 1e-5, (c_max - c_min) / np.maximum(c_max, 1e-5), 0.0)
        mean_sat = float(sat.mean())
        # Grayscale thermal images have ~0 saturation; colorful natural photos have high saturation
        if mean_sat > float(limits.get("warn_color_saturation", 0.35)):
            warnings.append(
                f"High color saturation detected (mean_sat={mean_sat:.2f}). If this is a visible-light "
                "RGB photo or non-PV image rather than a grayscale/thermal module crop, results may be unreliable."
            )

    meta = {
        "width": w,
        "height": h,
        "mode": img.mode,
        "pixel_std": round(pixel_std, 2),
    }
    return warnings, meta


def compute_hirescam(
    model: torch.nn.Module,
    model_name: str,
    input_tensor: torch.Tensor,
    target_class: int,
) -> np.ndarray:
    """Compute HiResCAM (element-wise gradient * activation, ReLU) normalized to [0, 1]."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    target_layer = get_hirescam_target_layer(model, model_name)

    def fwd_hook(_module, _inp, out):
        activations.append(out.detach().clone())
        out.register_hook(lambda grad: gradients.append(grad.detach().clone()))

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        inp = input_tensor.clone().detach().requires_grad_(True)
        logits = model(inp)
        score = logits[0, target_class]
        score.backward()

        act = activations[0][0]   # (C, H_f, W_f)
        grad = gradients[0][0]    # (C, H_f, W_f)
        # HiResCAM: element-wise product summed over channels, then ReLU
        cam = F.relu((act * grad).sum(dim=0))
        cam_np = cam.cpu().numpy()
        max_val = float(cam_np.max())
        if max_val > 1e-8:
            cam_np = cam_np / max_val
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np
    finally:
        h_fwd.remove()
        model.zero_grad(set_to_none=True)


def _extract_focus_regions(cam_2d: np.ndarray, threshold: float = 0.45, max_regions: int = 3) -> list[dict]:
    """Extract top connected high-attention regions from a normalized [0, 1] CAM map."""
    h, w = cam_2d.shape
    mask = cam_2d >= threshold
    visited = np.zeros_like(mask, dtype=bool)
    regions = []

    for r in range(h):
        for c in range(w):
            if not mask[r, c] or visited[r, c]:
                continue
            q = deque([(r, c)])
            visited[r, c] = True
            r_min = r_max = r
            c_min = c_max = c
            vals = []
            while q:
                cr, cc = q.popleft()
                vals.append(float(cam_2d[cr, cc]))
                r_min, r_max = min(r_min, cr), max(r_max, cr)
                c_min, c_max = min(c_min, cc), max(c_max, cc)
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        q.append((nr, nc))
            area_frac = len(vals) / float(h * w)
            if area_frac < 0.005:
                continue
            regions.append({
                "bbox_norm": [
                    round(c_min / w, 3),
                    round(r_min / h, 3),
                    round((c_max + 1) / w, 3),
                    round((r_max + 1) / h, 3),
                ],
                "peak_attention": round(max(vals), 3),
                "mean_attention": round(sum(vals) / len(vals), 3),
                "area_fraction": round(area_frac, 3),
            })

    regions.sort(key=lambda x: -x["peak_attention"])
    for idx, reg in enumerate(regions[:max_regions], start=1):
        reg["id"] = idx
    return regions[:max_regions]


def _render_hirescam_visuals(
    gray_img: Image.Image,
    cam_2d: np.ndarray,
    regions: list[dict],
    display_size: tuple[int, int] = (192, 320),
) -> tuple[str, str]:
    """Render HiResCAM overlay and side-by-side comparison panel as base64 PNG strings."""
    w, h = display_size
    base_rgb = gray_img.convert("RGB").resize((w, h), Image.Resampling.BICUBIC)
    cam_img = Image.fromarray((cam_2d * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC)
    cam_norm = np.asarray(cam_img, dtype=np.float32) / 255.0

    heat_rgba = matplotlib.colormaps["inferno"](cam_norm)
    heat_rgb = (heat_rgba[:, :, :3] * 255).astype(np.uint8)
    base_arr = np.asarray(base_rgb, dtype=np.float32)
    blended = np.clip(0.55 * base_arr + 0.45 * heat_rgb.astype(np.float32), 0, 255).astype(np.uint8)
    overlay = Image.fromarray(blended)

    draw = ImageDraw.Draw(overlay)
    for reg in regions:
        x0, y0, x1, y1 = reg["bbox_norm"]
        box = [int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)]
        draw.rectangle(box, outline=(0, 255, 180), width=2)
        draw.text((box[0] + 3, max(0, box[1] - 12)), f"#{reg['id']}", fill=(0, 255, 180))

    gap = 12
    panel = Image.new("RGB", (w * 2 + gap, h), color=(20, 24, 31))
    panel.paste(base_rgb, (0, 0))
    panel.paste(overlay, (w + gap, 0))

    return _pil_to_base64_png(overlay), _pil_to_base64_png(panel)


def build_offline_inspection_note(prediction: dict) -> dict:
    """Deterministic structured inspection note grounded strictly in model outputs."""
    pred_cls = prediction["predicted_class"]
    conf = prediction["calibrated_confidence"]
    info = THERMAL_CLASS_GUIDANCE.get(
        pred_cls,
        {
            "severity": "medium",
            "summary": f"Model classified thermal module as '{pred_cls}'.",
            "action": "Review image with a qualified PV inspector.",
        },
    )
    review_note = (
        f"Flagged for manual review ({'; '.join(prediction['review_reasons'])})."
        if prediction["review_flag"]
        else "Calibrated confidence and model agreement are within normal screening thresholds."
    )
    return {
        "ai_generated": False,
        "requires_inspector_approval": True,
        "source": "structured-rule-template",
        "severity": info["severity"],
        "plain_summary": (
            f"Preliminary prediction: {pred_cls} ({conf:.1%}). Verify the input before interpreting this result."
            if prediction["input_warnings"] else
            f"{info['summary']} (Predicted class: {pred_cls}, calibrated probability: {conf:.1%})."
        ),
        "confidence_note": review_note,
        "recommended_actions": [
            "Verify image type and quality with an inspector before acting on this prediction."
            if prediction["review_flag"] else info["action"],
        ],
        "disclaimer": (
            "Rule-based screening note based on model outputs. "
            "Must be reviewed and approved by a qualified PV inspector before any maintenance decision."
        ),
    }


class ThermalPredictor:
    """Loads frozen Thermal checkpoint(s) once and serves calibrated predictions + HiResCAM."""

    def __init__(self, config_path: Path = DEFAULT_CONFIG_PATH, device: str = "cpu") -> None:
        self.config_path = Path(config_path).resolve()
        self.artifacts_dir = self.config_path.parent
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.device = torch.device(device)

        self.input_mode = self.config["input_mode"]
        self.in_channels = int(self.config["in_channels"])
        self.class_names: list[str] = self.config["class_names"]
        self.eval_tf = get_thermal_eval_transform(
            input_mode=self.input_mode,
            mean=self.config["norm_mean"],
            std=self.config["norm_std"],
        )
        self.limits = self.config.get("image_sanity_limits", {})
        self.thresholds = self.config.get("review_thresholds", {})

        self.models: list[dict] = []
        for entry in self.config["models"]:
            model = build_thermal_model(
                model_name=entry["model_name"],
                num_classes=len(self.class_names),
                in_channels=self.in_channels,
                pretrained=False,
                dropout=float(entry.get("dropout", 0.25)),
            )
            weights_path = self.artifacts_dir / entry["weights_file"]
            state_dict = torch.load(weights_path, map_location=self.device, weights_only=True)
            model.load_state_dict(state_dict)
            model.to(self.device).eval()
            self.models.append({
                "model_name": entry["model_name"],
                "temperature": float(entry["temperature"]),
                "model": model,
            })

        self.primary_xai = next(
            (m for m in self.models if m["model_name"] == self.config.get("primary_xai_model")),
            self.models[0],
        )

    def predict(self, image_input, include_xai: bool = True) -> dict:
        t0 = time.perf_counter()
        raw_img, file_size = _open_image(image_input)
        input_warnings, img_meta = check_thermal_image_sanity(raw_img, file_size, self.limits)

        mode = "L" if self.in_channels == 1 else "RGB"
        converted = raw_img.convert(mode)
        tensor = self.eval_tf(converted).unsqueeze(0).to(self.device)

        member_probs = []
        with torch.no_grad():
            for m in self.models:
                logits = m["model"](tensor)
                probs = F.softmax(logits / m["temperature"], dim=1)[0].cpu().numpy()
                member_probs.append(probs)

        avg_probs = np.mean(member_probs, axis=0)
        ens_temp = float(self.config.get("ensemble_temperature", 1.0))
        if len(member_probs) > 1 and abs(ens_temp - 1.0) > 1e-4:
            log_p = np.log(np.clip(avg_probs, 1e-12, 1.0)) / ens_temp
            log_p -= log_p.max()
            exp_p = np.exp(log_p)
            avg_probs = exp_p / exp_p.sum()
        pred_idx = int(avg_probs.argmax())
        pred_class = self.class_names[pred_idx]
        cal_conf = float(avg_probs[pred_idx])

        # Normalized Shannon entropy in [0, 1]
        entropy = -float(np.sum(avg_probs * np.log(np.clip(avg_probs, 1e-12, 1.0))))
        entropy_ratio = entropy / math.log(len(self.class_names))

        # Ensemble disagreement (max L1/2 total variation distance between members)
        disagreement = 0.0
        if len(member_probs) > 1:
            for i in range(len(member_probs)):
                for j in range(i + 1, len(member_probs)):
                    tv = 0.5 * float(np.abs(member_probs[i] - member_probs[j]).sum())
                    disagreement = max(disagreement, tv)

        review_reasons = []
        if cal_conf < float(self.thresholds.get("min_calibrated_confidence", 0.65)):
            review_reasons.append(f"low calibrated confidence ({cal_conf:.2f})")
        if entropy_ratio > float(self.thresholds.get("max_entropy_ratio", 0.60)):
            review_reasons.append(f"high prediction entropy ({entropy_ratio:.2f})")
        if disagreement > float(self.thresholds.get("max_ensemble_disagreement", 0.30)):
            review_reasons.append(f"ensemble disagreement ({disagreement:.2f})")
        if input_warnings:
            review_reasons.append("input domain/resolution warning")

        prob_dict = {
            cls: round(float(p), 5)
            for cls, p in sorted(zip(self.class_names, avg_probs), key=lambda x: -x[1])
        }

        result: dict = {
            "inspection_mode": "thermal",
            "deployment_mode": self.config.get("deployment_mode", "single_model"),
            "models_used": [m["model_name"] for m in self.models],
            "predicted_class_id": pred_idx,
            "predicted_class": pred_class,
            "calibrated_confidence": round(cal_conf, 5),
            "calibrated_probabilities": prob_dict,
            "entropy_ratio": round(entropy_ratio, 4),
            "ensemble_disagreement": round(disagreement, 4),
            "review_flag": len(review_reasons) > 0,
            "review_reasons": review_reasons,
            "input_warnings": input_warnings,
            "image_metadata": img_meta,
        }

        if include_xai:
            cam_2d = compute_hirescam(
                model=self.primary_xai["model"],
                model_name=self.primary_xai["model_name"],
                input_tensor=tensor,
                target_class=pred_idx,
            )
            regions = _extract_focus_regions(cam_2d)
            target_h, target_w = get_target_hw(self.input_mode)
            overlay_b64, panel_b64 = _render_hirescam_visuals(
                raw_img.convert("L"),
                cam_2d,
                regions,
                display_size=(target_w * 2, target_h * 2),
            )
            result["xai_method"] = "HiResCAM"
            result["xai_model"] = self.primary_xai["model_name"]
            result["focus_regions"] = regions
            result["attention_map_base64"] = overlay_b64
            result["comparison_panel_base64"] = panel_b64

        result["ai_inspection_note"] = build_offline_inspection_note(result)
        result["inference_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return result
