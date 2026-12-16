"""Production EL solar-cell inference & Grad-CAM++ / HiResCAM module for SolarShield.

Matches the trained Model 5 4-model FP16 ensemble (2 x Swin-T + 2 x DINOv3-small)
and returns the exact schema expected by SolarShield's FastAPI backend and React UI.
"""

from __future__ import annotations

import base64
from collections import deque
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

MODEL_DIR = Path(__file__).resolve().parent
EL_DIR = MODEL_DIR.parent
REPO_ROOT = EL_DIR.parent
for p in (str(EL_DIR), str(MODEL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from el_augmentations import (
    DEFAULT_CROP_BORDER,
    DEFAULT_INPUT_MODE,
    get_el_eval_transform,
    get_model_img_size,
    get_tta_tensors,
    trim_cell_border,
)
from el_models import CLASS_NAMES, DINOV3_SPECS, NUM_CLASSES, ORDINAL_LEVELS, build_el_model

DEFAULT_CONFIG_PATH = MODEL_DIR / "artifacts" / "el_config.json"

SEVERITY_BY_CLASS_ID = {
    0: "normal",
    1: "medium",
    2: "high",
}


class InvalidELImageError(ValueError):
    """Raised when an uploaded image fails Layer-1 EL image sanity checks."""


def _load_env_key() -> str | None:
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key.strip()
    for env_path in (MODEL_DIR / ".env", EL_DIR / ".env", REPO_ROOT / ".env"):
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("GEMINI_API_KEY=") and not line.startswith("#"):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    return None


def _open_image(image_input) -> tuple[Image.Image, int | None]:
    raw_len = None
    try:
        if isinstance(image_input, Image.Image):
            return image_input.copy(), None
        if isinstance(image_input, (bytes, bytearray)):
            raw_len = len(image_input)
            with Image.open(BytesIO(image_input)) as img:
                img.load()
                return img.copy(), raw_len
        if isinstance(image_input, (str, os.PathLike)):
            p = Path(image_input)
            raw_len = p.stat().st_size if p.is_file() else None
            with Image.open(p) as img:
                img.load()
                return img.copy(), raw_len
    except Exception as err:
        raise InvalidELImageError(f"Could not decode uploaded image: {err}") from err
    raise TypeError("Expected a PIL Image, file path, or image bytes.")


def _pil_to_png_bytes(pil_img: Image.Image) -> bytes:
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def _load_weights_fp32(weights_path: Path, device: torch.device) -> dict:
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    return {k: v.float() if v.is_floating_point() else v for k, v in state_dict.items()}


def check_el_image_sanity(
    image: Image.Image,
    file_size_bytes: int | None,
    limits: dict,
) -> tuple[Image.Image, list[str], dict]:
    """Validate EL cell upload and return converted RGB image, warnings, and metadata."""
    max_mb = float(limits.get("max_file_size_mb", 15.0))
    if file_size_bytes is not None and file_size_bytes > max_mb * 1024 * 1024:
        raise InvalidELImageError(f"Uploaded file exceeds maximum allowed size ({max_mb:.1f} MB).")

    w, h = image.size
    min_w = int(limits.get("min_width", 32))
    min_h = int(limits.get("min_height", 32))
    if w < min_w or h < min_h:
        raise InvalidELImageError(f"Image resolution {w}x{h} is too small (minimum {min_w}x{min_h}).")

    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    gray_std = float(np.asarray(image.convert("L"), dtype=np.float32).std())

    if float(arr.max() - arr.min()) < 1.0 or gray_std < float(limits.get("min_pixel_std", 3.0)):
        raise InvalidELImageError(f"Uploaded image appears blank or uniform (pixel std={gray_std:.2f}).")

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    color_diff = float(np.mean(np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / 3.0)
    if color_diff > float(limits.get("color_diff_reject", 25.0)):
        raise InvalidELImageError(
            "Uploaded image appears to be a color photo rather than a grayscale EL solar-cell image. "
            "If this is a thermal image, use Thermal Inspection."
        )

    warnings: list[str] = []
    if color_diff > float(limits.get("color_diff_warn", 10.0)):
        warnings.append("mild_color_tint_detected")

    ratio = w / max(h, 1)
    if ratio < float(limits.get("min_aspect_ratio", 0.70)) or ratio > float(limits.get("max_aspect_ratio", 1.40)):
        warnings.append("non_square_aspect_ratio_expected_single_cell")

    meta = {
        "width": w,
        "height": h,
        "mode": image.mode,
        "pixel_std": round(gray_std, 2),
    }
    return rgb, warnings, meta


def _normalized_entropy(probs: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)) / math.log(len(p)))


def _max_pairwise_tv(member_probs: list[np.ndarray]) -> float:
    if len(member_probs) <= 1:
        return 0.0
    max_tv = 0.0
    for i in range(len(member_probs)):
        for j in range(i + 1, len(member_probs)):
            tv = 0.5 * float(np.abs(member_probs[i] - member_probs[j]).sum())
            max_tv = max(max_tv, tv)
    return max_tv


def _grid_zone_name(cx: float, cy: float, size: int) -> str:
    third = size / 3.0
    row = "top" if cy < third else ("middle" if cy < 2 * third else "bottom")
    col = "left" if cx < third else ("center" if cx < 2 * third else "right")
    if row == "middle" and col == "center":
        return "center"
    if row == "middle":
        return f"center-{col}"
    return f"{row}-{col}"


def extract_focus_regions(
    cam_mask: np.ndarray,
    gray_resized: np.ndarray,
    max_regions: int = 3,
    min_area_px: int = 25,
) -> list[dict]:
    """Extract top connected attention boxes formatted for both web UI and Python callers."""
    mask = np.asarray(cam_mask, dtype=np.float32)
    gray = np.asarray(gray_resized, dtype=np.float32)
    h, w = mask.shape
    cell_mean_gray = float(gray.mean()) + 1e-6

    thr = max(0.50, float(np.percentile(mask, 85)))
    binary = mask >= thr
    visited = np.zeros_like(binary, dtype=bool)
    raw_components = []

    for y0 in range(h):
        for x0 in range(w):
            if not binary[y0, x0] or visited[y0, x0]:
                continue
            queue = deque([(y0, x0)])
            visited[y0, x0] = True
            ys, xs = [], []
            while queue:
                cy, cx = queue.popleft()
                ys.append(cy)
                xs.append(cx)
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and binary[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        queue.append((ny, nx))

            if len(ys) < min_area_px:
                continue
            ys_arr, xs_arr = np.asarray(ys), np.asarray(xs)
            vals = mask[ys_arr, xs_arr]
            peak = float(vals.max())
            score = peak * float(np.sqrt(len(ys)))
            raw_components.append((score, xs_arr, ys_arr, peak, float(vals.mean())))

    raw_components.sort(key=lambda item: item[0], reverse=True)
    regions = []
    pad = 4
    total_px = float(h * w)
    for idx, (_, xs_arr, ys_arr, peak, mean_att) in enumerate(raw_components[:max_regions], 1):
        x1 = max(0, int(xs_arr.min()) - pad)
        y1 = max(0, int(ys_arr.min()) - pad)
        x2 = min(w - 1, int(xs_arr.max()) + pad)
        y2 = min(h - 1, int(ys_arr.max()) + pad)
        cx, cy = float(xs_arr.mean()), float(ys_arr.mean())

        region_gray = float(gray[ys_arr, xs_arr].mean())
        rel_intensity_pct = round(((region_gray - cell_mean_gray) / cell_mean_gray) * 100.0, 1)
        area_frac = len(xs_arr) / total_px

        regions.append({
            "id": idx,
            "region_id": idx,
            "location": _grid_zone_name(cx, cy, w),
            "bbox_px": [x1, y1, x2, y2],
            "bbox_norm": [round(x1 / w, 3), round(y1 / h, 3), round((x2 + 1) / w, 3), round((y2 + 1) / h, 3)],
            "peak_attention": round(peak, 3),
            "mean_attention": round(mean_att, 3),
            "area_fraction": round(area_frac, 4),
            "area_pct": round(area_frac * 100.0, 2),
            "intensity_vs_cell_pct": rel_intensity_pct,
        })
    return regions


def _cam_target_spec(model: torch.nn.Module, model_name: str):
    backbone = getattr(model, "backbone", model)
    if model_name in DINOV3_SPECS:
        kind = DINOV3_SPECS[model_name]["kind"]
        if kind == "convnext":
            return backbone.stages[-1].blocks[-1], "nchw", "HiResCAM"
        prefix = int(getattr(backbone, "num_prefix_tokens", 5))
        return backbone.blocks[-1].norm1, ("vit_tokens", prefix), "Grad-CAM++"
    if model_name == "swin_t":
        return backbone.features[-1][-1].norm1, "bhwc", "Grad-CAM++"
    if model_name == "resnet18":
        return backbone.layer4[-1], "nchw", "HiResCAM"
    if model_name == "densenet121":
        return backbone.features.norm5, "nchw", "HiResCAM"
    if model_name == "vgg19_bn":
        return backbone.features[-3], "nchw", "HiResCAM"
    return None, None, None


def _to_chw(tensor: torch.Tensor, layout_spec) -> torch.Tensor:
    """Convert hooked activation or gradient tensor for batch=1 into shape (C, H, W)."""
    if layout_spec == "nchw":
        return tensor[0]
    if layout_spec == "bhwc":
        return tensor[0].permute(2, 0, 1)
    if isinstance(layout_spec, tuple) and layout_spec[0] == "vit_tokens":
        prefix = layout_spec[1]
        spatial = tensor[0, prefix:, :]
        n_tokens, c = spatial.shape
        grid = int(round(n_tokens ** 0.5))
        return spatial.reshape(grid, grid, c).permute(2, 0, 1)
    raise ValueError(f"Unsupported CAM layout spec: {layout_spec}")


def compute_el_attention_map(
    model: torch.nn.Module,
    model_name: str,
    input_tensor: torch.Tensor,
    target_class: int,
) -> tuple[np.ndarray, str] | tuple[None, None]:
    """Compute Grad-CAM++ (or HiResCAM) directly in PyTorch without external CAM packages."""
    target_layer, layout_spec, cam_name = _cam_target_spec(model, model_name)
    if target_layer is None:
        return None, None

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_module, _inp, out):
        activations.append(out.detach().clone())
        out.register_hook(lambda grad: gradients.append(grad.detach().clone()))

    handle = target_layer.register_forward_hook(fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = input_tensor.clone().detach().requires_grad_(True)
            logits = model(x)
            score = logits[0, int(target_class)]
            score.backward()

        act = _to_chw(activations[0], layout_spec).float()
        grad = _to_chw(gradients[0], layout_spec).float()

        if cam_name == "Grad-CAM++":
            g2 = grad.pow(2)
            g3 = grad.pow(3)
            denom = 2.0 * g2 + (act * g3).sum(dim=(1, 2), keepdim=True)
            denom = torch.where(denom != 0.0, denom, torch.ones_like(denom) * 1e-7)
            alpha = torch.where(grad != 0.0, g2 / denom, torch.zeros_like(grad))
            weights = (alpha * F.relu(grad)).sum(dim=(1, 2))
            cam = F.relu((weights[:, None, None] * act).sum(dim=0))
            if float(cam.max()) <= 1e-8:
                cam = F.relu((act * grad).sum(dim=0))
        else:
            cam = F.relu((act * grad).sum(dim=0))

        cam_np = cam.cpu().numpy()
        max_val = float(cam_np.max())
        if max_val > 1e-8:
            cam_np = cam_np / max_val
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)
        return cam_np.astype(np.float32), cam_name
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


def render_el_attention_visuals(
    rgb_image: Image.Image,
    cam_2d: np.ndarray,
    cam_name: str,
    is_defect: bool,
    display_size: int = 300,
    crop_border: int = DEFAULT_CROP_BORDER,
) -> dict:
    trimmed_gray = trim_cell_border(np.asarray(rgb_image.convert("L"), dtype=np.uint8), crop_border=crop_border)
    orig_resized = Image.fromarray(trimmed_gray, mode="L").convert("RGB").resize(
        (display_size, display_size), Image.Resampling.BILINEAR
    )
    gray_arr = np.asarray(orig_resized.convert("L"), dtype=np.float32)

    cam_img = Image.fromarray((np.clip(cam_2d, 0.0, 1.0) * 255).astype(np.uint8)).resize(
        (display_size, display_size), Image.Resampling.BICUBIC
    )
    cam_norm = np.asarray(cam_img, dtype=np.float32) / 255.0

    heat_rgb = (matplotlib.colormaps["inferno"](cam_norm)[:, :, :3] * 255.0).astype(np.float32)
    base_arr = np.asarray(orig_resized, dtype=np.float32)
    blended = np.clip(0.55 * base_arr + 0.45 * heat_rgb, 0, 255).astype(np.uint8)
    overlay = Image.fromarray(blended)

    regions = extract_focus_regions(cam_norm, gray_arr, max_regions=3)
    box_color = (255, 225, 65) if is_defect else (0, 245, 180)
    draw = ImageDraw.Draw(overlay)
    for reg in regions:
        x1, y1, x2, y2 = reg["bbox_px"]
        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=2)
        tag = f"#{reg['id']}"
        tag_y = max(0, y1 - 13)
        draw.rectangle([x1, tag_y, x1 + 20, tag_y + 12], fill=box_color)
        draw.text((x1 + 2, tag_y + 1), tag, fill=(0, 0, 0))

    header_h = 24
    gap = 8
    panel = Image.new("RGB", (display_size * 2 + gap, display_size + header_h), color=(20, 24, 31))
    p_draw = ImageDraw.Draw(panel)
    p_draw.text((8, 6), "Original EL Cell", fill=(235, 240, 245))
    p_draw.text((display_size + gap + 8, 6), f"{cam_name} Focus Regions", fill=box_color)
    panel.paste(orig_resized, (0, header_h))
    panel.paste(overlay, (display_size + gap, header_h))

    orig_bytes = _pil_to_png_bytes(orig_resized)
    overlay_bytes = _pil_to_png_bytes(overlay)
    panel_bytes = _pil_to_png_bytes(panel)
    return {
        "cam_method": cam_name,
        "label": f"Model Attention Visualization ({cam_name})",
        "focus_regions": regions,
        "attention_map_base64": base64.b64encode(overlay_bytes).decode("ascii"),
        "comparison_panel_base64": base64.b64encode(panel_bytes).decode("ascii"),
        "orig_png_bytes": orig_bytes,
        "panel_png_bytes": panel_bytes,
    }


def build_offline_inspection_note(prediction: dict) -> dict:
    """Grounded structured inspection note matching SolarShield's frontend & GenAI schema."""
    cls = prediction["predicted_class"]
    pred_id = int(prediction["predicted_class_id"])
    severity = SEVERITY_BY_CLASS_ID.get(pred_id, "medium")
    conf_pct = round(prediction["calibrated_confidence"] * 100.0, 1)
    regions = prediction.get("focus_regions") or []

    observations = []
    for r in regions:
        tone = (
            f"{abs(r['intensity_vs_cell_pct'])}% darker than cell mean"
            if r.get("intensity_vs_cell_pct", 0.0) < -5.0
            else "within normal cell brightness"
        )
        if pred_id > 0:
            observations.append(
                f"Region #{r['id']} ({r['location']}): peak attention {r['peak_attention']:.2f} ({tone})."
            )
        else:
            observations.append(
                f"Region #{r['id']} ({r['location']}): uniform luminescence (peak attention {r['peak_attention']:.2f})."
            )

    if not observations:
        observations.append("Model attention was distributed across the solar cell without a single isolated peak.")

    if prediction.get("input_warnings"):
        observations.append("Input warnings: " + ", ".join(prediction["input_warnings"]) + ".")

    if prediction["review_flag"]:
        reasons = ", ".join(prediction.get("review_reasons", [])) or "uncertainty threshold"
        conf_note = f"Flagged for manual review ({reasons}); calibrated confidence is {conf_pct}%."
        actions = [
            "Inspect the highlighted focus regions on the raw grayscale EL cell with a qualified technician.",
            "Confirm the capture is a clear, cropped single-cell EL image without uneven panel shading.",
        ]
    else:
        conf_note = f"Calibrated confidence is {conf_pct}% with ensemble agreement above the screening threshold."
        actions = [
            "Cross-check numbered focus regions against dark crack lines or inactive areas on the EL cell.",
            "Record inspector sign-off before prioritizing electrical string or module follow-up.",
        ]

    return {
        "ai_generated": True,
        "requires_inspector_approval": True,
        "source": "structured-rule-template",
        "severity": severity,
        "plain_summary": (
            f"Preliminary EL screening classified this solar cell as '{cls}' "
            f"(calibrated probability: {conf_pct}%)."
        ),
        "observations": observations[:4],
        "confidence_note": conf_note,
        "recommended_actions": actions,
        "disclaimer": (
            "Preliminary AI screening and model-attention visualization only (not pixel-level crack segmentation "
            "or power-loss measurement). Requires qualified PV inspector review."
        ),
    }


def _generate_gemini_note(prediction: dict, orig_png_bytes: bytes | None, panel_png_bytes: bytes | None, api_key: str | None) -> dict:
    resolved_key = api_key or _load_env_key()
    if not resolved_key:
        return build_offline_inspection_note(prediction)

    try:
        from google import genai
        from google.genai import types
        from pydantic import BaseModel, Field

        class InspectionNote(BaseModel):
            plain_summary: str = Field(description="1-2 concise sentences summarizing the EL category and confidence.")
            observations: list[str] = Field(description="1-3 short observations grounded in numbered focus regions.")
            confidence_note: str = Field(description="1-2 sentences explaining calibrated confidence and review_flag.")
            recommended_actions: list[str] = Field(description="2-3 practical next steps for a PV technician.")
            disclaimer: str = Field(description="Reminder requiring qualified inspector review.")

        pred_id = int(prediction["predicted_class_id"])
        compact = {
            k: v for k, v in prediction.items()
            if k not in {"attention_map_base64", "comparison_panel_base64", "ai_inspection_note"}
        }
        contents = []
        if orig_png_bytes is not None:
            contents.append(types.Part.from_bytes(data=orig_png_bytes, mime_type="image/png"))
        if panel_png_bytes is not None:
            contents.append(types.Part.from_bytes(data=panel_png_bytes, mime_type="image/png"))
        contents.append(f"Explain this EL screening result strictly from the images and JSON:\n{json.dumps(compact, indent=2)}")

        client = genai.Client(api_key=resolved_key)
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are an EL PV inspection assistant. Use only facts present in the image and JSON; "
                    "describe attention boxes as model focus regions, never crack measurements or power-loss percentages."
                ),
                response_mime_type="application/json",
                response_schema=InspectionNote,
                temperature=0.2,
            ),
        )
        note = json.loads(resp.text)
        note["ai_generated"] = True
        note["requires_inspector_approval"] = True
        note["severity"] = SEVERITY_BY_CLASS_ID.get(pred_id, "medium")
        note["source"] = "gemini-2.5-flash-multimodal"
        return note
    except Exception:
        return build_offline_inspection_note(prediction)


class ELPredictor:
    """Loads frozen Model 5 weights once and serves calibrated EL predictions + XAI."""

    def __init__(self, config_path: Path | str = DEFAULT_CONFIG_PATH, device: str = "cpu") -> None:
        self.config_path = Path(config_path).resolve()
        self.config_mtime = self.config_path.stat().st_mtime
        self.artifacts_dir = self.config_path.parent
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.device = torch.device(device)

        self.class_names: list[str] = self.config.get("class_names", CLASS_NAMES)
        self.limits: dict = self.config.get("image_sanity_limits", {})
        self.thresholds: dict = self.config.get("review_thresholds", {})
        self.decision_rule: str = self.config.get("decision_rule", "argmax")
        self.class_multipliers = self.config.get("class_multipliers")
        self.ordinal_cutpoints = self.config.get("ordinal_cutpoints")

        default_size = int(self.config.get("img_size", 300))
        default_mode = self.config.get("input_mode", DEFAULT_INPUT_MODE)
        default_border = int(self.config.get("crop_border", DEFAULT_CROP_BORDER))

        self.models: list[dict] = []
        for entry in self.config["models"]:
            model_name = entry["model_name"]
            img_size = int(
                entry.get(
                    "img_size",
                    get_model_img_size(model_name) if "img_size" not in self.config else default_size,
                )
            )
            input_mode = entry.get("input_mode", default_mode)
            crop_border = int(entry.get("crop_border", default_border))
            dropout = float(entry.get("dropout", 0.35))
            use_aux = bool(entry.get("use_aux_cell_type", True))
            bias = entry.get("logit_bias", [0.0] * NUM_CLASSES)

            model = build_el_model(
                model_name,
                num_classes=NUM_CLASSES,
                pretrained=False,
                dropout=dropout,
                use_aux_cell_type=use_aux,
            )
            state_dict = _load_weights_fp32(self.artifacts_dir / entry["weights_file"], self.device)
            model.load_state_dict(state_dict)
            model.to(self.device).eval()

            self.models.append({
                "model_name": model_name,
                "model": model,
                "img_size": img_size,
                "input_mode": input_mode,
                "crop_border": crop_border,
                "eval_tf": get_el_eval_transform(img_size=img_size, input_mode=input_mode, crop_border=crop_border),
                "temperature": float(entry.get("temperature", 1.0)),
                "logit_bias": torch.tensor(bias, dtype=torch.float32, device=self.device),
                "tta_enabled": bool(entry.get("tta_enabled", False)),
            })

        # Prefer higher-resolution feature maps (CNN HiResCAM, then DINOv3 19x19 ViT) over coarse 7x7 Swin maps
        self.primary_xai = self._select_primary_xai_member()

    def _select_primary_xai_member(self) -> dict | None:
        supported = [m for m in self.models if _cam_target_spec(m["model"], m["model_name"])[0] is not None]
        if not supported:
            return None
        for m in supported:
            if _cam_target_spec(m["model"], m["model_name"])[2] == "HiResCAM":
                return m
        for m in supported:
            if m["model_name"] in DINOV3_SPECS:
                return m
        return supported[0]

    def _predict_one_model(self, entry: dict, rgb_image: Image.Image) -> np.ndarray:
        with torch.inference_mode():
            if entry["tta_enabled"]:
                batch = get_tta_tensors(
                    rgb_image,
                    img_size=entry["img_size"],
                    input_mode=entry["input_mode"],
                    crop_border=entry["crop_border"],
                ).to(self.device)
                logits = entry["model"](batch).mean(dim=0)
            else:
                x = entry["eval_tf"](rgb_image).unsqueeze(0).to(self.device)
                logits = entry["model"](x)[0]
            cal_logits = logits / entry["temperature"] + entry["logit_bias"]
            return F.softmax(cal_logits, dim=0).cpu().numpy()

    def _class_from_probs(self, probs: np.ndarray) -> int:
        if self.decision_rule == "class_multipliers" and self.class_multipliers:
            return int(np.argmax(np.asarray(probs) * np.asarray(self.class_multipliers)))
        if self.decision_rule == "ordinal_cutpoints" and self.ordinal_cutpoints:
            exp_prob = float(np.sum(probs * ORDINAL_LEVELS))
            return int(np.digitize(exp_prob, self.ordinal_cutpoints))
        return int(np.argmax(probs))

    def predict(
        self,
        image_input,
        include_xai: bool = True,
        *,
        include_gradcam: bool | None = None,
        include_ai_note: bool = False,
        gemini_api_key: str | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        run_xai = bool(include_xai) if include_gradcam is None else bool(include_gradcam)

        raw_img, file_size = _open_image(image_input)
        rgb_img, input_warnings, img_meta = check_el_image_sanity(raw_img, file_size, self.limits)

        per_model_probs, per_model_preds = [], []
        for entry in self.models:
            probs = self._predict_one_model(entry, rgb_img)
            per_model_probs.append(probs)
            per_model_preds.append(self._class_from_probs(probs))

        final_probs = np.mean(per_model_probs, axis=0)
        expected_prob = float(np.sum(final_probs * ORDINAL_LEVELS))
        pred_idx = self._class_from_probs(final_probs)
        confidence = float(final_probs[pred_idx])
        entropy_ratio = _normalized_entropy(final_probs)
        disagreement = _max_pairwise_tv(per_model_probs)

        review_reasons = list(input_warnings)
        if pred_idx == 1:
            review_reasons.append("suspected_defect_manual_review_recommended")
        if float(final_probs.max()) < float(self.thresholds.get("conf_threshold", 0.60)):
            review_reasons.append("low_calibrated_confidence")
        if entropy_ratio > float(self.thresholds.get("entropy_threshold", 0.80)):
            review_reasons.append("high_prediction_entropy")
        if len(per_model_preds) > 1 and self.thresholds.get("flag_on_ensemble_disagreement", True):
            if len(set(per_model_preds)) > 1:
                review_reasons.append("ensemble_model_disagreement")

        sorted_probs = {
            name: round(float(prob), 5)
            for name, prob in sorted(zip(self.class_names, final_probs), key=lambda item: -item[1])
        }
        ordered_probs = {
            name: round(float(prob), 4)
            for name, prob in zip(self.class_names, final_probs)
        }
        deploy_mode = "ensemble" if len(self.models) > 1 else "single_model"
        arch_list = [m["model_name"] for m in self.models]

        result = {
            "inspection_id": str(uuid.uuid4()),
            "inspection_mode": "el",
            "modality": "el",
            "deployment_mode": self.config.get("selection_mode", deploy_mode),
            "models_used": arch_list,
            "predicted_class_id": pred_idx,
            "predicted_class": self.class_names[pred_idx],
            "calibrated_confidence": round(confidence, 5),
            "confidence": round(confidence, 4),
            "severity": SEVERITY_BY_CLASS_ID.get(pred_idx, "medium"),
            "expected_defect_prob": round(expected_prob, 4),
            "calibrated": True,
            "calibrated_probabilities": sorted_probs,
            "probabilities": ordered_probs,
            "entropy_ratio": round(entropy_ratio, 4),
            "entropy": round(entropy_ratio, 4),
            "ensemble_disagreement": round(disagreement, 4),
            "review_flag": len(review_reasons) > 0,
            "review_reasons": review_reasons,
            "input_warnings": input_warnings,
            "image_metadata": img_meta,
            "model_info": {
                "pipeline_version": self.config.get("pipeline_version", "v5_3class"),
                "num_classes": NUM_CLASSES,
                "selection_mode": self.config.get("selection_mode", deploy_mode),
                "decision_rule": self.decision_rule,
                "architectures": arch_list,
                "img_sizes": [m["img_size"] for m in self.models],
                "input_modes": [m["input_mode"] for m in self.models],
                "tta_enabled": any(m["tta_enabled"] for m in self.models),
                "temperatures": [m["temperature"] for m in self.models],
            },
        }

        cam_bundle = None
        if (run_xai or include_ai_note) and self.primary_xai is not None:
            cam_entry = self.primary_xai
            x = cam_entry["eval_tf"](rgb_img).unsqueeze(0).to(self.device)
            cam_2d, cam_name = compute_el_attention_map(
                cam_entry["model"], cam_entry["model_name"], x, pred_idx
            )
            if cam_2d is not None and cam_name is not None:
                cam_bundle = render_el_attention_visuals(
                    rgb_img,
                    cam_2d,
                    cam_name=cam_name,
                    is_defect=(pred_idx > 0),
                    display_size=300,
                    crop_border=cam_entry["crop_border"],
                )

        if cam_bundle is not None:
            result["xai_method"] = cam_bundle["cam_method"]
            result["xai_model"] = self.primary_xai["model_name"]
            result["attention_map_label"] = cam_bundle["label"]
            result["focus_regions"] = cam_bundle["focus_regions"]
            if run_xai:
                result["attention_map_base64"] = cam_bundle["attention_map_base64"]
                result["comparison_panel_base64"] = cam_bundle["comparison_panel_base64"]
        elif run_xai:
            result["xai_method"] = None
            result["xai_model"] = None
            result["attention_map_label"] = "Model Attention Visualization"
            result["focus_regions"] = []
            result["attention_map_base64"] = None
            result["comparison_panel_base64"] = None

        if include_ai_note:
            primary_size = self.models[0]["img_size"]
            orig_bytes = (
                cam_bundle["orig_png_bytes"]
                if cam_bundle is not None
                else _pil_to_png_bytes(rgb_img.resize((primary_size, primary_size), Image.Resampling.BILINEAR))
            )
            panel_bytes = cam_bundle["panel_png_bytes"] if cam_bundle is not None else None
            result["ai_inspection_note"] = _generate_gemini_note(result, orig_bytes, panel_bytes, gemini_api_key)
        else:
            result["ai_inspection_note"] = build_offline_inspection_note(result)

        result["inference_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return result


_PREDICTOR: ELPredictor | None = None


def predict_el(
    image_input,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    include_xai: bool = True,
    *,
    include_gradcam: bool | None = None,
    include_ai_note: bool = False,
    gemini_api_key: str | None = None,
) -> dict:
    """Cached helper for serving Model 5 EL predictions from scripts or FastAPI."""
    global _PREDICTOR
    resolved = Path(config_path).resolve()
    mtime = resolved.stat().st_mtime
    if _PREDICTOR is None or resolved != _PREDICTOR.config_path or mtime != _PREDICTOR.config_mtime:
        _PREDICTOR = ELPredictor(config_path=resolved, device="cpu")
    return _PREDICTOR.predict(
        image_input,
        include_xai=include_xai,
        include_gradcam=include_gradcam,
        include_ai_note=include_ai_note,
        gemini_api_key=gemini_api_key,
    )


def predict_el_dummy(image_input=None) -> dict:
    """Lightweight mock payload matching ELPredictor.predict() for offline UI tests."""
    if image_input is not None:
        _open_image(image_input)
    return {
        "inspection_id": str(uuid.uuid4()),
        "inspection_mode": "el",
        "modality": "el",
        "deployment_mode": "dummy_mock",
        "models_used": ["mock"],
        "predicted_class_id": 2,
        "predicted_class": CLASS_NAMES[2],
        "calibrated_confidence": 0.86,
        "confidence": 0.86,
        "severity": "high",
        "expected_defect_prob": 0.91,
        "calibrated": False,
        "calibrated_probabilities": {
            CLASS_NAMES[2]: 0.86,
            CLASS_NAMES[1]: 0.10,
            CLASS_NAMES[0]: 0.04,
        },
        "probabilities": {
            CLASS_NAMES[0]: 0.04,
            CLASS_NAMES[1]: 0.10,
            CLASS_NAMES[2]: 0.86,
        },
        "entropy_ratio": 0.44,
        "entropy": 0.44,
        "ensemble_disagreement": 0.0,
        "review_flag": False,
        "review_reasons": [],
        "input_warnings": [],
        "image_metadata": {"width": 300, "height": 300, "mode": "L", "pixel_std": 28.0},
        "xai_method": "Grad-CAM++",
        "xai_model": "mock",
        "focus_regions": [
            {
                "id": 1,
                "region_id": 1,
                "location": "top-right",
                "bbox_px": [176, 32, 265, 123],
                "bbox_norm": [0.587, 0.107, 0.887, 0.413],
                "peak_attention": 0.91,
                "mean_attention": 0.74,
                "area_fraction": 0.062,
                "area_pct": 6.2,
                "intensity_vs_cell_pct": -28.4,
            }
        ],
        "ai_inspection_note": {
            "ai_generated": True,
            "requires_inspector_approval": True,
            "source": "structured-rule-template",
            "severity": "high",
            "plain_summary": "Mock EL screening payload for frontend testing.",
            "observations": ["Region #1 (top-right): simulated defect focus region."],
            "confidence_note": "Mock confidence 86.0%.",
            "recommended_actions": ["Replace mock call with ELPredictor for live predictions."],
            "disclaimer": "Mock output for UI testing only.",
        },
        "inference_ms": 1.0,
    }
