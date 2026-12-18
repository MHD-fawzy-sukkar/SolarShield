import base64
from collections import deque
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import uuid

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

MODEL_DIR = Path(__file__).resolve().parent
MODELS_DIR = MODEL_DIR.parent
EL_DIR = MODELS_DIR.parent
PROJECT_ROOT = EL_DIR.parent
for p in (str(EL_DIR), str(MODEL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from el_augmentations import DEFAULT_INPUT_MODE, get_el_eval_transform, get_model_img_size, get_tta_tensors
from el_models import DINOV3_SPECS, NUM_CLASSES, build_cell_type_router, build_el_model

DEFAULT_CONFIG_PATH = MODEL_DIR / "artifacts" / "el_config.json"
ORDINAL_LEVELS = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64)


class InvalidELImageError(ValueError):
    pass


def _load_env_key():
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key.strip()
    for env_path in (MODEL_DIR / ".env", MODELS_DIR / ".env", PROJECT_ROOT / ".env"):
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("GEMINI_API_KEY=") and not line.startswith("#"):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    return None


def _open_image(image_input):
    try:
        if isinstance(image_input, Image.Image):
            return image_input.copy()
        if isinstance(image_input, (bytes, bytearray)):
            with Image.open(BytesIO(image_input)) as img:
                img.load()
                return img.copy()
        if isinstance(image_input, (str, os.PathLike)):
            with Image.open(image_input) as img:
                img.load()
                return img.copy()
    except Exception as err:
        raise InvalidELImageError(f"Could not decode uploaded image: {err}") from err
    raise TypeError("Expected a PIL Image, file path, or image bytes.")


def _pil_to_png_bytes(pil_img):
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def _load_weights_fp32(weights_path, device):
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    return {k: v.float() if v.is_floating_point() else v for k, v in state_dict.items()}


def check_image_sanity(image, limits):
    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)

    if float(arr.max() - arr.min()) < 1.0:
        raise InvalidELImageError("Uploaded image is completely blank/constant.")

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    color_diff = float(np.mean(np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / 3.0)
    if color_diff > limits.get("color_diff_reject", 25.0):
        raise InvalidELImageError(
            "Uploaded image appears to be a color photo rather than a grayscale EL solar-cell image. "
            "If this is a thermal photo, please use Thermal Inspection."
        )

    warnings = []
    if color_diff > limits.get("color_diff_warn", 10.0):
        warnings.append("mild_color_tint_detected")

    w, h = rgb.size
    ratio = w / max(h, 1)
    if ratio < limits.get("min_aspect_ratio", 0.70) or ratio > limits.get("max_aspect_ratio", 1.40):
        warnings.append("non_square_aspect_ratio_expected_single_cell")

    return rgb, warnings


def _normalized_entropy(probs):
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)) / np.log(len(p)))


def _grid_zone_name(cx, cy, size):
    third = size / 3.0
    row = "top" if cy < third else ("middle" if cy < 2 * third else "bottom")
    col = "left" if cx < third else ("center" if cx < 2 * third else "right")
    if row == "middle" and col == "center":
        return "center"
    if row == "middle":
        return f"center-{col}"
    return f"{row}-{col}"


def extract_focus_regions(cam_mask, gray_resized, max_regions=3, min_area_px=25):
    mask = np.asarray(cam_mask, dtype=np.float32)
    gray = np.asarray(gray_resized, dtype=np.float32)
    h, w = mask.shape
    cell_mean_gray = float(gray.mean()) + 1e-6

    thr = max(0.55, float(np.percentile(mask, 85)))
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
    for idx, (_, xs_arr, ys_arr, peak, mean_att) in enumerate(raw_components[:max_regions], 1):
        x1 = max(0, int(xs_arr.min()) - pad)
        y1 = max(0, int(ys_arr.min()) - pad)
        x2 = min(w - 1, int(xs_arr.max()) + pad)
        y2 = min(h - 1, int(ys_arr.max()) + pad)
        cx, cy = float(xs_arr.mean()), float(ys_arr.mean())

        region_gray = float(gray[ys_arr, xs_arr].mean())
        rel_intensity_pct = round(((region_gray - cell_mean_gray) / cell_mean_gray) * 100.0, 1)

        regions.append({
            "region_id": idx,
            "location": _grid_zone_name(cx, cy, w),
            "bbox_px": [x1, y1, x2, y2],
            "bbox_norm": [round(x1 / w, 3), round(y1 / h, 3), round(x2 / w, 3), round(y2 / h, 3)],
            "peak_attention": round(peak, 3),
            "mean_attention": round(mean_att, 3),
            "area_pct": round((len(xs_arr) / float(h * w)) * 100.0, 2),
            "intensity_vs_cell_pct": rel_intensity_pct,
        })
    return regions


def render_focused_visuals(rgb_image, cam_overlay_rgb, regions, cam_name, is_defect, img_size=304):
    orig_resized = rgb_image.resize((img_size, img_size), Image.Resampling.BILINEAR)
    annotated = Image.fromarray(cam_overlay_rgb).copy()
    draw = ImageDraw.Draw(annotated)

    box_color = (255, 230, 60) if is_defect else (80, 240, 150)
    for reg in regions:
        x1, y1, x2, y2 = reg["bbox_px"]
        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=2)
        tag = f"#{reg['region_id']}"
        tag_y = max(0, y1 - 13)
        draw.rectangle([x1, tag_y, x1 + 20, tag_y + 12], fill=box_color)
        draw.text((x1 + 2, tag_y + 1), tag, fill=(0, 0, 0))

    header_h = 24
    gap = 8
    panel_w = img_size * 2 + gap
    panel_h = img_size + header_h
    panel = Image.new("RGB", (panel_w, panel_h), color=(24, 28, 36))
    p_draw = ImageDraw.Draw(panel)
    p_draw.text((8, 6), "Original EL Cell", fill=(235, 240, 245))
    p_draw.text((img_size + gap + 8, 6), f"{cam_name} Focus Regions", fill=box_color)
    panel.paste(orig_resized, (0, header_h))
    panel.paste(annotated, (img_size + gap, header_h))
    return orig_resized, annotated, panel


def _make_dinov3_vit_reshape(num_prefix_tokens):
    def _reshape(tensor):
        spatial = tensor[:, num_prefix_tokens:, :]
        b, n, c = spatial.shape
        grid = int(round(n ** 0.5))
        return spatial.reshape(b, grid, grid, c).permute(0, 3, 1, 2)

    return _reshape


def _gradcam_target_layer(model, model_name):
    backbone = getattr(model, "backbone", model)
    if model_name in DINOV3_SPECS:
        kind = DINOV3_SPECS[model_name]["kind"]
        if kind == "convnext":
            return [backbone.stages[-1].blocks[-1]], None, "HiResCAM"
        if kind == "vit":
            prefix = int(getattr(backbone, "num_prefix_tokens", 5))
            return [backbone.blocks[-1].norm1], _make_dinov3_vit_reshape(prefix), "Grad-CAM++"
    if model_name == "swin_t":
        return [backbone.features[-1][-1].norm1], lambda t: t.permute(0, 3, 1, 2), "Grad-CAM++"
    return None, None, None


def compute_attention_visuals(model, model_name, rgb_image, input_tensor, class_idx, img_size=304):
    try:
        from pytorch_grad_cam import GradCAMPlusPlus, HiResCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    except ImportError:
        return None

    layers, reshape_fn, cam_name = _gradcam_target_layer(model, model_name)
    if layers is None:
        return None

    cam_cls = HiResCAM if cam_name == "HiResCAM" else GradCAMPlusPlus
    resized_pil = rgb_image.resize((img_size, img_size), Image.Resampling.BILINEAR)
    resized_float = np.asarray(resized_pil, dtype=np.float32) / 255.0
    gray_arr = np.asarray(resized_pil.convert("L"), dtype=np.float32)

    with torch.enable_grad():
        with cam_cls(model=model, target_layers=layers, reshape_transform=reshape_fn) as cam:
            mask = cam(input_tensor=input_tensor.clone().detach(), targets=[ClassifierOutputTarget(int(class_idx))])[0]

    overlay_rgb = show_cam_on_image(resized_float, mask, use_rgb=True)
    regions = extract_focus_regions(mask, gray_arr, max_regions=3)
    orig_pil, annotated_pil, panel_pil = render_focused_visuals(
        rgb_image, overlay_rgb, regions, cam_name=cam_name, is_defect=(int(class_idx) > 0), img_size=img_size
    )

    orig_bytes = _pil_to_png_bytes(orig_pil)
    annotated_bytes = _pil_to_png_bytes(annotated_pil)
    panel_bytes = _pil_to_png_bytes(panel_pil)
    return {
        "cam_method": cam_name,
        "label": f"Model Attention Visualization ({cam_name})",
        "focus_regions": regions,
        "attention_map_base64": base64.b64encode(annotated_bytes).decode("ascii"),
        "comparison_panel_base64": base64.b64encode(panel_bytes).decode("ascii"),
        "orig_png_bytes": orig_bytes,
        "panel_png_bytes": panel_bytes,
    }


def _fallback_inspection_note(prediction):
    cls = prediction["predicted_class"]
    pred_id = prediction["predicted_class_id"]
    conf_pct = round(prediction["confidence"] * 100.0, 1)
    regions = prediction.get("focus_regions") or []

    region_bullets = []
    if regions:
        for r in regions:
            tone = (
                f"{abs(r['intensity_vs_cell_pct'])}% darker than cell average"
                if r["intensity_vs_cell_pct"] < -5.0
                else "within normal cell brightness"
            )
            if pred_id > 0:
                region_bullets.append(
                    f"Region #{r['region_id']} ({r['location']}): high model attention "
                    f"(peak {r['peak_attention']:.2f}, {tone}) driving the '{cls}' score."
                )
            else:
                region_bullets.append(
                    f"Region #{r['region_id']} ({r['location']}): uniform luminescence region "
                    f"(peak {r['peak_attention']:.2f}) supporting the No-Defect classification."
                )
    else:
        region_bullets.append(
            "Model attention was distributed broadly across the solar cell without a single isolated hotspot."
        )

    if prediction["review_flag"]:
        reasons = ", ".join(prediction.get("review_reasons", [])) or "uncertainty threshold"
        conf_note = f"Flagged for manual review ({reasons}); calibrated confidence is {conf_pct}%."
        actions = [
            "Inspect the highlighted focus regions on the original grayscale EL cell with a qualified technician.",
            "Confirm the upload is a sharp, properly cropped single-cell EL capture.",
        ]
    else:
        conf_note = f"Calibrated confidence is {conf_pct}%, above the validation review threshold."
        actions = [
            "Cross-check the numbered focus regions between the original EL cell and attention overlay.",
            "Prioritize physical/electrical follow-up if moderate or confirmed defect probability is reported.",
        ]

    return {
        "plain_summary": f"Preliminary EL screening classified this solar cell as '{cls}'.",
        "region_analysis": region_bullets,
        "confidence_note": conf_note,
        "recommended_actions": actions,
        "disclaimer": (
            "Preliminary AI screening and model-attention visualization only (not pixel-level crack segmentation "
            "or power-loss measurement). Final assessment requires a qualified inspector."
        ),
        "source": "fallback_template",
    }


def generate_inspection_note(prediction, orig_png_bytes=None, panel_png_bytes=None, api_key=None):
    resolved_key = api_key or _load_env_key()
    if not resolved_key:
        return _fallback_inspection_note(prediction)

    try:
        from google import genai
        from google.genai import types
        from pydantic import BaseModel, Field

        class InspectionNote(BaseModel):
            plain_summary: str = Field(
                description="1-2 clear sentences summarizing the predicted EL category and overall visual impression."
            )
            region_analysis: list[str] = Field(
                description=(
                    "1-3 concise bullet strings explaining each numbered focus region (#1, #2...)—its location on the cell "
                    "and what visual EL feature is visible there in the original grayscale image (e.g., dark linear crack-like "
                    "streak, darkened inactive area near a busbar/corner, polycrystalline grain texture, or uniform bright emission)."
                )
            )
            confidence_note: str = Field(
                description="1-2 sentences interpreting the calibrated confidence score, class probabilities, and any review_flag."
            )
            recommended_actions: list[str] = Field(
                description="2-3 practical next steps for a PV technician or trainee."
            )
            disclaimer: str = Field(
                description="Short reminder that this is preliminary AI screening + model attention (not crack segmentation or power-loss measurement) and requires qualified inspector review."
            )

        is_defect = int(prediction["predicted_class_id"]) > 0
        mode_guidance = (
            "The classifier predicted a DEFECT-PROBABILITY class (> 0). Look inside each numbered box (#1, #2...) "
            "on the right side of the comparison panel and inspect that EXACT same position on the raw grayscale EL cell "
            "on the left to describe the visible anomaly pattern (dark hairline streak, dark inactive patch, finger interruption, "
            "busbar-adjacent darkening, or grain boundary)."
            if is_defect
            else "The classifier predicted '0 (No Defect)'. Explain that the highlighted regions show where the model confirmed "
                 "uniform luminescence across the cell, while noting any subtle grain/busbar features or review flags."
        )

        system_prompt = (
            "You are an expert PV electroluminescence (EL) inspection assistant for SolarShield.\n"
            f"{mode_guidance}\n"
            "STRICT RULES:\n"
            "1. Ground every statement in the provided image(s) and JSON metrics (focus_regions, probabilities, review_flag).\n"
            "2. Describe HiResCAM/Grad-CAM++ boxes strictly as model-attention focus regions, NEVER as pixel-accurate crack segmentation.\n"
            "3. NEVER invent physical crack dimensions (mm) or percentage power/wattage loss.\n"
            "4. If review_flag is true, explicitly recommend manual inspection by a qualified technician.\n"
            "5. Write clearly so any technician or engineering student immediately understands the result."
        )

        compact = {
            k: v for k, v in prediction.items()
            if k not in {"attention_map_base64", "comparison_panel_base64", "ai_inspection_note"}
        }

        contents = []
        if orig_png_bytes is not None:
            contents.append(types.Part.from_bytes(data=orig_png_bytes, mime_type="image/png"))
        if panel_png_bytes is not None:
            contents.append(types.Part.from_bytes(data=panel_png_bytes, mime_type="image/png"))
        contents.append(
            "Image 1 is the raw grayscale EL solar cell. Image 2 (if attached) shows the side-by-side comparison "
            "with numbered model-attention boxes (#1, #2...). Explain this EL screening output using the JSON facts below:\n"
            f"{json.dumps(compact, indent=2)}"
        )

        client = genai.Client(api_key=resolved_key)
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=InspectionNote,
                temperature=0.2,
            ),
        )
        note = json.loads(resp.text)
        note["source"] = "gemini-2.5-flash-multimodal"
        return note
    except Exception:
        return _fallback_inspection_note(prediction)


class ELPredictor:
    def __init__(self, config_path=DEFAULT_CONFIG_PATH, device="cpu"):
        self.config_path = Path(config_path).resolve()
        self.config_mtime = self.config_path.stat().st_mtime
        self.artifacts_dir = self.config_path.parent
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.device = torch.device(device)

        self.class_names = self.config["class_names"]
        self.limits = self.config.get("image_sanity_limits", {})
        self.thresholds = self.config.get("review_thresholds", {})
        self.selection_mode = self.config.get("selection_mode", "single_model")
        self.decision_rule = self.config.get("decision_rule", "argmax")
        self.ordinal_cutpoints = self.config.get("ordinal_cutpoints")
        self.mono_cutpoints = self.config.get("mono_ordinal_cutpoints")
        self.poly_cutpoints = self.config.get("poly_ordinal_cutpoints")

        self.default_size = int(self.config.get("img_size", 304))
        self.default_mode = self.config.get("input_mode", DEFAULT_INPUT_MODE)

        self.router = None
        if "router" in self.config and self.config["router"] is not None:
            r_cfg = self.config["router"]
            r_model = build_cell_type_router(pretrained=False)
            r_model.load_state_dict(_load_weights_fp32(self.artifacts_dir / r_cfg["weights_file"], self.device))
            r_model.to(self.device).eval()
            self.router = {
                "model": r_model,
                "img_size": int(r_cfg.get("img_size", 224)),
                "input_mode": r_cfg.get("input_mode", "el_norm_3ch"),
                "eval_tf": get_el_eval_transform(
                    img_size=int(r_cfg.get("img_size", 224)),
                    input_mode=r_cfg.get("input_mode", "el_norm_3ch"),
                ),
            }

        self.mono_models = [self._load_entry(e) for e in self.config.get("mono_models", [])]
        self.poly_models = [self._load_entry(e) for e in self.config.get("poly_models", [])]
        if self.mono_models and self.poly_models:
            self.models = self.mono_models + self.poly_models
        else:
            self.models = [self._load_entry(e) for e in self.config["models"]]

    def _load_entry(self, entry):
        model_name = entry["model_name"]
        img_size = int(entry.get("img_size", get_model_img_size(model_name)))
        input_mode = entry.get("input_mode", self.default_mode)
        dropout = float(entry.get("dropout", 0.35))
        use_aux = bool(entry.get("use_aux_cell_type", False))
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

        return {
            "model_name": model_name,
            "model": model,
            "img_size": img_size,
            "input_mode": input_mode,
            "eval_tf": get_el_eval_transform(img_size=img_size, input_mode=input_mode),
            "temperature": float(entry.get("temperature", 1.0)),
            "logit_bias": torch.tensor(bias, dtype=torch.float32, device=self.device),
            "tta_enabled": bool(entry.get("tta_enabled", False)),
        }

    def _predict_cell_type(self, rgb_image):
        with torch.inference_mode():
            x = self.router["eval_tf"](rgb_image).unsqueeze(0).to(self.device)
            probs = F.softmax(self.router["model"](x).float(), dim=1)[0].cpu().numpy()
        idx = int(np.argmax(probs))
        return ("poly" if idx == 1 else "mono"), float(probs[idx])

    def _predict_one_model(self, entry, rgb_image):
        with torch.inference_mode():
            if entry["tta_enabled"]:
                batch = get_tta_tensors(rgb_image, img_size=entry["img_size"], input_mode=entry["input_mode"]).to(self.device)
                logits = entry["model"](batch).mean(dim=0)
            else:
                x = entry["eval_tf"](rgb_image).unsqueeze(0).to(self.device)
                logits = entry["model"](x)[0]
            cal_logits = logits / entry["temperature"] + entry["logit_bias"]
            probs = F.softmax(cal_logits, dim=0).cpu().numpy()
        return probs

    def _class_from_probs(self, probs, cutpoints=None):
        if self.decision_rule == "ordinal_cutpoints" and cutpoints:
            exp_prob = float(np.sum(probs * ORDINAL_LEVELS))
            return int(np.digitize(exp_prob, cutpoints))
        return int(np.argmax(probs))

    def predict(self, image_input, *, include_gradcam=False, include_ai_note=False, gemini_api_key=None):
        raw_img = _open_image(image_input)
        rgb_img, review_reasons = check_image_sanity(raw_img, self.limits)

        predicted_cell_type = None
        router_confidence = None
        active_cutpoints = self.ordinal_cutpoints

        if self.router is not None and self.mono_models and self.poly_models:
            predicted_cell_type, router_confidence = self._predict_cell_type(rgb_img)
            if router_confidence < self.thresholds.get("router_conf_threshold", 0.70):
                review_reasons.append("low_cell_type_router_confidence")
            active_models = self.poly_models if predicted_cell_type == "poly" else self.mono_models
            active_cutpoints = self.poly_cutpoints if predicted_cell_type == "poly" else self.mono_cutpoints
        else:
            active_models = self.models

        per_model_probs = []
        per_model_preds = []
        for entry in active_models:
            probs = self._predict_one_model(entry, rgb_img)
            per_model_probs.append(probs)
            per_model_preds.append(self._class_from_probs(probs, active_cutpoints))

        final_probs = np.mean(per_model_probs, axis=0)
        expected_prob = float(np.sum(final_probs * ORDINAL_LEVELS))
        pred_idx = self._class_from_probs(final_probs, active_cutpoints)
        confidence = float(final_probs[pred_idx])
        entropy = _normalized_entropy(final_probs)

        if float(final_probs.max()) < self.thresholds.get("conf_threshold", 0.55):
            review_reasons.append("low_calibrated_confidence")
        if entropy > self.thresholds.get("entropy_threshold", 0.75):
            review_reasons.append("high_prediction_entropy")
        if len(per_model_preds) > 1 and self.thresholds.get("flag_on_ensemble_disagreement", True):
            if len(set(per_model_preds)) > 1:
                review_reasons.append("ensemble_model_disagreement")

        model_info = {
            "pipeline_version": self.config.get("pipeline_version", "v4"),
            "selection_mode": self.selection_mode,
            "decision_rule": "ordinal_cutpoints" if (self.decision_rule == "ordinal_cutpoints" and active_cutpoints) else "argmax",
            "architectures": [m["model_name"] for m in active_models],
            "img_sizes": [m["img_size"] for m in active_models],
            "input_modes": [m["input_mode"] for m in active_models],
            "tta_enabled": any(m["tta_enabled"] for m in active_models),
            "temperatures": [m["temperature"] for m in active_models],
        }
        if predicted_cell_type is not None:
            model_info["predicted_cell_type"] = predicted_cell_type
            model_info["router_confidence"] = round(router_confidence, 4)

        result = {
            "inspection_id": str(uuid.uuid4()),
            "modality": "el",
            "predicted_class_id": pred_idx,
            "predicted_class": self.class_names[pred_idx],
            "confidence": round(confidence, 4),
            "expected_defect_prob": round(expected_prob, 4),
            "calibrated": True,
            "probabilities": {
                name: round(float(prob), 4) for name, prob in zip(self.class_names, final_probs)
            },
            "entropy": round(entropy, 4),
            "review_flag": len(review_reasons) > 0,
            "review_reasons": review_reasons,
            "model_info": model_info,
        }

        need_cam = include_gradcam or include_ai_note
        cam_bundle = None
        if need_cam:
            supported = [m for m in active_models if _gradcam_target_layer(m["model"], m["model_name"])[0] is not None]
            cam_entry = next((m for m in supported if m["model_name"] == "dinov3_convnext_tiny"), supported[0] if supported else None)
            if cam_entry is not None:
                x = cam_entry["eval_tf"](rgb_img).unsqueeze(0).to(self.device)
                cam_bundle = compute_attention_visuals(
                    cam_entry["model"], cam_entry["model_name"], rgb_img, x, pred_idx, img_size=cam_entry["img_size"]
                )

        if cam_bundle is not None:
            result["attention_map_label"] = cam_bundle["label"]
            result["focus_regions"] = cam_bundle["focus_regions"]
            if include_gradcam:
                result["attention_map_base64"] = cam_bundle["attention_map_base64"]
                result["comparison_panel_base64"] = cam_bundle["comparison_panel_base64"]
        elif include_gradcam:
            result["attention_map_label"] = "Model Attention Visualization"
            result["focus_regions"] = []
            result["attention_map_base64"] = None
            result["comparison_panel_base64"] = None

        if include_ai_note:
            primary_size = active_models[0]["img_size"]
            orig_bytes = (
                cam_bundle["orig_png_bytes"]
                if cam_bundle is not None
                else _pil_to_png_bytes(rgb_img.resize((primary_size, primary_size), Image.Resampling.BILINEAR))
            )
            panel_bytes = cam_bundle["panel_png_bytes"] if cam_bundle is not None else None
            result["ai_inspection_note"] = generate_inspection_note(
                result,
                orig_png_bytes=orig_bytes,
                panel_png_bytes=panel_bytes,
                api_key=gemini_api_key,
            )

        return result


_PREDICTOR = None


def predict_el(
    image_input,
    config_path=DEFAULT_CONFIG_PATH,
    include_gradcam=False,
    include_ai_note=False,
    gemini_api_key=None,
):
    global _PREDICTOR
    resolved = Path(config_path).resolve()
    mtime = resolved.stat().st_mtime
    if _PREDICTOR is None or resolved != _PREDICTOR.config_path or mtime != _PREDICTOR.config_mtime:
        _PREDICTOR = ELPredictor(config_path=resolved, device="cpu")
    return _PREDICTOR.predict(
        image_input,
        include_gradcam=include_gradcam,
        include_ai_note=include_ai_note,
        gemini_api_key=gemini_api_key,
    )


def predict_el_dummy(image_input=None):
    if image_input is not None:
        _open_image(image_input)
    return {
        "inspection_id": str(uuid.uuid4()),
        "modality": "el",
        "predicted_class_id": 3,
        "predicted_class": "1 (Confirmed Defect)",
        "confidence": 0.82,
        "expected_defect_prob": 0.89,
        "calibrated": False,
        "probabilities": {
            "0 (No Defect)": 0.05,
            "1/3 (Low Defect Probability)": 0.06,
            "2/3 (High Defect Probability)": 0.07,
            "1 (Confirmed Defect)": 0.82,
        },
        "entropy": 0.48,
        "review_flag": False,
        "review_reasons": [],
        "focus_regions": [
            {
                "region_id": 1,
                "location": "top-right",
                "bbox_px": [176, 32, 265, 123],
                "bbox_norm": [0.587, 0.107, 0.883, 0.41],
                "peak_attention": 0.91,
                "mean_attention": 0.74,
                "area_pct": 6.2,
                "intensity_vs_cell_pct": -28.4,
            }
        ],
        "model_info": {
            "pipeline_version": "v4",
            "selection_mode": "dummy_mock",
            "decision_rule": "argmax",
            "architectures": ["mock"],
            "img_sizes": [304],
            "input_modes": ["el_norm_3ch"],
            "tta_enabled": False,
            "temperatures": [1.0],
        },
    }
