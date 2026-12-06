"""Production EL inference module for SolarShield FastAPI backend.

Loads frozen weights + el_config.json once on CPU, validates incoming images,
runs calibrated prediction (single model or Top-2 ensemble + optional TTA),
flags uncertain uploads for human review, and optionally attaches Grad-CAM
attention maps and structured GenAI inspection notes.
"""

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import uuid

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

MODEL_DIR = Path(__file__).resolve().parent
EL_DIR = MODEL_DIR.parent
for p in (str(EL_DIR), str(MODEL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from el_augmentations import get_el_eval_transform, get_tta_tensors
from el_models import NUM_CLASSES, build_el_model

DEFAULT_CONFIG_PATH = MODEL_DIR / "artifacts" / "el_config.json"


class InvalidELImageError(ValueError):
    """Raised when an upload is unreadable, constant, or clearly not a grayscale EL cell."""


def _open_image(image_input):
    """Accept a PIL Image, file path, or raw image bytes (e.g. from FastAPI UploadFile)."""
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


def check_image_sanity(image, limits):
    """Layer 1 OOD guard: check format, non-constant pixels, aspect ratio, and grayscale color."""
    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)

    # Reject completely flat/blank images (keep valid dark defective cells like cell1836.png!)
    if float(arr.max() - arr.min()) < 1.0:
        raise InvalidELImageError("Uploaded image is completely blank/constant.")

    # Check if the upload is clearly a color photo (e.g. thermal rainbow image or regular photo)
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


def _gradcam_target_layer(model, model_name):
    if model_name == "resnet18":
        return [model.layer4[-1]], None
    if model_name == "densenet121":
        return [model.features.norm5], None
    if model_name == "efficientnet_b0":
        return [model.features[-1]], None
    if model_name == "convnext_tiny":
        return [model.features[-1][-1]], None
    if model_name == "swin_t":
        return [model.features[-1][-1].norm1], lambda t: t.permute(0, 3, 1, 2)
    return None, None


def generate_gradcam_base64(model, model_name, rgb_image, input_tensor, class_idx, img_size=224):
    """Optional attention overlay returned as (label, base64_png).

    Uses HiResCAM for CNNs (provably faithful element-wise attribution) and
    GradCAM++ for Swin-Tiny. Strictly a model-attention visualization — NOT
    pixel-level crack segmentation. Returns (None, None) if grad-cam isn't installed.
    """
    try:
        from pytorch_grad_cam import GradCAMPlusPlus, HiResCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    except ImportError:
        return None, None

    layers, reshape_fn = _gradcam_target_layer(model, model_name)
    if layers is None:
        return None, None

    cam_cls = GradCAMPlusPlus if model_name == "swin_t" else HiResCAM
    cam_name = "Grad-CAM++" if model_name == "swin_t" else "HiResCAM"
    resized = np.asarray(rgb_image.resize((img_size, img_size)), dtype=np.float32) / 255.0
    # Ensure gradients are enabled even if caller wrapped predict() in torch.no_grad()
    with torch.enable_grad():
        with cam_cls(model=model, target_layers=layers, reshape_transform=reshape_fn) as cam:
            mask = cam(input_tensor=input_tensor.clone().detach(), targets=[ClassifierOutputTarget(int(class_idx))])[0]
    overlay = show_cam_on_image(resized, mask, use_rgb=True)

    buf = BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")
    return f"Model Attention Visualization ({cam_name})", base64.b64encode(buf.getvalue()).decode("ascii")


def _fallback_inspection_note(prediction):
    """Offline template fallback so the UI still gets a clean note if the LLM API is unavailable."""
    cls = prediction["predicted_class"]
    conf_pct = round(prediction["confidence"] * 100.0, 1)
    if prediction["review_flag"]:
        reasons = ", ".join(prediction.get("review_reasons", [])) or "uncertainty threshold"
        conf_note = f"Flagged for manual review ({reasons}); calibrated confidence is {conf_pct}%."
        actions = [
            "Have a qualified technician inspect this solar cell visually.",
            "Verify the uploaded photo is a clear, cropped single-cell grayscale EL image.",
        ]
    else:
        conf_note = f"Calibrated confidence is {conf_pct}%, above our validation review threshold."
        actions = [
            "Review the class probability breakdown alongside the EL cell image.",
            "Prioritize this module for technician follow-up if moderate or confirmed defects are indicated.",
        ]
    return {
        "plain_summary": f"Preliminary EL screening classified this solar cell as '{cls}'.",
        "confidence_note": conf_note,
        "recommended_actions": actions,
        "disclaimer": "AI visual screening prototype only; does not measure crack size or power loss and requires qualified inspector review.",
        "source": "fallback_template",
    }


def generate_inspection_note(prediction):
    """Generate a short structured inspection note using Gemini API (with safe offline fallback)."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return _fallback_inspection_note(prediction)

    try:
        from google import genai
        from google.genai import types
        from pydantic import BaseModel, Field

        class InspectionNote(BaseModel):
            plain_summary: str = Field(description="1-2 plain-language sentences explaining the predicted EL category.")
            confidence_note: str = Field(description="1-2 sentences interpreting the calibrated confidence and any review flag.")
            recommended_actions: list[str] = Field(description="2-3 short practical next steps for a technician or trainee.")
            disclaimer: str = Field(description="Brief reminder that qualified inspector review is required.")

        system_prompt = (
            "You write concise, plain-English screening notes for SolarShield (an EL solar-cell AI prototype). "
            "Use ONLY the provided JSON fields. Never claim measured crack size, exact power loss, efficiency drop, "
            "or electrical safety certification. If review_flag is true, clearly advise manual human review."
        )
        # Send only compact prediction facts (never large base64 images)
        compact = {k: v for k, v in prediction.items() if k not in {"attention_map_base64", "ai_inspection_note"}}

        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"Explain this SolarShield EL screening prediction:\n{json.dumps(compact, indent=2)}",
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=InspectionNote,
                temperature=0.2,
            ),
        )
        note = json.loads(resp.text)
        note["source"] = "gemini-2.5-flash"
        return note
    except Exception:
        return _fallback_inspection_note(prediction)


class ELPredictor:
    """Loads frozen EL checkpoint(s) once on CPU and serves calibrated predictions."""

    def __init__(self, config_path=DEFAULT_CONFIG_PATH, device="cpu"):
        self.config_path = Path(config_path).resolve()
        self.artifacts_dir = self.config_path.parent
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.device = torch.device(device)

        self.img_size = int(self.config.get("img_size", 224))
        self.class_names = self.config["class_names"]
        self.eval_tf = get_el_eval_transform(self.img_size)
        self.limits = self.config.get("image_sanity_limits", {})
        self.thresholds = self.config.get("review_thresholds", {})

        self.models = []
        for entry in self.config["models"]:
            model = build_el_model(entry["model_name"], num_classes=NUM_CLASSES, pretrained=False)
            weights_path = self.artifacts_dir / entry["weights_file"]
            state_dict = torch.load(weights_path, map_location=self.device, weights_only=True)
            model.load_state_dict(state_dict)
            model.to(self.device).eval()
            self.models.append({
                "model_name": entry["model_name"],
                "model": model,
                "temperature": float(entry.get("temperature", 1.0)),
                "tta_enabled": bool(entry.get("tta_enabled", False)),
            })

    def _predict_one_model(self, entry, rgb_image):
        with torch.inference_mode():
            if entry["tta_enabled"]:
                batch = get_tta_tensors(rgb_image, img_size=self.img_size).to(self.device)
                logits = entry["model"](batch).mean(dim=0)
            else:
                x = self.eval_tf(rgb_image).unsqueeze(0).to(self.device)
                logits = entry["model"](x)[0]
            probs = F.softmax(logits / entry["temperature"], dim=0).cpu().numpy()
        return probs

    def predict(self, image_input, *, include_gradcam=False, include_ai_note=False):
        """Run full EL screening pipeline and return the standardized JSON dictionary."""
        raw_img = _open_image(image_input)
        rgb_img, review_reasons = check_image_sanity(raw_img, self.limits)

        per_model_probs = []
        per_model_preds = []
        for entry in self.models:
            probs = self._predict_one_model(entry, rgb_img)
            per_model_probs.append(probs)
            per_model_preds.append(int(np.argmax(probs)))

        final_probs = np.mean(per_model_probs, axis=0)
        pred_idx = int(np.argmax(final_probs))
        confidence = float(final_probs[pred_idx])
        entropy = _normalized_entropy(final_probs)

        # Layer 2 OOD / uncertainty gate
        if confidence < self.thresholds.get("conf_threshold", 0.60):
            review_reasons.append("low_calibrated_confidence")
        if entropy > self.thresholds.get("entropy_threshold", 0.70):
            review_reasons.append("high_prediction_entropy")
        if len(per_model_preds) > 1 and self.thresholds.get("flag_on_ensemble_disagreement", True):
            if len(set(per_model_preds)) > 1:
                review_reasons.append("ensemble_model_disagreement")

        result = {
            "inspection_id": str(uuid.uuid4()),
            "modality": "el",
            "predicted_class_id": pred_idx,
            "predicted_class": self.class_names[pred_idx],
            "confidence": round(confidence, 4),
            "calibrated": True,
            "probabilities": {
                name: round(float(prob), 4) for name, prob in zip(self.class_names, final_probs)
            },
            "entropy": round(entropy, 4),
            "review_flag": len(review_reasons) > 0,
            "review_reasons": review_reasons,
            "model_info": {
                "selection_mode": self.config.get("selection_mode", "single_model"),
                "architectures": [m["model_name"] for m in self.models],
                "tta_enabled": any(m["tta_enabled"] for m in self.models),
                "temperatures": [m["temperature"] for m in self.models],
            },
        }

        if include_gradcam:
            # Prefer a supported CNN branch for faithful HiResCAM when using a Top-2 ensemble
            supported = [m for m in self.models if _gradcam_target_layer(m["model"], m["model_name"])[0] is not None]
            cam_entry = next((m for m in supported if m["model_name"] != "swin_t"), supported[0] if supported else None)
            if cam_entry is not None:
                x = self.eval_tf(rgb_img).unsqueeze(0).to(self.device)
                cam_label, cam_b64 = generate_gradcam_base64(
                    cam_entry["model"], cam_entry["model_name"], rgb_img, x, pred_idx, img_size=self.img_size
                )
            else:
                cam_label, cam_b64 = None, None
            result["attention_map_label"] = cam_label or "Model Attention Visualization"
            result["attention_map_base64"] = cam_b64

        if include_ai_note:
            result["ai_inspection_note"] = generate_inspection_note(result)

        return result


# Shared singleton predictor for simple FastAPI usage (`from el.model.el_inference import predict_el`)
_PREDICTOR = None


def predict_el(image_input, config_path=DEFAULT_CONFIG_PATH, include_gradcam=False, include_ai_note=False):
    """Load the frozen EL model once and return a calibrated prediction dictionary."""
    global _PREDICTOR
    if _PREDICTOR is None or Path(config_path).resolve() != _PREDICTOR.config_path:
        _PREDICTOR = ELPredictor(config_path=config_path, device="cpu")
    return _PREDICTOR.predict(image_input, include_gradcam=include_gradcam, include_ai_note=include_ai_note)


def predict_el_dummy(image_input=None):
    """Mock response matching the exact production JSON schema for early frontend/backend integration."""
    if image_input is not None:
        _open_image(image_input)  # still verifies the upload is a valid image
    return {
        "inspection_id": str(uuid.uuid4()),
        "modality": "el",
        "predicted_class_id": 3,
        "predicted_class": "1 (Confirmed Defect)",
        "confidence": 0.82,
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
        "model_info": {
            "selection_mode": "dummy_mock",
            "architectures": ["mock"],
            "tta_enabled": False,
            "temperatures": [1.0],
        },
    }
