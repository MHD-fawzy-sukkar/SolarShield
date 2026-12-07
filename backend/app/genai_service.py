"""Bring-Your-Own-Key (BYOK) GenAI Inspection Note Generator for SolarShield.

Strictly adheres to the Capstone Action Plan safety rules:
  - Passes ONLY validated, structured model outputs (predicted class, calibrated
    probabilities, uncertainty/review flags, input warnings, HiResCAM focus regions).
  - Enforces a fixed structured JSON schema via Pydantic validation.
  - Explicitly forbids inventing temperatures (°C), wattage/power-loss figures,
    physical measurements, or defects not present in the model output.
  - Supports any OpenAI-compatible provider (xAI Grok, Groq, Google Gemini,
    OpenAI, or custom endpoint). User API keys are NEVER logged or stored on disk.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "xai": {
        "label": "xAI Grok",
        "base_url": "https://api.x.ai/v1",
        "default_model": "grok-3-mini",
    },
    "groq": {
        "label": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
    },
    "gemini": {
        "label": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_model": "gemini-2.5-flash",
    },
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
    },
    "custom": {
        "label": "Custom OpenAI-Compatible",
        "base_url": "",
        "default_model": "",
    },
}


class StructuredGenAINote(BaseModel):
    plain_summary: str = Field(
        ...,
        min_length=10,
        max_length=600,
        description="1-2 concise technical sentences summarizing the predicted class and calibrated probability.",
    )
    observations: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="2-3 factual observations grounded strictly in the provided class probabilities, HiResCAM regions, and input warnings.",
    )
    confidence_note: str = Field(
        ...,
        min_length=10,
        max_length=400,
        description="1-2 sentences interpreting calibrated probability, entropy/disagreement, and review_flag status.",
    )
    recommended_actions: list[str] = Field(
        ...,
        min_length=1,
        max_length=4,
        description="2-3 practical technician follow-up steps prioritized by severity and review_flag.",
    )
    disclaimer: str = Field(
        ...,
        min_length=10,
        max_length=400,
        description="Mandatory reminder that this AI-generated note must be reviewed and approved by a qualified PV inspector.",
    )


class GenAIError(RuntimeError):
    """Raised when the external GenAI provider fails or returns an invalid response."""


SYSTEM_PROMPT = """You are a photovoltaic (PV) inspection documentation assistant for SolarShield.
Your task is to draft a concise, structured preliminary inspection note based STRICTLY on the validated JSON screening output provided by the user.

STRICT SAFETY RULES:
1. Use ONLY the facts present in the JSON input (predicted_class, calibrated_probabilities, severity, entropy_ratio, ensemble_disagreement, review_flag, review_reasons, input_warnings, focus_regions).
2. NEVER invent temperature readings (°C/°F), wattage/power-loss percentages, crack dimensions (mm), serial numbers, or defects not present in the JSON output.
3. Describe calibrated probabilities explicitly as calibrated screening probabilities, NEVER as certainty or confirmed diagnoses.
4. Describe HiResCAM focus regions strictly as model-attention regions, NOT pixel-accurate defect segmentation.
5. If review_flag is true or input_warnings is non-empty, explicitly highlight the need for manual verification by a qualified PV inspector.
6. Return ONLY a valid JSON object matching this exact schema (no markdown code fences, no extra prose):
{
  "plain_summary": "string",
  "observations": ["string", "string"],
  "confidence_note": "string",
  "recommended_actions": ["string", "string"],
  "disclaimer": "string"
}"""


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise GenAIError("Model response did not contain a valid JSON object.")
    return json.loads(text[start : end + 1])


def generate_note_with_byok(
    validated_model_output: dict[str, Any],
    provider: str,
    api_key: str,
    model: str | None = None,
    custom_base_url: str | None = None,
    timeout_sec: float = 35.0,
) -> dict[str, Any]:
    """Call user-configured OpenAI-compatible GenAI endpoint using validated model outputs only."""
    key_clean = api_key.strip()
    if not key_clean:
        raise GenAIError("API key is required to generate a GenAI inspection note.")

    prov_key = provider.lower().strip()
    if prov_key not in PROVIDER_PRESETS:
        raise GenAIError(
            f"Unsupported provider '{provider}'. Choose from: {', '.join(PROVIDER_PRESETS.keys())}."
        )

    preset = PROVIDER_PRESETS[prov_key]
    base_url = (custom_base_url or preset["base_url"]).strip().rstrip("/")
    resolved_model = (model or preset["default_model"]).strip()

    if not base_url or not (base_url.startswith("https://") or base_url.startswith("http://")):
        raise GenAIError("A valid http(s) base URL is required for the selected GenAI provider.")
    if not resolved_model:
        raise GenAIError("A model name is required for the selected GenAI provider.")

    # Compact, strictly validated payload — zero raw image blobs or unvalidated guesses
    top_probs = dict(list(validated_model_output.get("calibrated_probabilities", {}).items())[:5])
    compact_facts = {
        "inspection_mode": validated_model_output.get("inspection_mode"),
        "deployment_mode": validated_model_output.get("deployment_mode"),
        "models_used": validated_model_output.get("models_used", []),
        "predicted_class": validated_model_output.get("predicted_class"),
        "severity": validated_model_output.get("severity"),
        "calibrated_confidence": validated_model_output.get("calibrated_confidence"),
        "top_5_calibrated_probabilities": top_probs,
        "entropy_ratio": validated_model_output.get("entropy_ratio"),
        "ensemble_disagreement": validated_model_output.get("ensemble_disagreement"),
        "review_flag": validated_model_output.get("review_flag"),
        "review_reasons": validated_model_output.get("review_reasons", []),
        "input_warnings": validated_model_output.get("input_warnings", []),
        "xai_method": validated_model_output.get("xai_method"),
        "focus_regions": validated_model_output.get("focus_regions", []),
    }

    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {key_clean}",
        "Content-Type": "application/json",
    }
    body: dict[str, Any] = {
        "model": resolved_model,
        "temperature": 0.2,
        "max_tokens": 600,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Draft a structured PV inspection note grounded strictly in this validated screening JSON:\n"
                    + json.dumps(compact_facts, indent=2)
                ),
            },
        ],
    }
    # Request JSON mode where supported (OpenAI, xAI Grok, Groq, Gemini OpenAI-compat)
    body["response_format"] = {"type": "json_object"}

    try:
        with httpx.Client(timeout=timeout_sec) as client:
            resp = client.post(url, headers=headers, json=body)
            # Some custom OpenAI-compatible servers reject response_format; retry once without it
            if resp.status_code == 400 and "response_format" in resp.text.lower():
                body.pop("response_format", None)
                resp = client.post(url, headers=headers, json=body)
    except httpx.TimeoutException as err:
        raise GenAIError(f"GenAI provider timed out after {timeout_sec:.0f}s.") from err
    except httpx.HTTPError as err:
        raise GenAIError(f"Could not reach GenAI provider: {err}") from err

    if resp.status_code in (401, 403):
        raise GenAIError("Authentication failed: check that your API key is valid and has access to this model.")
    if resp.status_code == 429:
        raise GenAIError("Rate limit or quota exceeded on your GenAI provider account.")
    if resp.status_code >= 400:
        snippet = resp.text[:260].strip()
        raise GenAIError(f"GenAI provider error ({resp.status_code}): {snippet}")

    try:
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        parsed_raw = _extract_json_object(content)
        validated = StructuredGenAINote.model_validate(parsed_raw)
    except (KeyError, IndexError, json.JSONDecodeError, ValidationError) as err:
        raise GenAIError(f"GenAI provider returned an invalid structured schema: {err}") from err

    result = validated.model_dump()
    result["ai_generated"] = True
    result["requires_inspector_approval"] = True
    result["severity"] = validated_model_output.get("severity", "medium")
    result["source"] = f"{preset['label']} ({resolved_model})"
    result["provider"] = prov_key
    result["model"] = resolved_model
    return result
