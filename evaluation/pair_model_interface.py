"""Gemini adapter for true two-image counterfactual comparison calls.

Uses the shared Stage 1 call_gemini() implementation for retries,
timeouts, error classification, redaction, and structured results.
Both images are submitted together in a single multimodal request with
explicit ordering: 1) Inside image, 2) Outside image.
"""

import mimetypes
import os
import re
from pathlib import Path

from google.genai import types

from evaluation.model_interface import call_gemini, MODEL_NAME


_KEY_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"([?&](?:api_)?key=)[^&\s\"']+"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
)


def redact_secrets(text):
    """Remove any API keys or bearer tokens from error/diagnostic strings."""
    if text is None:
        return None
    cleaned = str(text)
    env_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if env_key and len(env_key) >= 8:
        cleaned = cleaned.replace(env_key, "[REDACTED]")
    for idx, pattern in enumerate(_KEY_PATTERNS):
        if idx == 0:
            cleaned = pattern.sub("[REDACTED]", cleaned)
        else:
            cleaned = pattern.sub(r"\1[REDACTED]", cleaned)
    return cleaned


def build_pair_prompt(question):
    """Build the counterfactual comparison prompt with explicit image ordering."""
    return f"""You are evaluating a paired visual counterfactual benchmark for warehouse safety.

You will receive TWO images in this exact order:
1. Image 1 (INSIDE IMAGE): the baseline scene showing the worker and the highlighted safety zone.
2. Image 2 (OUTSIDE IMAGE): the counterfactual scene showing the same worker and the same highlighted safety zone.

Question: {question}

Compare the same worker and the same highlighted safety zone across Image 1 (inside) and Image 2 (outside).
Return exactly one transition token in the form <image1_state>-><image2_state> using only:
- fully_inside
- partially_inside
- outside

Allowed examples:
fully_inside->outside
partially_inside->outside
fully_inside->partially_inside
outside->fully_inside
fully_inside->fully_inside
outside->outside
or return Uncertain if either image or the worker-zone correspondence cannot be judged visually.

Do not infer from filenames or metadata.
Do not explain.
Return only the single token.
"""


def _normalize_gemini_response(raw_response, default_model_name):
    """Normalize structured response dict from call_gemini()."""
    if not isinstance(raw_response, dict):
        return {
            "ok": True,
            "text": "" if raw_response is None else str(raw_response),
            "error_type": None,
            "error_message": None,
            "attempts": 1,
            "retry_count": 0,
            "http_status": None,
            "latency_ms": None,
            "model_name": default_model_name,
        }

    ok = bool(raw_response.get("ok", True))
    return {
        "ok": ok,
        "text": None if not ok else ("" if raw_response.get("text") is None else str(raw_response.get("text"))),
        "error_type": None if ok else (raw_response.get("error_type") or "api_error"),
        "error_message": None if ok else redact_secrets(raw_response.get("error_message") or "Gemini request failed"),
        "attempts": raw_response.get("attempts", 1),
        "retry_count": raw_response.get("retry_count", 0),
        "http_status": raw_response.get("http_status"),
        "latency_ms": raw_response.get("latency_ms"),
        "model_name": raw_response.get("model_name") or default_model_name,
    }


def ask_gemini_pair_detailed(inside_image_path, outside_image_path, question):
    """Evaluate an inside/outside image pair in one Gemini request.

    Returns the same structured result contract as call_gemini():
    ok, text, error_type, error_message, attempts, retry_count,
    http_status, latency_ms, and model_name.
    """
    inside = Path(inside_image_path)
    outside = Path(outside_image_path)

    # Check that both image files exist.
    for path in (inside, outside):
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

    # Validate image formats.
    inside_mime = mimetypes.guess_type(str(inside))[0]
    outside_mime = mimetypes.guess_type(str(outside))[0]

    if (
        not inside_mime
        or not inside_mime.startswith("image/")
        or not outside_mime
        or not outside_mime.startswith("image/")
    ):
        raise ValueError("Both pair files must be supported image formats")

    prompt = build_pair_prompt(question)

    # Both images are included in ONE Gemini request in explicit order:
    # 1. Inside image, 2. Outside image.
    inside_part = types.Part.from_bytes(
        data=inside.read_bytes(),
        mime_type=inside_mime,
    )
    outside_part = types.Part.from_bytes(
        data=outside.read_bytes(),
        mime_type=outside_mime,
    )

    contents = [
        prompt,
        "Image 1 (INSIDE IMAGE):",
        inside_part,
        "Image 2 (OUTSIDE IMAGE):",
        outside_part,
    ]

    raw_response = call_gemini(contents)
    return _normalize_gemini_response(raw_response, MODEL_NAME)
