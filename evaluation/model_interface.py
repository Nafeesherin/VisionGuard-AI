"""Gemini model interface for VisionGuard AI.

Stage 1 changes (original behaviour preserved where valid):
  * request timeout on the SDK client;
  * bounded retries with exponential backoff + jitter for DNS failures,
    timeouts, connection resets, HTTP 429 and HTTP 5xx;
  * permanent errors (bad key, invalid request, missing model) are NOT retried;
  * every failure is classified and returned as data, never as a fake answer;
  * the API key is redacted from every message that leaves this module;
  * `ask_gemini()` keeps its old contract (returns text, raises on failure);
    `ask_gemini_detailed()` is the new structured entry point.
"""

from __future__ import annotations

import logging
import mimetypes
import os
import random
import re
import socket
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load .env from project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

MODEL_NAME = "gemini-3.5-flash-lite"
GEMINI_HOST = "generativelanguage.googleapis.com"

REQUEST_TIMEOUT_SECONDS = 60
MAX_RETRIES = 4  # maximum ATTEMPTS per request (1 first try + 3 retries)
BACKOFF_BASE_SECONDS = 2.0
BACKOFF_CAP_SECONDS = 30.0
BACKOFF_JITTER = 0.25  # +/-25 %

logger = logging.getLogger("visionguard.gemini")


def _build_client():
    """Create the SDK client with a request timeout (SDK expects ms)."""
    try:
        options = types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000)
        return genai.Client(api_key=API_KEY, http_options=options)
    except (AttributeError, TypeError):
        # Older SDK without HttpOptions(timeout=...): fall back to defaults.
        return genai.Client(api_key=API_KEY)


client = _build_client()


# ---------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------
_KEY_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"(?i)(key|api_key|x-goog-api-key)([=:]\s*)[0-9A-Za-z_\-]{12,}"),
)


def redact(text: Any, limit: int = 500) -> str:
    """Remove the API key (and key-shaped strings) and truncate."""
    value = str(text)
    if API_KEY:
        value = value.replace(API_KEY, "[REDACTED]")
    value = _KEY_PATTERNS[0].sub("[REDACTED]", value)
    value = _KEY_PATTERNS[1].sub(r"\1\2[REDACTED]", value)
    value = " ".join(value.split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


# ---------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------
class EmptyResponseError(Exception):
    """Gemini answered, but with no text."""


class GeminiAPIError(RuntimeError):
    """Raised by legacy ask_gemini(); carries the structured result."""

    def __init__(self, result: dict[str, Any]):
        self.result = result
        super().__init__(f"[{result.get('error_type')}] {result.get('error_message')}")


RETRYABLE_TYPES = frozenset(
    {
        "dns_failure",
        "timeout",
        "connection_error",
        "rate_limited",
        "server_error",
        "empty_response",
    }
)

_DNS_ERRNOS = {11001, 11002, 11003, 11004, -2, -3, -5}
_DNS_TEXT = (
    "getaddrinfo failed",
    "name or service not known",
    "temporary failure in name resolution",
    "nodename nor servname",
    "no address associated with hostname",
)
_CONNECTION_CLASS_NAMES = {
    "ConnectError", "ReadError", "WriteError", "NetworkError", "TransportError",
    "RemoteProtocolError", "ProxyError", "SSLError", "SSLZeroReturnError",
}
_CONNECTION_TEXT = (
    "connection reset", "connection aborted", "connection refused",
    "remote end closed", "server disconnected", "broken pipe",
)
_STATUS_WORDS = (
    ("RESOURCE_EXHAUSTED", 429),
    ("UNAUTHENTICATED", 401),
    ("PERMISSION_DENIED", 403),
    ("INVALID_ARGUMENT", 400),
    ("NOT_FOUND", 404),
    ("DEADLINE_EXCEEDED", 504),
    ("UNAVAILABLE", 503),
    ("INTERNAL", 500),
)


def _exception_chain(error: BaseException):
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen and len(seen) < 10:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _http_status(chain: list[BaseException], text: str) -> int | None:
    for exc in chain:
        for attr in ("code", "status_code"):
            value = getattr(exc, attr, None)
            if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
                return value
    upper = text.upper()
    for word, code in _STATUS_WORDS:
        if word in upper:
            return code
    match = re.search(r"\b(400|401|403|404|408|429|500|502|503|504)\b", text)
    return int(match.group(1)) if match else None


def classify_error(error: BaseException) -> dict[str, Any]:
    """Return {error_type, retryable, http_status, message, exception_class}."""
    chain = list(_exception_chain(error))
    text = " | ".join(str(e) for e in chain)
    lowered = text.lower()
    names = {type(e).__name__ for e in chain}
    status = _http_status(chain, text)

    error_type = "unknown"

    if any(isinstance(e, socket.gaierror) for e in chain) \
            or any(isinstance(e, OSError) and getattr(e, "errno", None) in _DNS_ERRNOS for e in chain) \
            or any(token in lowered for token in _DNS_TEXT):
        error_type = "dns_failure"
    elif any(isinstance(e, EmptyResponseError) for e in chain):
        error_type = "empty_response"
    elif status is not None:
        if status == 429:
            error_type = "rate_limited"
        elif status == 408:
            error_type = "timeout"
        elif status >= 500:
            error_type = "server_error"
        elif status in (401, 403) or "api key not valid" in lowered or "api_key_invalid" in lowered:
            error_type = "auth_error"
        else:
            error_type = "invalid_request"
    elif (
        any(isinstance(e, TimeoutError) for e in chain)
        or any("timeout" in n.lower() for n in names)
        or "timed out" in lowered
    ):
        error_type = "timeout"
    elif (
        any(isinstance(e, ConnectionError) for e in chain)
        or names & _CONNECTION_CLASS_NAMES
        or any(token in lowered for token in _CONNECTION_TEXT)
    ):
        error_type = "connection_error"

    if "api key not valid" in lowered or "api_key_invalid" in lowered:
        error_type = "auth_error"

    return {
        "error_type": error_type,
        "retryable": error_type in RETRYABLE_TYPES,
        "http_status": status,
        "message": redact(text),
        "exception_class": type(error).__name__,
    }


def backoff_delay(attempt: int) -> float:
    """Delay before the retry that follows failed attempt number `attempt`."""
    base = min(BACKOFF_CAP_SECONDS, BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
    jitter = 1 + random.uniform(-BACKOFF_JITTER, BACKOFF_JITTER)
    return base * jitter


def is_retryable_error(error):
    """Backward-compatible helper (previously only 429/503)."""
    return classify_error(error)["retryable"]


# ---------------------------------------------------------------------
# Core call
# ---------------------------------------------------------------------
def call_gemini(contents, *, max_attempts: int | None = None, sleep_fn=time.sleep) -> dict[str, Any]:
    """Send `contents` to Gemini and return a structured result (never raises).

    Success: ok=True, text=<answer>.
    Failure: ok=False, text=None, error_type/error_message/http_status set.
    A failure is NEVER returned as answer text.
    """
    attempts_allowed = max_attempts or MAX_RETRIES
    started = time.monotonic()
    last: dict[str, Any] | None = None
    attempts = 0

    for attempt in range(1, attempts_allowed + 1):
        attempts = attempt
        try:
            response = client.models.generate_content(model=MODEL_NAME, contents=contents)
            text = (response.text or "").strip()
            if not text:
                raise EmptyResponseError("Gemini returned an empty response")
            return {
                "ok": True,
                "text": text,
                "error_type": None,
                "error_message": None,
                "http_status": None,
                "exception_class": None,
                "attempts": attempts,
                "retry_count": attempts - 1,
                "latency_ms": int((time.monotonic() - started) * 1000),
                "model_name": MODEL_NAME,
            }
        except Exception as error:  # noqa: BLE001 - classified below
            last = classify_error(error)
            if not last["retryable"] or attempt == attempts_allowed:
                break
            delay = backoff_delay(attempt)
            logger.warning(
                "Temporary Gemini error (%s). Retrying in %.1fs (attempt %d/%d).",
                last["error_type"], delay, attempt + 1, attempts_allowed,
            )
            sleep_fn(delay)

    assert last is not None
    return {
        "ok": False,
        "text": None,
        "error_type": last["error_type"],
        "error_message": last["message"],
        "http_status": last["http_status"],
        "exception_class": last["exception_class"],
        "attempts": attempts,
        "retry_count": max(0, attempts - 1),
        "latency_ms": int((time.monotonic() - started) * 1000),
        "model_name": MODEL_NAME,
    }


# ---------------------------------------------------------------------
# Image question API
# ---------------------------------------------------------------------
def _load_image_part(image_path):
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    mime_type, _ = mimetypes.guess_type(str(image_path))

    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError("Unsupported or unknown image format")

    return types.Part.from_bytes(data=image_path.read_bytes(), mime_type=mime_type)


def build_individual_prompt(question):
    return f"""
You are answering a visual benchmark question about warehouse safety.

Question: {question}

STRICT OUTPUT RULES:

1. For object-counting questions:
   - Return only one integer.
   - Example: 3

2. For worker and safety-zone relationship questions:
   - Examine the worker's entire visible body.
   - Compare the worker's full bounding box with the safety-zone rectangle.
   - Return exactly one of these labels:
     fully_inside
     partially_inside
     outside

   Definitions:
   - fully_inside: The entire worker is within the safety zone.
   - partially_inside: Some part of the worker overlaps the safety zone,
     but the entire worker is not inside.
   - outside: No positive-area overlap exists between the worker
     and the safety zone.

3. If the answer cannot be determined visually, return:
   Uncertain

4. Do not provide explanations.
5. Do not include Markdown, lists, or additional numbers.
6. Return only the answer.

"""


def ask_gemini_detailed(image_path, question) -> dict[str, Any]:
    """Ask one image question; return a structured result (never raises)."""
    try:
        image_part = _load_image_part(image_path)
    except (OSError, ValueError) as error:
        info = classify_error(error)
        return {
            "ok": False, "text": None, "error_type": "local_file_error",
            "error_message": info["message"], "http_status": None,
            "exception_class": info["exception_class"], "attempts": 0,
            "retry_count": 0, "latency_ms": 0, "model_name": MODEL_NAME,
        }
    return call_gemini([build_individual_prompt(question), image_part])


def ask_gemini(image_path, question):
    """Legacy API: return the answer text, raise on any failure."""
    image_part = _load_image_part(image_path)  # raises FileNotFoundError/ValueError
    result = call_gemini([build_individual_prompt(question), image_part])
    if result["ok"]:
        return result["text"]
    raise GeminiAPIError(result)


# ---------------------------------------------------------------------
# Diagnostics (no secrets)
# ---------------------------------------------------------------------
def _safe_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        return "not set"
    # Strip credentials from URLs such as http://user:pass@proxy:8080
    return re.sub(r"//[^/@]*@", "//[credentials hidden]@", value)


def diagnose_connection(host: str = GEMINI_HOST, port: int = 443, tcp_timeout: float = 5.0) -> dict[str, Any]:
    """Check name resolution and TCP reachability FROM THIS PYTHON PROCESS."""
    report: dict[str, Any] = {"host": host, "api_key_loaded": bool(API_KEY)}
    try:
        from importlib.metadata import version
        report["google_genai_version"] = version("google-genai")
    except Exception:  # noqa: BLE001
        report["google_genai_version"] = "unknown"

    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        addresses = list(dict.fromkeys(info[4][0] for info in infos))
        report["dns_ok"] = True
        report["addresses"] = addresses[:6]
    except OSError as error:
        report["dns_ok"] = False
        report["dns_error"] = redact(error)
        report["dns_errno"] = getattr(error, "errno", None)
        addresses = []

    report["tcp_ok"] = False
    for address in addresses[:3]:
        try:
            with socket.create_connection((address, port), timeout=tcp_timeout):
                report["tcp_ok"] = True
                report["tcp_address"] = address
                break
        except OSError as error:
            report["tcp_error"] = redact(error)

    report["environment"] = {
        name: _safe_env(name)
        for name in (
            "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
            "http_proxy", "https_proxy", "GOOGLE_GEMINI_BASE_URL", "GEMINI_BASE_URL",
        )
    }
    report["model_name"] = MODEL_NAME
    report["timeout_seconds"] = REQUEST_TIMEOUT_SECONDS
    report["max_attempts"] = MAX_RETRIES
    return report


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Gemini interface checks")
    parser.add_argument("--diagnose", action="store_true", help="DNS/TCP check from Python")
    parser.add_argument("--ping", action="store_true", help="send one tiny text-only request")
    args = parser.parse_args()

    print("Gemini model interface loaded successfully!")
    print("Model:", MODEL_NAME)
    print("Maximum attempts per request:", MAX_RETRIES)
    if args.diagnose:
        print(json.dumps(diagnose_connection(), indent=2))
    if args.ping:
        print(json.dumps(call_gemini(["Reply with the single word: OK"]), indent=2))
