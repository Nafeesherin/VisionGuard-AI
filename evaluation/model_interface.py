import os
import time
import mimetypes
from pathlib import Path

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

client = genai.Client(api_key=API_KEY)

MAX_RETRIES = 3
RETRY_DELAYS = [2, 4]


def is_retryable_error(error):
    """Identify temporary Gemini API errors."""

    status_code = getattr(error, "code", None) or getattr(error, "status_code", None)

    if status_code in (429, 503):
        return True

    error_text = str(error).upper()

    return (
        "429" in error_text
        or "503" in error_text
        or "RESOURCE_EXHAUSTED" in error_text
        or "UNAVAILABLE" in error_text
    )


def ask_gemini(image_path, question):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    mime_type, _ = mimetypes.guess_type(str(image_path))

    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError("Unsupported or unknown image format")

    image_bytes = image_path.read_bytes()

    image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)

    prompt = f"""
You are answering a visual benchmark question.

Question: {question}

STRICT OUTPUT RULES:
- For counting questions, return only one integer.
- For yes/no questions, return only True or False.
- If the answer cannot be determined, return Uncertain.
- Do not provide explanations.
- Do not include Markdown, lists, or additional numbers.

Return only the answer.
"""

    for attempt in range(MAX_RETRIES):

        try:
            response = client.models.generate_content(
                model=MODEL_NAME, contents=[prompt, image_part]
            )

            if not response.text:
                raise ValueError("Gemini returned an empty response")

            return response.text.strip()

        except Exception as error:

            if not is_retryable_error(error):
                raise

            if attempt == MAX_RETRIES - 1:
                raise

            delay = RETRY_DELAYS[attempt]

            print(
                f"Temporary Gemini API error. "
                f"Retrying in {delay} seconds "
                f"(attempt {attempt + 2}/{MAX_RETRIES})..."
            )

            time.sleep(delay)


if __name__ == "__main__":
    print("Gemini model interface loaded successfully!")
    print("Model:", MODEL_NAME)
    print("Maximum retries:", MAX_RETRIES)
