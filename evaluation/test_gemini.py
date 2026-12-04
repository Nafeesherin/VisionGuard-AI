import json
from pathlib import Path
from evaluation.results_logger import save_result
from evaluation.model_interface import MODEL_NAME

from evaluation.model_interface import ask_gemini

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load warehouse metadata
metadata_path = PROJECT_ROOT / "data" / "metadata" / "warehouse_001.json"

with open(metadata_path, "r") as file:
    scene = json.load(file)

# Get image path from metadata
image_path = Path(scene["image_path"])

if not image_path.is_absolute():
    image_path = PROJECT_ROOT / image_path

if not image_path.is_file():
    raise FileNotFoundError(f"Warehouse image not found: {image_path}")

# Generate one test question
question = "How many workers are visible in the image?"

# Calculate reference answer using metadata
reference_answer = sum(1 for obj in scene["objects"] if obj["type"] == "worker")

print("Image ID:", scene["image_id"])
print("Question:", question)
print("Reference Answer:", reference_answer)

# Ask Gemini
print("\nSending image to Gemini...")

model_answer = ask_gemini(image_path, question)

print("\nGemini Answer:", model_answer)

save_result(
    image_id=scene["image_id"],
    question=question,
    category="object_counting",
    reference_answer=reference_answer,
    model_answer=model_answer,
    model_name=MODEL_NAME
)
