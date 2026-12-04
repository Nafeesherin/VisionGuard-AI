import json
from pathlib import Path
from collections import defaultdict
from uuid import uuid4

from task_generator.answer_engine import (
    load_scene,
    classify_worker_zone_relationship,
)

from evaluation.model_interface import ask_gemini, MODEL_NAME
from evaluation.answer_normalizer import normalize_answer
from evaluation.results_logger import save_result

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_DIR = PROJECT_ROOT / "image-generator" / "scene_metadata_v2"
IMAGE_DIR = PROJECT_ROOT / "image-generator" / "generated_images_v2"


def find_pairs():
    """Group metadata files by pair_id."""

    pairs = defaultdict(list)

    for metadata_path in METADATA_DIR.glob("*.json"):
        scene = load_scene(metadata_path)
        pair_id = scene.get("pair_id")

        if pair_id:
            pairs[pair_id].append((metadata_path, scene))

    return pairs


def find_moved_worker(inside_scene, outside_scene):
    """Identify the worker whose coordinates changed."""

    inside_workers = {
        obj["object_id"]: obj
        for obj in inside_scene["objects"]
        if obj["type"] == "worker"
    }

    outside_workers = {
        obj["object_id"]: obj
        for obj in outside_scene["objects"]
        if obj["type"] == "worker"
    }

    if inside_workers.keys() != outside_workers.keys():
        raise ValueError("Worker IDs differ between paired scenes.")

    moved_workers = []

    for worker_id in inside_workers:
        inside = inside_workers[worker_id]
        outside = outside_workers[worker_id]

        if (inside["x"], inside["y"]) != (outside["x"], outside["y"]):
            moved_workers.append(worker_id)

    if len(moved_workers) != 1:
        raise ValueError(
            f"Expected exactly one moved worker, found {len(moved_workers)}."
        )

    return moved_workers[0]


def get_worker_and_zones(scene, worker_id):
    worker = next(obj for obj in scene["objects"] if obj["object_id"] == worker_id)

    zones = [
        zone for zone in scene["safety_zones"] if zone["type"] == "forklift_safety_zone"
    ]

    if not zones:
        raise ValueError("No forklift safety zones found.")

    return worker, zones


def classify_against_all_zones(worker, zones):
    relationships = [classify_worker_zone_relationship(worker, zone) for zone in zones]

    if "fully_inside" in relationships:
        return "fully_inside"

    if "partially_inside" in relationships:
        return "partially_inside"

    return "outside"


def describe_worker_position(worker, scene):
    """Describe the worker's approximate position in the image."""

    x = worker["x"] / scene["image_width"]
    y = worker["y"] / scene["image_height"]

    if x < 1 / 3:
        horizontal = "left"
    elif x < 2 / 3:
        horizontal = "center"
    else:
        horizontal = "right"

    if y < 0.35:
        vertical = "upper"
    elif y < 0.60:
        vertical = "middle"
    else:
        vertical = "lower"

    return f"{vertical}-{horizontal}"


def evaluate_variant(scene, worker_id, variant, pair_id, run_id):
    """Evaluate one image in a counterfactual pair."""

    image_path = IMAGE_DIR / Path(scene["image_path"]).name

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    worker, zones = get_worker_and_zones(scene, worker_id)

    reference_answer = classify_against_all_zones(worker, zones)
    position = describe_worker_position(worker, scene)

    question = (
        f"Look at the worker in the {position} part of the image. "
        "Is the worker's entire visible body fully inside, partially "
        "inside, or outside the forklift safety zone? "
        "Answer using exactly one label: fully_inside, "
        "partially_inside, or outside. "
        "Consider the worker's whole body, not just the center."
    )

    print(f"\nPair: {pair_id} | Variant: {variant}")
    print("Image:", scene["image_id"])
    print("Target worker:", worker_id)
    print("Ground truth:", reference_answer)
    print("Question:", question)

    model_answer = ask_gemini(image_path, question)

    normalized_answer = normalize_answer(
        model_answer,
        reference_answer,
    )

    is_correct = (
        type(normalized_answer) == type(reference_answer)
        and normalized_answer == reference_answer
    )

    print("Gemini answer:", model_answer)
    print("Normalized answer:", normalized_answer)
    print("Correct:", is_correct)

    save_result(
        run_id=run_id,
        image_id=scene["image_id"],
        question=question,
        category="spatial_reasoning",
        reference_answer=reference_answer,
        model_answer=model_answer,
        normalized_answer=normalized_answer,
        is_correct=is_correct,
        model_name=MODEL_NAME,
        pair_id=pair_id,
        variant=variant,
        question_style="visual_reference",
        evaluation_mode="visual",
    )

    return {
        "variant": variant,
        "reference": reference_answer,
        "prediction": normalized_answer,
        "correct": is_correct,
    }


def evaluate_pairs():
    run_id = str(uuid4())
    pairs = find_pairs()

    print("=" * 55)
    print("VISIONGUARD AI - COUNTERFACTUAL EVALUATION")
    print("=" * 55)
    print("Model:", MODEL_NAME)
    print("Run ID:", run_id)
    print("Pairs discovered:", len(pairs))

    total_pairs = 0
    pair_correct = 0
    consistent_pairs = 0
    failed_pairs = 0

    for pair_id, entries in sorted(pairs.items()):

        try:
            if len(entries) != 2:
                raise ValueError(f"{pair_id} must contain exactly two metadata files.")

            variants = {scene.get("variant"): scene for _, scene in entries}

            if set(variants) != {"inside", "outside"}:
                raise ValueError(f"{pair_id} must have inside and outside variants.")

            inside_scene = variants["inside"]
            outside_scene = variants["outside"]

            if inside_scene["image_width"] != outside_scene["image_width"]:
                raise ValueError("Image widths do not match.")

            if inside_scene["image_height"] != outside_scene["image_height"]:
                raise ValueError("Image heights do not match.")

            worker_id = find_moved_worker(
                inside_scene,
                outside_scene,
            )

            # Validate the ground truth before calling Gemini.
            inside_worker, inside_zones = get_worker_and_zones(inside_scene, worker_id)

            outside_worker, outside_zones = get_worker_and_zones(
                outside_scene, worker_id
            )

            inside_ground_truth = classify_against_all_zones(
                inside_worker, inside_zones
            )

            outside_ground_truth = classify_against_all_zones(
                outside_worker, outside_zones
            )

            if inside_ground_truth != "fully_inside":
                raise ValueError(
                    "Inside variant has invalid ground truth: " f"{inside_ground_truth}"
                )

            if outside_ground_truth != "outside":
                raise ValueError(
                    "Outside variant has invalid ground truth: "
                    f"{outside_ground_truth}"
                )

            print("\n" + "=" * 55)
            print("Evaluating pair:", pair_id)
            print("Moved worker:", worker_id)

            inside_result = evaluate_variant(
                inside_scene, worker_id, "inside", pair_id, run_id
            )

            outside_result = evaluate_variant(
                outside_scene, worker_id, "outside", pair_id, run_id
            )

            total_pairs += 1

            both_correct = inside_result["correct"] and outside_result["correct"]

            expected_transition = (
                inside_result["prediction"] == "fully_inside"
                and outside_result["prediction"] == "outside"
            )

            if both_correct:
                pair_correct += 1

            if expected_transition:
                consistent_pairs += 1

            print("\nPair accuracy:", both_correct)
            print("Expected counterfactual transition:", expected_transition)

        except Exception as error:
            failed_pairs += 1
            print(f"\nPair {pair_id} failed: {error}")

    print("\n" + "=" * 55)
    print("COUNTERFACTUAL EVALUATION SUMMARY")
    print("=" * 55)
    print("Run ID:", run_id)
    print("Pairs evaluated:", total_pairs)
    print("Pairs failed:", failed_pairs)

    if total_pairs:
        print(f"Pair accuracy: {pair_correct / total_pairs * 100:.2f}%")
        print(
            "Counterfactual consistency: "
            f"{consistent_pairs / total_pairs * 100:.2f}%"
        )

    print("\nEvaluation completed!")


if __name__ == "__main__":
    evaluate_pairs()
