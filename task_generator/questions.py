from pathlib import Path

from task_generator.question_validator import validate_questions

from task_generator.answer_engine import (
    load_scene,
    count_objects,
    get_worker_zone_status,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METADATA_DIR = PROJECT_ROOT / "image-generator" / "scene_metadata_v2"

METADATA_PATH = METADATA_DIR / "warehouse_004.json"


def describe_worker_position(worker, scene):
    """Describe a worker using its visible position in the image."""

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


def generate_questions(scene):
    """Generate counting and two types of spatial questions."""

    questions = []
    image_id = scene["image_id"]

    # 1. Object-counting questions
    object_types = ["worker", "forklift", "pallet", "rack"]

    for object_type in object_types:

        questions.append(
            {
                "question": f"How many {object_type}s are visible in the image?",
                "answer": count_objects(scene, object_type),
                "category": "object_counting",
                "image_id": image_id,
                "object_type": object_type,
                "question_style": "visual",
                "evaluation_mode": "visual",
            }
        )

    # 2. Spatial questions
    zone_results = get_worker_zone_status(scene)

    workers = {
        obj["object_id"]: obj for obj in scene["objects"] if obj["type"] == "worker"
    }

    # Check whether position descriptions uniquely identify workers.
    position_descriptions = {
        worker_id: describe_worker_position(worker, scene)
        for worker_id, worker in workers.items()
    }

    if len(set(position_descriptions.values())) != len(workers):
        raise ValueError(
            "Two or more workers occupy the same visual grid region. "
            "A more distinctive visual reference is needed."
        )

    for result in zone_results:

        worker_id = result["worker_id"]
        zone_id = result["zone_id"]
        relationship = result["relationship"]

        # 2A. Metadata-ID diagnostic question
        questions.append(
            {
                "question": (
                    f"What is the relationship between worker {worker_id} "
                    f"and safety zone {zone_id}?"
                ),
                "answer": relationship,
                "category": "spatial_reasoning",
                "image_id": image_id,
                "object_id": worker_id,
                "zone_id": zone_id,
                "question_style": "id_based",
                "evaluation_mode": "metadata_only",
            }
        )

        # 2B. Visually grounded question for Gemini
        position = position_descriptions[worker_id]

        questions.append(
            {
                "question": (
                    f"What is the relationship between the worker in the "
                    f"{position} area of the image and the highlighted "
                    f"safety zone?"
                ),
                "answer": relationship,
                "category": "spatial_reasoning",
                "image_id": image_id,
                "object_id": worker_id,
                "zone_id": zone_id,
                "question_style": "visual_reference",
                "evaluation_mode": "visual",
            }
        )

    return questions


if __name__ == "__main__":

    scene = load_scene(METADATA_PATH)
    tasks = generate_questions(scene)

    print("Image ID:", scene["image_id"])
    print("Total questions generated:", len(tasks))

    for index, task in enumerate(tasks, start=1):

        print(f"\nTask {index}")
        print("Question:", task["question"])
        print("Reference Answer:", task["answer"])
        print("Style:", task["question_style"])
        print("Evaluation mode:", task["evaluation_mode"])

    errors = validate_questions(tasks, scene)

    print("\n========== VALIDATION RESULTS ==========")

    if errors:
        print("Validation failed!")
        for error in errors:
            print("Error:", error)
    else:
        print("All questions passed validation!")
