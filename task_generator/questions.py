from pathlib import Path

from task_generator.question_validator import validate_questions

from task_generator.answer_engine import (
    load_scene,
    count_objects,
    get_worker_zone_status,
)

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Metadata file path
METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "warehouse_001.json"


def generate_questions(scene):

    questions = []

    image_id = scene["image_id"]

    # 1. Object-counting questions
    object_types = ["worker", "forklift", "pallet", "rack"]

    for object_type in object_types:

        count = count_objects(scene, object_type)

        questions.append(
            {
                "question": f"How many {object_type}s are visible in the image?",
                "answer": count,
                "category": "object_counting",
                "image_id": image_id,
                "object_type": object_type,
            }
        )

    # 2. Worker safety-zone questions
    zone_results = get_worker_zone_status(scene)

    for result in zone_results:

        question = (
            f"Is worker {result['worker_id']} "
            f"inside safety zone {result['zone_id']}?"
        )

        questions.append(
            {
                "question": question,
                "answer": result["inside"],
                "category": "spatial_reasoning",
                "image_id": image_id,
                "object_id": result["worker_id"],
                "zone_id": result["zone_id"],
            }
        )

    return questions


if __name__ == "__main__":

    # Load scene metadata
    scene = load_scene(METADATA_PATH)

    # Generate questions
    tasks = generate_questions(scene)

    print("Image ID:", scene["image_id"])
    print("Total questions generated:", len(tasks))

    # Display questions
    for index, task in enumerate(tasks, start=1):

        print(f"\nTask {index}")
        print("Question:", task["question"])
        print("Reference Answer:", task["answer"])
        print("Category:", task["category"])

    # Validate generated questions
    errors = validate_questions(tasks, scene)

    print("\n========== VALIDATION RESULTS ==========")

    if errors:

        print("Validation failed!")

        for error in errors:
            print("Error:", error)

    else:
        print("All questions passed validation!")
