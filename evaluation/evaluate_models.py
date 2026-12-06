from pathlib import Path
from uuid import uuid4

from task_generator.answer_engine import load_scene
from task_generator.questions import generate_questions

from evaluation.model_interface import ask_gemini, MODEL_NAME
from evaluation.results_logger import save_result
from evaluation.answer_normalizer import normalize_answer

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METADATA_DIR = PROJECT_ROOT / "image-generator" / "scene_metadata_v2"

IMAGE_DIR = PROJECT_ROOT / "image-generator" / "generated_images_v2"

METADATA_PATH = METADATA_DIR / "warehouse_005.json"


def evaluate_scene():

    run_id = str(uuid4())

    scene = load_scene(METADATA_PATH)

    image_path = IMAGE_DIR / Path(scene["image_path"]).name

    if not image_path.is_file():
        raise FileNotFoundError(f"Warehouse image not found: {image_path}")

    all_questions = generate_questions(scene)

    questions = [task for task in all_questions if task["evaluation_mode"] == "visual"]

    print("Total generated questions:", len(all_questions))
    print("Visual questions sent to Gemini:", len(questions))
    print("Metadata-only diagnostic questions:", len(all_questions) - len(questions))
    print("=" * 50)
    print("VISIONGUARD AI - MODEL EVALUATION")
    print("=" * 50)

    print("Run ID:", run_id)
    print("Image ID:", scene["image_id"])
    print("Image path:", image_path)
    print("Model:", MODEL_NAME)
    print("Total questions:", len(questions))

    successful = 0
    failed = 0
    correct = 0

    for index, task in enumerate(questions, start=1):

        print("\n" + "-" * 50)
        print(f"Evaluating Question {index}/{len(questions)}")

        question = task["question"]
        reference_answer = task["answer"]
        category = task["category"]

        print("Question:", question)
        print("Reference Answer:", reference_answer)

        try:

            model_answer = ask_gemini(image_path, question)

            normalized_answer = normalize_answer(model_answer, reference_answer)

            is_correct = (
                type(normalized_answer) == type(reference_answer)
                and normalized_answer == reference_answer
            )

            print("Gemini Answer:", model_answer)
            print("Normalized Answer:", normalized_answer)
            print("Correct:", is_correct)

            save_result(
                run_id=run_id,
                image_id=scene["image_id"],
                question=question,
                category=category,
                reference_answer=reference_answer,
                model_answer=model_answer,
                normalized_answer=normalized_answer,
                is_correct=is_correct,
                model_name=MODEL_NAME,
            )

            successful += 1

            if is_correct:
                correct += 1

        except Exception as error:

            failed += 1
            print("Evaluation failed:", error)

    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)

    print("Run ID:", run_id)
    print("Total questions:", len(questions))
    print("Successful predictions:", successful)
    print("Failed predictions:", failed)
    print("Correct predictions:", correct)

    if successful > 0:
        accuracy = (correct / successful) * 100
        print(f"Accuracy: {accuracy:.2f}%")

    print("\nEvaluation completed!")


if __name__ == "__main__":
    evaluate_scene()
