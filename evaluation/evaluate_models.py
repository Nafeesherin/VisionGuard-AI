from pathlib import Path
from uuid import uuid4

from task_generator.answer_engine import load_scene
from task_generator.questions import generate_questions

from evaluation.model_interface import ask_gemini, MODEL_NAME
from evaluation.results_logger import save_result
from evaluation.answer_normalizer import normalize_answer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "warehouse_001.json"


def evaluate_scene():
    run_id = str(uuid4())

    scene = load_scene(METADATA_PATH)

    image_path = Path(scene["image_path"])

    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path

    if not image_path.is_file():
        raise FileNotFoundError(f"Warehouse image not found: {image_path}")

    questions = generate_questions(scene)

    print("=" * 50)
    print("VISIONGUARD AI - MODEL EVALUATION")
    print("=" * 50)

    print("Run ID:", run_id)
    print("Image ID:", scene["image_id"])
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
