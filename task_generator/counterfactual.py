from answer_engine import get_worker_zone_status


def generate_counterfactual_questions(scene_a, scene_b):

    questions = []

    # Check that both scenes belong to the same pair
    if scene_a["pair_id"] != scene_b["pair_id"]:
        raise ValueError("Scenes do not belong to the same pair")

    results_a = get_worker_zone_status(scene_a)
    results_b = get_worker_zone_status(scene_b)

    for result_a in results_a:

        for result_b in results_b:

            # Match the same worker and safety zone
            if (
                result_a["worker_id"] == result_b["worker_id"]
                and result_a["zone_id"] == result_b["zone_id"]
            ):

                # Keep only pairs where the answer changes
                if result_a["inside"] != result_b["inside"]:

                    questions.append(
                        {
                            "pair_id": scene_a["pair_id"],
                            "question": (
                                "Is the worker inside the " "forklift safety zone?"
                            ),
                            "image_a_id": scene_a["image_id"],
                            "image_b_id": scene_b["image_id"],
                            "answer_a": result_a["inside"],
                            "answer_b": result_b["inside"],
                            "category": "counterfactual_reasoning",
                        }
                    )

    return questions
