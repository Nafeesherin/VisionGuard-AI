VALID_CATEGORIES = {
    "object_counting",
    "spatial_reasoning",
    "attribute_recognition",
    "object_relationship",
}

VALID_OBJECT_TYPES = {"worker", "forklift", "pallet", "rack"}

VALID_SPATIAL_ANSWERS = {
    "fully_inside",
    "partially_inside",
    "outside",
}


def validate_questions(questions, scene):
    """Validate generated benchmark questions against scene metadata."""

    errors = []

    valid_object_ids = {obj["object_id"] for obj in scene["objects"]}

    valid_zone_ids = {zone["zone_id"] for zone in scene["safety_zones"]}

    objects_by_id = {obj["object_id"]: obj for obj in scene["objects"]}

    zones_by_id = {zone["zone_id"]: zone for zone in scene["safety_zones"]}

    for index, task in enumerate(questions, start=1):

        question = task.get("question")

        if not isinstance(question, str) or not question.strip():
            errors.append(f"Task {index}: Missing or invalid question")

        if "answer" not in task:
            errors.append(f"Task {index}: Missing reference answer")

        category = task.get("category")

        if category not in VALID_CATEGORIES:
            errors.append(f"Task {index}: Invalid category")

        if task.get("image_id") != scene["image_id"]:
            errors.append(f"Task {index}: Image ID mismatch")

        object_id = task.get("object_id")

        if object_id is not None and object_id not in valid_object_ids:
            errors.append(f"Task {index}: Unknown object ID")

        zone_id = task.get("zone_id")

        if zone_id is not None and zone_id not in valid_zone_ids:
            errors.append(f"Task {index}: Unknown zone ID")

        # Object-counting validation
        if category == "object_counting":

            object_type = task.get("object_type")
            answer = task.get("answer")

            if object_type not in VALID_OBJECT_TYPES:
                errors.append(f"Task {index}: Invalid object type")

            elif isinstance(answer, bool) or not isinstance(answer, int):
                errors.append(f"Task {index}: Count answer must be an integer")

            else:
                actual_count = sum(
                    1 for obj in scene["objects"] if obj["type"] == object_type
                )

                if answer != actual_count:
                    errors.append(f"Task {index}: Incorrect object count answer")

        # Spatial reasoning validation
        if category == "spatial_reasoning":

            answer = task.get("answer")

            if answer not in VALID_SPATIAL_ANSWERS:
                errors.append(f"Task {index}: Invalid spatial relationship answer")

            if object_id is None or object_id not in valid_object_ids:
                errors.append(f"Task {index}: Missing or invalid worker ID")

            elif objects_by_id[object_id]["type"] != "worker":
                errors.append(f"Task {index}: Spatial object must be a worker")

            if zone_id is None or zone_id not in valid_zone_ids:
                errors.append(f"Task {index}: Missing or invalid zone ID")

            # Check the answer against the geometry
            if (
                object_id in valid_object_ids
                and zone_id in valid_zone_ids
                and objects_by_id[object_id]["type"] == "worker"
                and answer in VALID_SPATIAL_ANSWERS
            ):
                from task_generator.answer_engine import (
                    classify_worker_zone_relationship,
                )

                actual_answer = classify_worker_zone_relationship(
                    objects_by_id[object_id], zones_by_id[zone_id]
                )

                if answer != actual_answer:
                    errors.append(f"Task {index}: Incorrect spatial answer")

    return errors
