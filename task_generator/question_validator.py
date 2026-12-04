VALID_CATEGORIES = {
    "object_counting",
    "spatial_reasoning",
    "attribute_recognition",
    "object_relationship",
}

VALID_OBJECT_TYPES = {"worker", "forklift", "pallet", "rack"}


def validate_questions(questions, scene):
    """Validate generated benchmark questions against scene metadata."""

    errors = []

    valid_object_ids = {obj["object_id"] for obj in scene["objects"]}

    valid_zone_ids = {zone["zone_id"] for zone in scene["safety_zones"]}

    for index, task in enumerate(questions, start=1):

        # Validate question text
        question = task.get("question")

        if not isinstance(question, str) or not question.strip():
            errors.append(f"Task {index}: Missing or invalid question")

        # Validate reference answer
        if "answer" not in task:
            errors.append(f"Task {index}: Missing reference answer")

        # Validate category
        category = task.get("category")

        if category not in VALID_CATEGORIES:
            errors.append(f"Task {index}: Invalid category")

        # Validate image ID
        if task.get("image_id") != scene["image_id"]:
            errors.append(f"Task {index}: Image ID mismatch")

        # Validate object ID
        object_id = task.get("object_id")

        if object_id is not None and object_id not in valid_object_ids:
            errors.append(f"Task {index}: Unknown object ID")

        # Validate zone ID
        zone_id = task.get("zone_id")

        if zone_id is not None and zone_id not in valid_zone_ids:
            errors.append(f"Task {index}: Unknown zone ID")

        # Validate object-counting questions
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

        # Validate spatial reasoning questions
        if category == "spatial_reasoning":

            answer = task.get("answer")

            if not isinstance(answer, bool):
                errors.append(f"Task {index}: Spatial answer must be True or False")

            if object_id is None or object_id not in valid_object_ids:
                errors.append(f"Task {index}: Missing or invalid worker ID")

            else:
                matching_object = next(
                    (obj for obj in scene["objects"] if obj["object_id"] == object_id),
                    None,
                )

                if matching_object["type"] != "worker":
                    errors.append(f"Task {index}: Spatial object must be a worker")

            if zone_id is None or zone_id not in valid_zone_ids:
                errors.append(f"Task {index}: Missing or invalid zone ID")

    return errors
