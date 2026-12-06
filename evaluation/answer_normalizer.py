import re

NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

SPATIAL_RELATIONSHIPS = {
    "fully_inside",
    "partially_inside",
    "outside",
}


def normalize_answer(response, reference_answer):
    if not response:
        return None

    text = str(response).strip().lower()

    # Integer normalization
    if isinstance(reference_answer, int) and not isinstance(reference_answer, bool):

        if re.fullmatch(r"\d+", text):
            return int(text)

        if text in NUMBER_WORDS:
            return NUMBER_WORDS[text]

        match = re.fullmatch(r'\{\s*"answer"\s*:\s*(\d+)\s*\}', text)

        if match:
            return int(match.group(1))

        return None

    # Boolean normalization
    if isinstance(reference_answer, bool):

        if text in ["true", "yes"]:
            return True

        if text in ["false", "no"]:
            return False

        match = re.fullmatch(r'\{\s*"answer"\s*:\s*(true|false)\s*\}', text)

        if match:
            return match.group(1) == "true"

        return None

    # Spatial relationship normalization
    if isinstance(reference_answer, str):

        if reference_answer in SPATIAL_RELATIONSHIPS:

            # Accept exact labels
            if text in SPATIAL_RELATIONSHIPS:
                return text

            # Accept natural-language variations
            aliases = {
                "fully inside": "fully_inside",
                "completely inside": "fully_inside",
                "partially inside": "partially_inside",
                "partially overlapping": "partially_inside",
                "overlapping": "partially_inside",
                "outside": "outside",
                "completely outside": "outside",
            }

            if text in aliases:
                return aliases[text]

            # Accept JSON-style answers
            match = re.fullmatch(r'\{\s*"answer"\s*:\s*"([^"]+)"\s*\}', text)

            if match:
                answer = match.group(1).strip()
                if answer in SPATIAL_RELATIONSHIPS:
                    return answer
                if answer in aliases:
                    return aliases[answer]

            return None

        return text

    return None
