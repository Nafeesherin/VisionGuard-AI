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


def normalize_answer(response, reference_answer):
    if not response:
        return None

    text = str(response).strip().lower()

    # Integer normalization
    if isinstance(reference_answer, int) and not isinstance(reference_answer, bool):

        # Accept a single numeric answer
        if re.fullmatch(r"\d+", text):
            return int(text)

        # Accept a single number written in words
        if text in NUMBER_WORDS:
            return NUMBER_WORDS[text]

        # Accept a JSON-style answer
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

        # Accept a JSON-style answer
        match = re.fullmatch(r'\{\s*"answer"\s*:\s*(true|false)\s*\}', text)

        if match:
            return match.group(1) == "true"

        return None

    if isinstance(reference_answer, str):
        return text

    return None
