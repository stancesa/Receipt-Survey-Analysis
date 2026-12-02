"""Transcript metrics; predictions never become labels automatically."""

import unicodedata


def normalize(text: str) -> str:
    """NFC and whitespace normalization; retain case, punctuation and all digits."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def edit_distance(reference, hypothesis) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, start=1):
        current = [i]
        for j, observed in enumerate(hypothesis, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (expected != observed)))
        previous = current
    return previous[-1]


def transcript_metrics(reference: str, hypothesis: str) -> dict:
    reference, hypothesis = normalize(reference), normalize(hypothesis)
    if not reference:
        raise ValueError("The reference transcript must not be empty")
    words = reference.split()
    char_errors = edit_distance(reference, hypothesis)
    word_errors = edit_distance(words, hypothesis.split())
    return {"cer": char_errors / len(reference), "wer": word_errors / len(words),
            "character_accuracy": max(0.0, 1 - char_errors / len(reference)),
            "word_accuracy": max(0.0, 1 - word_errors / len(words)),
            "character_errors": char_errors, "reference_characters": len(reference),
            "word_errors": word_errors, "reference_words": len(words),
            "exact_match": reference == hypothesis}
