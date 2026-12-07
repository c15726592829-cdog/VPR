"""Deterministic final-answer extraction and benchmark-specific verification."""

from dataclasses import dataclass
from fractions import Fraction
import re


BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
NUMERIC = re.compile(rf"(?:{NUMBER})(?:\s*/\s*(?:{NUMBER}))?")
FRACTION = re.compile(rf"([+-]?)\\(?:dfrac|tfrac|frac)\{{({NUMBER})\}}\{{({NUMBER})\}}")


@dataclass(frozen=True)
class Verdict:
    extracted_answer: str | None
    verification_status: str
    correct: bool


def boxed_answer(text):
    matches = list(BOX.finditer(text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    for index in range(start, len(text)):
        brace = text[index]
        if brace not in "{}" or (index > 0 and text[index - 1] == "\\"):
            continue
        depth += 1 if brace == "{" else -1
        if depth == 0:
            return text[start:index].strip() or None
    return None


def _number(text):
    text = text.strip().replace(r"\$", "$").strip("$").strip()
    fraction = FRACTION.fullmatch(text)
    if fraction:
        sign, numerator, denominator = fraction.groups()
        try:
            return (-1 if sign == "-" else 1) * Fraction(numerator.replace(",", "")) / Fraction(denominator.replace(",", ""))
        except ZeroDivisionError:
            return None
    if not NUMERIC.fullmatch(text):
        return None
    parts = [Fraction(piece.strip().replace(",", "")) for piece in text.split("/")]
    return parts[0] if len(parts) == 1 else parts[0] / parts[1] if parts[1] else None


def _symbolic(text, timeout):
    from math_verify import LatexExtractionConfig, parse

    if not text or len(text) > 512 or text.count("{") > 48:
        return []
    return parse(
        "$" + text + "$",
        extraction_config=[LatexExtractionConfig(boxed_match_priority=-1)],
        fallback_mode="no_fallback",
        extraction_mode="first_match",
        parsing_timeout=timeout,
        raise_on_error=True,
    )


def verify_answer(dataset, text, truth, *, timeout=5):
    answer = boxed_answer(text)
    if answer is None:
        return Verdict(None, "answer_missing", False)
    if dataset == "gsm8k":
        supplied, expected = _number(answer), _number(truth)
        if expected is None:
            return Verdict(answer, "gold_unparseable", False)
        if supplied is None:
            return Verdict(answer, "answer_unparseable", False)
        return Verdict(answer, "correct" if supplied == expected else "incorrect", supplied == expected)
    if dataset != "math":
        raise ValueError(f"Unknown dataset {dataset!r}.")
    from math_verify import verify
    from math_verify.errors import TimeoutException

    try:
        expected = _symbolic(truth, timeout)
        if not expected:
            return Verdict(answer, "gold_unparseable", False)
        supplied = _symbolic(answer, timeout)
        if not supplied:
            return Verdict(answer, "answer_unparseable", False)
        correct = bool(verify(expected, supplied, strict=True, timeout_seconds=timeout, raise_on_error=True))
        return Verdict(answer, "correct" if correct else "incorrect", correct)
    except TimeoutException:
        return Verdict(answer, "verification_timeout", False)
    except (ValueError, SyntaxError, TypeError):
        return Verdict(answer, "verification_error", False)
