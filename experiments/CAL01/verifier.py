"""CAL01-V1.0 candidate, frozen before the PRE01 comparison."""

from itertools import combinations
import re

from vpr.verification import Verdict, verify_answer


VERSION = "CAL01-V1.0"
BOX = re.compile(r"\\(?:boxed|fbox)\b")
CUE = re.compile(
    r"(?:^|(?<=[.!?])\s+)[ \t#]*(?:\*\*)?"
    r"(?:final answer\s*(?::|\bis\b)?|(?:the )?answer\s*(?::|\bis\b))"
    r"[ \t]*(?:\*\*)?[ \t]*(?P<answer>.*)$", re.IGNORECASE | re.MULTILINE
)
DECORATION = re.compile(r"[\s.!$*]*(?:(?:\\\]|\\\))[\s.!$*]*)?")


def _unescaped(text, index):
    preceding = text[:index]
    return (len(preceding) - len(preceding.rstrip("\\"))) % 2 == 0


def _box_answer(text, start):
    opening = re.match(r"\s*\{", text[start:])
    if not opening:
        return None, start
    start += opening.end()
    depth = 1
    for index in range(start, len(text)):
        char = text[index]
        if char in "{}" and _unescaped(text, index):
            depth += 1 if char == "{" else -1
            if depth == 0:
                return text[start:index].strip() or None, index + 1
    return None, len(text)


def _clean(text):
    text = text.strip().rstrip(".*!").strip()
    for left, right in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if text.startswith(left) and text.endswith(right) and len(text) > len(left) + len(right):
            return text[len(left):-len(right)].strip()
    return text


EXPRESSION = re.compile(r"(?:[0-9+\-.(\[{\\]|[A-Za-z]\s*[=<>]|[A-Za-z]$)")


def extract_final(text):
    """Collect declared finals plus a contiguous final run of decorated boxes."""
    cues = list(CUE.finditer(text))
    boxes = []
    for match in BOX.finditer(text):
        if _unescaped(text, match.start()):
            answer, end = _box_answer(text, match.end())
            boxes.append((match.start(), end, answer))
    candidates = []
    for cue in cues:
        start, end = cue.span("answer")
        boxed = [answer for pos, _, answer in boxes if start <= pos < end]
        if not boxed and not cue["answer"].strip():
            following = re.match(r"\r?\n[ \t]*(?:\$\$?|\\\[|\\\()?[ \t]*", text[end:])
            if following:
                boxed = [answer for pos, _, answer in boxes if pos == end + following.end()]
        if boxed:
            candidates.extend(boxed)
        else:
            candidate = _clean(cue["answer"])
            # The explicit answer can be a short expression or delimited math.
            # Reject trailing prose so the benchmark parser cannot salvage numbers from it.
            if (not EXPRESSION.match(candidate)
                    or re.search(r"[A-Za-z]{2,}(?![A-Za-z])", re.sub(r"\\[A-Za-z]+", "", candidate))
                    or re.search(r"\d\s+[A-Za-z]", candidate)):
                candidate = None
            candidates.append(candidate)
    boundary = len(text)
    for start, end, answer in reversed(boxes):
        if end <= boundary and DECORATION.fullmatch(text[end:boundary]):
            candidates.insert(0, answer)
            boundary = start
        else:
            break
    return list(dict.fromkeys(candidates))


def _compare(dataset, supplied, expected, timeout):
    return verify_answer(dataset, r"\boxed{" + supplied + "}", expected, timeout=timeout)


def verify_candidate(dataset, assistant_full_text, truth, *, timeout=5):
    candidates = extract_final(assistant_full_text)
    if not candidates:
        return Verdict(None, "answer_missing", False)
    if None in candidates:
        return Verdict(None, "answer_unparseable", False)
    for first, second in combinations(candidates, 2):
        forward = _compare(dataset, first, second, timeout)
        reverse = _compare(dataset, second, first, timeout)
        if forward.verification_status == reverse.verification_status == "incorrect":
            return Verdict(None, "conflicting_final_answers", False)
        if not (forward.correct and reverse.correct):
            return Verdict(None, "final_equivalence_unresolved", False)
    return _compare(dataset, candidates[-1], truth, timeout)
