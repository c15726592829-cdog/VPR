"""Verify saved reference rollouts, preserving parsing failures as outcomes."""

from dataclasses import asdict

from vpr.verification import verify_answer


def verify_rollouts(records, *, timeout=5):
    for row in records:
        if not row["ground_truth"]:
            yield row | {"extracted_answer": None, "verification_status": "gold_unparseable", "correct": False}
            continue
        verdict = verify_answer(row["dataset"], row["response_text"], row["ground_truth"], timeout=timeout)
        yield row | asdict(verdict)
