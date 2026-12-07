"""Attach versioned judgments while leaving the primary V0 fields stable."""

from dataclasses import asdict

from experiments.CAL01.verifier import VERSION, verify_candidate
from experiments.E001.verify_answers import verify_rollouts
from vpr.assistant_context import context_index, restore_assistant_context
from vpr.verification import Verdict


def verify_with_context(records, prefixes, tokenizer, *, timeout=5):
    index = context_index(prefixes)
    for primary in verify_rollouts(records, timeout=timeout):
        context = restore_assistant_context(primary, index, tokenizer)
        gold = primary["ground_truth"]
        candidate = (verify_candidate(primary["dataset"], context["assistant_full_text"], gold, timeout=timeout)
                     if gold else Verdict(None, "gold_unparseable", False))
        v0 = {field: primary[field] for field in ("extracted_answer", "verification_status", "correct")}
        yield primary | {
            "assistant_context": context,
            "verifiers": {"V0": {"version": "V0", **v0},
                          "V1": {"version": VERSION, **asdict(candidate)}},
        }


def verifier_view(records, label):
    if label not in {"V0", "V1"}:
        raise ValueError("Select a versioned judgment for analysis.")
    for record in records:
        verdict = record["verifiers"][label]
        if label == "V0" and any(record[field] != verdict[field]
                                 for field in ("extracted_answer", "verification_status", "correct")):
            raise ValueError("Top-level primary judgment differs from V0.")
        yield record | {field: verdict[field] for field in ("extracted_answer", "verification_status", "correct")}
