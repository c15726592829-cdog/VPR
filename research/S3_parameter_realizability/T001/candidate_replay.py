"""Plan a score-only replay and calculate its token inventory from frozen text-free evidence."""

import hashlib
import json
from pathlib import Path

from research.S2_finite_sampling.e001 import frozen_inputs


ROOT = Path(__file__).resolve().parents[3]


def plan_replay(config):
    spec = config["candidate_replay"]
    e001 = json.loads((ROOT / "research/S2_finite_sampling/design.json").read_text(encoding="utf-8"))
    plan, groups, _, frozen = frozen_inputs(e001)
    selected = []
    for dataset in spec["datasets"]:
        qids = {k[1] for k, v in plan.items() if k[0] == dataset and v["constructed"]}
        scored = sorted(qids, key=lambda q: hashlib.sha256(f"{spec['seed']}:{dataset}:{q}".encode()).digest())
        if len(scored) < spec["prefixes_per_dataset"]:
            raise ValueError("Insufficient fixed candidate prefix coverage.")
        for i, q in enumerate(scored[:spec["prefixes_per_dataset"]]):
            prefix_type = spec["prefix_type_cycle"][i % len(spec["prefix_type_cycle"])]
            selected.append((dataset, q, prefix_type))
    rows = [row for k in selected for batch in ("A", "B")
            for row in groups[(*k, batch)][:spec["rollout_ids_per_batch"]]]
    if len(rows) != 2 * len(selected) * spec["rollout_ids_per_batch"]:
        raise ValueError("Unexpected planned continuation coverage.")
    loaded_tokens = sum(int(row["prefix_tokens"]) + row["generated_tokens"] for row in rows)
    model_parameters = 1.54e9  # nominal model-card size, separate from measured resource use
    matrix_term = {
        "teacher_forced_forward_2P_times_tokens": 2 * model_parameters * loaded_tokens,
        "conservative_full_forward_and_backward_6P_times_tokens": 6 * model_parameters * loaded_tokens,
    }
    return {
        "status": "PRE01_PROPOSAL_ONLY", "existing_run_id": "e001-g128-001", "selected_prefixes": len(selected),
        "selection": [{"dataset": k[0], "question_id_sha256": hashlib.sha256(k[1].encode()).hexdigest(), "prefix": k[2]}
                      for k in selected],
        "A": sum(row["batch_id"] == "A" for row in rows), "B": sum(row["batch_id"] == "B" for row in rows),
        "teacher_forced_tokens_including_repeat_prefill": loaded_tokens,
        "continuation_tokens": sum(row["generated_tokens"] for row in rows),
        "maximum_total_sequence_tokens": max(int(row["prefix_tokens"]) + row["generated_tokens"] for row in rows),
        "frozen_model_revision": frozen["model"]["revision"], "direction_dimensions": spec["tangent_dimensions"],
        "frozen_max_new_tokens": frozen["generation"]["max_new_tokens"], "executed_models": 0,
        "candidate_nominal_parameters": int(model_parameters),
        "candidate_dense_FLOP_terms_without_attention_or_launches": matrix_term,
        "candidate_direction_values_fp64_bytes": len(rows) * max(spec["tangent_dimensions"]) * 8,
        "new_generation_required_for_fixed_path_score": 0,
    }
