"""Build the capped PRE01 profile from the unchanged reviewed E001 baseline."""

from copy import deepcopy
from pathlib import Path

from vpr.io import read_config


ROOT = Path(__file__).resolve().parents[2]
E001 = ROOT / "experiments/E001/config.yaml"
PRE01 = ROOT / "experiments/PRE01/config.yaml"


def load_profile(path=PRE01):
    profile = read_config(path)
    expected = {
        "experiment_id": "VPR-PRE01", "research_question": "VPR-RQ01", "profile": "engineering_smoke",
        "base_seed": 2026120701, "questions_per_dataset": 3, "planned_prefixes": 18,
        "rollouts_per_batch": 8, "max_rollouts": 288, "max_new_tokens": 512, "max_rollout_tokens": 147456,
        "reference_count": 4, "reference_max_new_tokens": 65, "cut_tokens": 64, "max_prefix_tokens": 1560,
        "max_planned_generated_tokens": 149016, "minimal_check_max_new_tokens": 32, "automatic_retries": 0,
        "primary_kl_nats": .1, "conditional_kl_nats": [.01, .05, .1, .2],
    }
    if profile != expected:
        raise ValueError("PRE01 accepts only the reviewed capped engineering profile.")
    baseline = read_config(E001)
    if baseline["experiment_id"] != "VPR-E001" or baseline["protocol_status"] != "draft":
        raise ValueError("PRE01 requires the reviewed E001 draft as a read-only reference.")
    generation = baseline["generation"]
    if baseline["model"]["revision"] != "989aa7980e4cf806f80c7fef2b1adb7bc71aa306" or (
        generation != {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "do_sample": True,
                       "max_new_tokens": 512, "rollouts_per_batch": 32}
    ):
        raise ValueError("The reviewed reference model or decoding differs.")
    config = deepcopy(baseline)
    config.update(experiment_id=profile["experiment_id"], base_seed=profile["base_seed"])
    config["generation"]["rollouts_per_batch"] = profile["rollouts_per_batch"]
    for item in config["datasets"].values():
        item["count"] = profile["questions_per_dataset"]
    config["analysis"].update(
        conditional_kl_nats=profile["conditional_kl_nats"], primary_kl_nats=profile["primary_kl_nats"],
    )
    # REV01's count/ESS/KL filters remain available as E001 diagnostics only.
    return profile, config, baseline
