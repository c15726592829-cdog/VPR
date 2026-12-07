"""Freeze historical reuse and construct deterministic token sections."""

from pathlib import Path

from experiments.CAL01.provenance import read_json
from experiments.E001.verify_dual import verify_with_context
from experiments.LEN01.prepare import PAIR_FIELDS, ROOT, planned_pairs
from experiments.LEN01.run import check_pair
from vpr.io import seed_for, sha256


CONFIG = ROOT / "experiments/LEN01_R1/config.yaml"
HISTORY = ROOT / "validation/RQ01_LEN01/raw_data_index.json"
TASK = "VPR-RQ01-LEN01-R1"
CAPS = (512, 1024)


def decoding_config(baseline, cap):
    model = baseline["model"]
    return {k: v for k, v in baseline["generation"].items() if k != "rollouts_per_batch"} | {
        "max_new_tokens": cap, "repetition_penalty": 1., "eos_token_ids": model["eos_token_ids"],
        "pad_token_id": model["pad_token_id"],
    }


def native_end(ids, eos_ids, cap):
    if not 0 < len(ids) <= cap or any(token in eos_ids for token in ids[:-1]):
        raise ValueError("A trajectory contains invalid length or tokens after native EOS.")
    if ids[-1] in eos_ids:
        return "eos"
    if len(ids) != cap:
        raise ValueError("An open trajectory ended before its cap.")
    return "length"


def verify_history(directory, archive, prefixes, plan, baseline, assets, dataset_revisions):
    """Accept all audited T1024 candidates as a group using only lineage and tokens."""
    if directory is None:
        raise ValueError("The authorized historical path was not supplied.")
    if directory.name != archive["run_id"]:
        raise ValueError("The historical run ID does not match the audited archive.")
    expected = archive["files"]
    for name, signature in expected.items():
        file = directory / name
        if (not file.is_file() or file.stat().st_size != signature["bytes"]
                or sha256(file) != signature["sha256"]):
            raise ValueError(f"Historical checksum mismatch for {name}.")
    previous = read_json(directory / "run_manifest.json")
    if (previous["commit"] != archive["actual_run_commit"] or previous["config_sha256"] != archive["config_sha256"]
            or previous["readiness"]["model"] != assets
            or previous["readiness"]["PRE01"]["dataset_revisions"] != dataset_revisions):
        raise ValueError("Historical model, data, or run identity differs.")
    if read_json(directory / "plan.json") != {"pairs": plan, "caps": list(CAPS)}:
        raise ValueError("Historical plan does not match the fixed LEN01 seeds.")
    lengths = decoding_config(baseline, CAPS[1])
    prefix_index = {tuple(p[k] for k in PAIR_FIELDS): p for p in prefixes}
    expected_pairs = plan[:3]
    expected_paths = {f"pairs/{p['pair_id']}.json" for p in expected_pairs}
    if {name for name in expected if name.startswith("pairs/")} != expected_paths:
        raise ValueError("The audited T1024 inventory must have exactly the three predetermined paths.")
    reused = {}
    for pair in expected_pairs:
        path = f"pairs/{pair['pair_id']}.json"
        materialized = read_json(directory / path)
        prefix = prefix_index[tuple(pair[k] for k in PAIR_FIELDS)]
        [long] = [r for r in materialized["rollouts"] if r["cap"] == CAPS[1]]
        if (materialized["pair"] != pair or any(long[k] != value for k, value in pair.items())
                or long["prefix_token_ids"] != prefix["prefix_token_ids"]
                or long["dataset_revision"] != prefix["dataset_revision"]
                or long["model_revision"] != baseline["model"]["revision"] or long["decoding_config"] != lengths
                or long["run_id"] != archive["run_id"] or long["experiment_id"] != "VPR-LEN01"):
            raise ValueError("A historical T1024 path does not match the approved design.")
        stem = f"request_ledger/{CAPS[1]}/{pair['pair_seed']}"
        request = read_json(directory / (stem + ".request.json"))
        result = read_json(directory / (stem + ".result.json"))
        if (request["identity"] != {"phase": "rollout", "seed": pair["pair_seed"],
                                    "prefix": prefix["prefix_token_ids"], "decoding": lengths}
                or result["prefill"] != len(prefix["prefix_token_ids"])
                or any(long[k] != value for k, value in result["result"].items())
                or native_end(long["generated_token_ids"], lengths["eos_token_ids"], CAPS[1]) != long["finish_reason"]):
            raise ValueError("Historical request or completion records differ.")
        reused[pair["pair_id"]] = (result["result"], path)
    return reused


def select_parents(config, source_config, prefixes, old_plan, check_history, forbidden=()):
    try:
        reused = check_history()
        expected_ids = {p["pair_id"] for p in old_plan[:config["historical_candidates"]]}
        if set(reused) != expected_ids:
            raise ValueError("Historical reuse must be all or none.")
        plan, reason = old_plan, None
    except (OSError, KeyError, TypeError, ValueError) as error:
        reused = {}
        reason = f"{type(error).__name__}: {error}"
        # Hide any account or credential-bearing path in filesystem errors.
        if isinstance(error, OSError):
            reason = f"{type(error).__name__}: historical file unavailable"
        base = seed_for(source_config["pair_base_seed"], config["fallback_seed_namespace"])
        plan = planned_pairs(source_config | {"pair_base_seed": base}, prefixes,
                             {*forbidden, *(p["pair_seed"] for p in old_plan)})
    if len(plan) != config["paths"]:
        raise ValueError("The parent plan does not match the fixed path inventory.")
    parents = [pair | {"parent_id": f"r1-{pair['pair_seed']:016x}",
                       "parent_source": "historical_T1024" if pair["pair_id"] in reused else "new_T1024"}
               for pair in plan]
    return parents, reused, {"reused": len(reused), "fallback_reason": reason,
                             "max_new_requests_this_plan": len(parents) - len(reused),
                             "max_new_tokens_this_plan": (len(parents) - len(reused)) * config["generation_cap"]}


def sections(parent, prefix, baseline, response, render, run_id):
    long_ids = response["generated_token_ids"]
    eos_ids = baseline["model"]["eos_token_ids"]
    if native_end(long_ids, eos_ids, CAPS[1]) != response["finish_reason"]:
        raise ValueError("A T1024 trajectory termination disagrees with native EOS and its budget.")
    if render(long_ids) != response["response_text"]:
        raise ValueError("T1024 text differs from decoding the stored generated token IDs.")
    for cap in CAPS:
        ids = long_ids[:cap]
        finish = native_end(ids, eos_ids, cap)
        yield parent | {
            "run_id": run_id, "experiment_id": "VPR-LEN01-R1", "cap": cap,
            "prefix_token_ids": prefix["prefix_token_ids"], "dataset_revision": prefix["dataset_revision"],
            "ground_truth": prefix["ground_truth"], "model_revision": baseline["model"]["revision"],
            "decoding_config": decoding_config(baseline, CAPS[1]), "generated_token_ids": ids,
            "response_text": render(ids), "finish_reason": finish, "generated_tokens": len(ids),
            "prefix_tokens": len(prefix["prefix_token_ids"]),
            "elapsed_seconds": response["elapsed_seconds"] if cap == CAPS[1] else None,
        }


def build_parent(parent, prefix, baseline, get_parent, reference, prefixes, run_id, validate):
    response = get_parent()
    evaluated = list(verify_with_context(sections(parent, prefix, baseline, response, reference.render, run_id),
                                         prefixes, reference.tokenizer))
    for section in evaluated:
        validate(section)
    pairing = check_pair(*evaluated)
    if not pairing["coupled"]:
        raise ValueError("Constructed sections do not share the declared parent token sequence.")
    return {"pair": parent, "pairing": pairing, "rollouts": evaluated}
