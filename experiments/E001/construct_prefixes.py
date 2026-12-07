"""Create prespecified comparable nonterminal prefixes without correctness filtering."""

from vpr.io import seed_for
from vpr.verification import BOX


def construct(config, questions, reference):
    prefix_config = config["prefixes"]
    cut = prefix_config["cut_tokens"]
    decoding = config["generation"] | {"max_new_tokens": prefix_config["reference_max_new_tokens"]}
    for question in questions:
        prompt = prefix_config["prompt"].format(question=question["question"])
        root = list(reference.prompt_ids(prompt))
        yield question | {"prefix_id": "P0", "prefix_token_ids": root, "reference_seed": None}
        distinct = {}
        for candidate in range(prefix_config["reference_count"]):
            seed = seed_for(config["base_seed"], "reference", question["question_id"], candidate)
            result = reference(root, seed, decoding)
            continuation = result["generated_token_ids"]
            leading = tuple(continuation[:cut])
            valid = len(continuation) > cut and not BOX.search(reference.render(leading))
            yield {
                "kind": "prefix_reference",
                "question_id": question["question_id"],
                "seed": seed,
                "token_count": len(continuation),
                "prefill_tokens": len(root),
                "finish_reason": result["finish_reason"],
                "elapsed_seconds": result["elapsed_seconds"],
                "prefix_eligible": bool(valid),
            }
            if valid:
                distinct.setdefault(leading, seed)
        matched = list(distinct.items())
        for index in (1, 2):
            leading, seed = matched[index - 1] if index <= len(matched) else (None, None)
            yield question | {
                "prefix_id": f"P{index}",
                "prefix_token_ids": root + list(leading) if leading is not None else None,
                "reference_seed": seed,
            }
