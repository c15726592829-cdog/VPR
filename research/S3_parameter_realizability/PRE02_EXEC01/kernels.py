"""Canonical FP32 causal replay and registered shape interventions."""
from collections import defaultdict
import time

import numpy as np
import torch
from transformers import DynamicCache

from .inputs import check, sha_bytes


MODES = ("uncached_prefix", "kv", "teacher_forced")


def coordinates(source):
    pos = torch.arange(source.shape[1], device=source.device)
    return {"attention_mask": torch.ones_like(source), "position_ids": pos[None],
            "cache_position": pos}


def prefix_logits(model, source):
    return model(source, **coordinates(source), logits_to_keep=1, use_cache=False).logits[0, -1]


def logprobs(values):
    data = values.double()
    return data - torch.logsumexp(data, dim=-1, keepdim=True)


def cpu_logits(value):
    check(value.dtype == torch.float32, "Observed logits are not FP32")
    return value.detach().to("cpu").contiguous().numpy().astype("<f4", copy=False)


def tsync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def offsets(length):
    return 0, (length - 1) // 2, length - 1


def target_step(raw, target):
    return float(logprobs(raw)[target])


def weight_fp32_reduction(values, device):
    return float(torch.as_tensor(values, dtype=torch.float32, device=device).sum(dtype=torch.float32))


def replay_path(model, record, device, budget, emit):
    prompt, suffix = record["prompt"], record["suffix"]
    P, T = len(prompt), len(suffix)
    seq = torch.tensor([prompt + suffix], device=device, dtype=torch.long)
    raw_probes, rows = {}, {}
    by_mode = defaultdict(list)
    case_time = {}
    for mode in MODES:
        budget()
        started = tsync(device)
        values, digests = [], []
        if mode == "teacher_forced":
            full = seq[:, :-1]
            logits = model(full, **coordinates(full), logits_to_keep=T, use_cache=False).logits[0]
            check(logits.shape[0] == T and logits.dtype == torch.float32, "Invalid TF output")
            # Each row has a separate full-vocabulary normalizer; blocks limit memory.
            for i in range(0, T, 32):
                block = logits[i:i + 32]
                lab = seq[0, P+i:P+i+block.shape[0]]
                values.extend(logprobs(block).gather(-1, lab[:, None]).squeeze(-1).tolist())
            by_mode[mode].append([P + T - 1, tsync(device) - started])
            del logits
        else:
            cache = DynamicCache(config=model.config) if mode == "kv" else None
            for i, label in enumerate(suffix):
                if i % 16 == 0:
                    budget()
                n = P + i
                qtime = time.perf_counter()
                if mode == "uncached_prefix":
                    raw = prefix_logits(model, seq[:, :n])
                else:
                    actual = seq[:, :P] if i == 0 else seq[:, n-1:n]
                    pos = torch.arange(P, device=device) if i == 0 else torch.tensor([n-1], device=device)
                    answer = model(actual, attention_mask=torch.ones_like(seq[:, :n]),
                                   position_ids=pos[None], cache_position=pos, past_key_values=cache,
                                   use_cache=True, logits_to_keep=1)
                    raw = answer.logits[0, -1]
                    cache = answer.past_key_values
                    check(cache.get_seq_length() == n, "KV cache length mismatch")
                values.append(target_step(raw, label))
                if mode == "uncached_prefix":
                    observed = cpu_logits(raw)
                    digests.append(sha_bytes(observed.tobytes()))
                    if i in offsets(T):
                        raw_probes[i] = observed.copy()
                by_mode[mode].append([n if mode == "uncached_prefix" else (P if i == 0 else 1),
                                      time.perf_counter() - qtime])
                if (i + 1) % 64 == 0 or i + 1 == T:
                    emit(mode, i+1, T)
        check(len(values) == T and np.isfinite(values).all(), "Replay evidence incomplete")
        rows[mode] = {"token_logp": values, "fp64_path_sum": float(np.sum(values, dtype=np.float64)),
                      "fp32_path_sum": weight_fp32_reduction(values, device)}
        if digests:
            rows[mode]["logit_row_sha256"] = digests
        case_time[mode] = tsync(device) - started
        emit(mode, T, T)
    return {"route": record["path_id"], "prefix_tokens": P, "generated_tokens": T,
            "finish_reason": record["finish_reason"], "modes": rows, "mode_seconds": case_time,
            "timings": by_mode}, raw_probes


def shape_inputs(history, pad, design):
    """Yield fixed token shape interventions, with the unchanged history in row zero."""
    length = len(history)
    first, second = design["future_token_ids"]
    for label in (first, second):
        yield f"future_content_{label}", [history + [label]], [[1] * (length + 1)], length - 1
    for extra in design["future_alternating_lengths"]:
        tail = [first if j % 2 == 0 else second for j in range(extra)]
        yield f"future_length_{extra}", [history + tail], [[1] * (length + extra)], length - 1
    for size in design["batch_sizes"]:
        yield f"batch_{size}_equal", [history] * size, [[1]*length]*size, length - 1
        histories = [history[:max(1, length - j*max(1, length//size))] for j in range(size)]
        padded = [tokens + [pad]*(length-len(tokens)) for tokens in histories]
        masks = [[1]*len(tokens) + [0]*(length-len(tokens)) for tokens in histories]
        yield f"batch_{size}_different", padded, masks, length - 1
    multiple = design["padding_multiples_base"]
    aligned = ((length + multiple - 1) // multiple) * multiple
    for extra in design["padding_extra"]:
        padding = aligned + extra - length
        yield f"left_pad_{extra}", [[pad]*padding+history], [[0]*padding+[1]*length], aligned+extra-1
        yield f"right_pad_{extra}", [history+[pad]*padding], [[1]*length+[0]*padding], length - 1


def probe_metrics(base, other, target):
    a, b = logprobs(base), logprobs(other)
    delta = a - b
    p, q = a.exp(), b.exp()
    summary = torch.stack((delta.abs().max(), delta[target], .5 * (p-q).abs().sum(),
                           (p*delta).sum(), (q*(-delta)).sum())).tolist()
    return dict(zip(("max_abs_logp", "target_signed_logp", "total_variation",
                     "kl_canonical_variant", "kl_variant_canonical"), summary))


def shape_path(model, record, device, probed, ref, condition, budget, save_raw):
    P, T = len(record["prompt"]), len(record["suffix"])
    seq = record["prompt"] + record["suffix"]
    rows = []
    for i in offsets(T):
        base = torch.from_numpy(probed[i]).to(device)
        label = seq[P+i]
        history = seq[:P+i]
        save_raw(f"{i}_base", probed[i])
        for variant, matrix, masks, stop in shape_inputs(history, ref["pad_id"], condition):
            budget()
            position = np.maximum(0, np.cumsum(masks, axis=1) - 1)
            original = [tok for tok, mask in zip(matrix[0][:stop+1], masks[0][:stop+1]) if mask]
            effective = [p for p, mask in zip(position[0][:stop+1], masks[0][:stop+1]) if mask]
            exact_prefix = original == history
            exact_positions = effective == list(range(len(history)))
            mask_ok = masks[0][stop] == 1 and all(
                token == ref["pad_id"] for row, flags in zip(matrix, masks)
                for token, valid in zip(row, flags) if not valid
            )
            eos = set(ref["eos_ids"])
            stop_ok = label == seq[P+i] and (
                (seq[-1] in eos and record["finish_reason"] == "eos") or
                (seq[-1] not in eos and record["finish_reason"] == "length" and T == ref["max_new_tokens"])
            )
            check(len(matrix[0]) <= model.config.max_position_embeddings, "Shape exceeds model context")
            inputs = torch.tensor(matrix, device=device)
            out = model(inputs, attention_mask=torch.tensor(masks, device=device),
                        position_ids=torch.as_tensor(position, device=device),
                        cache_position=torch.arange(inputs.shape[1], device=device),
                        use_cache=False, logits_to_keep=0).logits
            other = out[0, stop].clone()
            del out
            digest = cpu_logits(other)
            save_raw(f"{i}_{variant}", digest)
            metrics = probe_metrics(base, other, label)
            passed = (exact_prefix and exact_positions and mask_ok and stop_ok and
                      metrics["max_abs_logp"] <= condition["max_logp_abs_nat"] and
                      metrics["total_variation"] <= condition["max_total_variation"])
            rows.append({"route": record["path_id"], "offset": i, "variant": variant,
                         "shape": list(inputs.shape), "last_valid_history_slot": stop,
                         "effective_tokens": P + i, "prefix_ok": exact_prefix,
                         "position_ok": exact_positions, "mask_ok": mask_ok, "eos_rule_ok": stop_ok,
                         "passed": passed, **metrics})
    return rows
