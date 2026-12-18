"""One restricted, no-retry CUDA worker. Generate only the assigned replica."""
import os
import sys
import time

from common import CFG, GIB, PRIVATE, PUBLIC, check, file_sha, now, obj, plan_batches, save, seed


def decode(model, inputs, temp, rng_seed, torch, device):
    size = len(inputs)
    width = max(map(len, inputs))
    pad = CFG["pad"]
    eos_a, eos_b = CFG["eos"]
    lengths = torch.tensor(list(map(len, inputs)), device=device)
    ids = torch.tensor([[pad] * (width - len(x)) + x for x in inputs], device=device)
    mask = (torch.arange(width, device=device)[None, :] >= (width - lengths[:, None])).long()
    pos = (mask.cumsum(1) - 1).clamp_min(0)
    stream = torch.Generator(device=device).manual_seed(rng_seed)
    done = torch.zeros(size, device=device, dtype=torch.bool)
    draws = []
    cache = None
    for k in range(CFG["max_new_tokens"]):
        result = model(input_ids=ids, position_ids=pos, attention_mask=mask,
                       past_key_values=cache, use_cache=True, logits_to_keep=1, return_dict=True)
        cache = result.past_key_values
        logits = result.logits[:, -1, :].float()
        probs = torch.softmax(logits / temp, dim=-1)
        # multinomial fails on NaN, negative or infinite probabilities. No fallback.
        token = torch.multinomial(probs, 1, generator=stream).flatten()
        token = torch.where(done, pad, token)
        draws.append(token)
        done |= (token == eos_a) | (token == eos_b)
        if done.all().item():
            break
        ids = token[:, None]
        pos = (lengths + k)[:, None]
        mask = torch.cat([mask, (~done).long()[:, None]], dim=1)
    seq = torch.stack(draws, dim=1).cpu().tolist()
    paths = []
    for tokens in seq:
        end = next((i + 1 for i, t in enumerate(tokens) if t in CFG["eos"]), len(tokens))
        paths.append(tokens[:end])
    return paths, len(draws), width


def run(model_dir, split, replica):
    start = time.monotonic()
    import torch
    from transformers import AutoModelForCausalLM
    identity = obj(PUBLIC / f"{split}_devices.json")["chosen"][replica]
    check(os.environ["CUDA_VISIBLE_DEVICES"] == str(identity["index"]), "device binding")
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    check("H20" in props.name and torch.cuda.device_count() == 1, "expected one H20")
    torch.cuda.set_per_process_memory_fraction(CFG["allocator_gib"] * GIB / props.total_memory, dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(dev).eval()
    model.requires_grad_(False)
    check(model.config._attn_implementation == "sdpa" and model.dtype == torch.bfloat16, "backend")
    check(model.generation_config.eos_token_id == CFG["eos"] and
          model.generation_config.pad_token_id == CFG["pad"], "stop ids")
    roster = obj(PRIVATE / "questions.json")
    with torch.inference_mode():
        for key, group, a, template, temp in plan_batches(roster, split, replica):
            path = PRIVATE / (key + ".json")
            check(not path.exists(), "refuse duplicate")
            rng_seed = seed("batch", key)
            inputs = [item["inputs"][template] for item in group]
            torch.cuda.synchronize()
            t = time.monotonic()
            outputs, steps, width = decode(model, inputs, temp, rng_seed, torch, dev)
            sec = time.monotonic() - t
            rows = [dict(key=key, id=item["id"], a=a, rep=replica, tokens=y)
                    for item, y in zip(group, outputs, strict=True)]
            save(path, rows)
            meta = dict(key=key, sha256=file_sha(path), bytes=path.stat().st_size, rep=replica,
                        batch_seed=rng_seed, a=a, steps=steps, padded_input_width=width,
                        n=len(outputs), out=sum(map(len, outputs)), total_input=sum(map(len, inputs)),
                        seconds=sec, utc=now(), allocated=torch.cuda.max_memory_allocated(),
                        reserved=torch.cuda.max_memory_reserved())
            save(PUBLIC / (key + ".json"), meta)
            print(key, meta["n"], meta["out"], round(sec, 2), now(), flush=True)
    save(PUBLIC / f"{split}_worker{replica}.json", dict(
        gpu=identity["fingerprint"], cuda=torch.version.cuda, software=torch.__version__,
        wall_worker_s=time.monotonic() - start, allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(), utc=now(), backend=model.config._attn_implementation,
        dtype=str(model.dtype), tf32=torch.backends.cuda.matmul.allow_tf32))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
