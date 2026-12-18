"""Read-only restricted cross-check. Do not publish predictions, prompts, ids or private paths."""
import hashlib
import json
from pathlib import Path
import sys

from experiments.CAL01.verifier import verify_candidate
from vpr.verification import verify_answer


def require(condition):
    if not condition:
        raise ValueError("restricted audit mismatch")


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(model):
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(model, local_files_only=True)
    root, out = Path("restricted"), Path("export")
    keys = {q["id"]: q for q in load(root / "questions.json")}
    require(sha(root / "questions.json") == load(out / "preflight.json")["private_sha256"])
    examined = checked = 0
    seen = set()
    for phase in ("fit", "test"):
        raw = {}
        for f in sorted(root.glob(phase + "-*.json")):
            require(sha(f) == load(out / f.name)["sha256"])
            raw[f.stem] = load(f)
        generated = load(root / ("decoded_" + phase + ".json"))
        for textrow, row in zip(generated, load(out / (phase + ".json")), strict=True):
            coord = (row["key"], row["pos"])
            require(coord not in seen and coord == (textrow["key"], textrow["pos"]))
            seen.add(coord)
            x = raw[coord[0]][coord[1]]
            require(all(x[k] == row[k] for k in ("key", "rep", "id", "a")))
            q = keys[x["id"]]
            require(q["split"] == phase and q["ds"] == row["ds"])
            require(len(q["inputs"][int(x["a"] >= 2)]) == row["input"])
            y = x["tokens"]
            require(len(y) == row["out"] and len(y) <= 1024 and
                    hashlib.sha256(json.dumps(y, separators=(",", ":")).encode()).hexdigest() == row["token_sha256"])
            eos = [j for j, token in enumerate(y) if token in {151643, 151645}]
            require(eos == ([len(y)-1] if row["stop"] == "eos" else []))
            require(eos or len(y) == 1024)
            s = tk.decode(y[:-1] if eos else y, clean_up_tokenization_spaces=False)
            require(s == textrow["text"])
            examined += 1
            # Deterministic eight-row sample per batch. Recheck label transcription only.
            if row["pos"] % 8 == 0:
                for v, verify in enumerate((verify_answer, verify_candidate)):
                    result = verify(row["ds"], s, q["truth"])
                    require(int(result.correct) == row[f"v{v}"])
                    require(result.verification_status == row[f"v{v}_status"])
                checked += 1
    require(examined == 4096 and checked == 512)
    index = [{"logical_id": f.stem, "bytes": f.stat().st_size, "sha256": sha(f)}
             for f in sorted(root.glob("*.json"))]
    with (out / "restricted_audit.json").open("x") as f:
        json.dump(dict(paths=examined, dual_label_rechecks=checked, private_index=index),
                  f, sort_keys=True, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    audit(sys.argv[1])
