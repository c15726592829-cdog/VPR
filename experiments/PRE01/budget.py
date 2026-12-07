"""Persist request reservations and do not repeat any request with unknown consumption."""

from collections import Counter
import json
from pathlib import Path
from time import time

import numpy as np

from vpr.io import write_json


class RequestLedger:
    def __init__(self, directory, profile, before_request=lambda: None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.before_request = before_request
        self.limits = {
            "minimal": (1, profile["minimal_check_max_new_tokens"]),
            "reference": (profile["max_prefix_tokens"] // profile["reference_max_new_tokens"],
                          profile["reference_max_new_tokens"]),
            "rollout": (profile["max_rollouts"], profile["max_new_tokens"]),
        }
        self.counts = Counter()
        for path in self.directory.glob("*.request.json"):
            request = self._read(path)
            completed = path.with_name(path.name.replace(".request.json", ".result.json"))
            if not completed.exists():
                raise RuntimeError("An interrupted request has unknown consumption. Preserve the run for review.")
            self.counts[request["phase"]] += 1
        if any(phase not in self.limits or count > self.limits[phase][0] for phase, count in self.counts.items()):
            raise RuntimeError("Stored requests exceed the approved PRE01 stage budgets.")

    @staticmethod
    def _read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def wrap(self, phase, reference):
        def request(prefix, seed, decoding):
            count, cap = self.limits[phase]
            if decoding["max_new_tokens"] != cap:
                raise ValueError(f"Unapproved token limit for {phase}.")
            stem = self.directory / f"{seed}.request.json"
            done = self.directory / f"{seed}.result.json"
            identity = {"phase": phase, "seed": seed, "prefix": list(prefix), "decoding": decoding}
            if stem.exists():
                if self._read(stem)["identity"] != identity:
                    raise ValueError("Duplicate seed with different phase, inputs or decoding.")
                if not done.exists():
                    raise RuntimeError("The request outcome is unknown. Repetitions require a budget review.")
                return self._read(done)["result"]
            if self.counts[phase] >= count:
                raise RuntimeError(f"Exceeded PRE01 {phase} request budget.")
            self.before_request()
            write_json(stem, {"identity": identity, "phase": phase, "started_unix": time()})
            self.counts[phase] += 1
            result = reference(prefix, seed, decoding)
            generated = result["generated_token_ids"]
            if len(generated) > cap or not generated:
                raise RuntimeError("Backend exceeded its token reservation or returned no tokens.")
            write_json(done, {"phase": phase, "prefill": len(prefix), "result": result})
            return result

        # Shared prefix construction uses these tokenizer methods.
        if hasattr(reference, "prompt_ids"):
            request.prompt_ids = reference.prompt_ids
            request.render = reference.render
        return request

    def performance(self):
        phases = {}
        for phase in self.limits:
            complete = [value for path in self.directory.glob("*.result.json")
                        if (value := self._read(path))["phase"] == phase]
            latencies = [row["result"]["elapsed_seconds"] for row in complete]
            tokens = sum(len(row["result"]["generated_token_ids"]) for row in complete)
            seconds = sum(latencies)
            phases[phase] = {
                "requests": self.counts[phase], "completed": len(complete),
                "reserved_new_tokens": self.counts[phase] * self.limits[phase][1],
                "prefill_tokens": sum(row["prefill"] for row in complete), "generated_tokens": tokens,
                "seconds": seconds, "tokens_per_second": tokens / seconds if seconds else None,
                "latency_seconds_p50_p95": np.quantile(latencies, [.5, .95]).tolist() if latencies else None,
            }
        return {"stages": phases, "automatic_retries": 0}
