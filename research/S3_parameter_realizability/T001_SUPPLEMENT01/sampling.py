"""Frozen experiment inputs and deterministic paired simulation streams."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from research.S3_parameter_realizability.T001.models import Model, make_nested

ROOT = Path(__file__).resolve().parents[3]
DESIGN_PATH = Path(__file__).with_name("design.json")
FREEZE = "c00ca0c669ca0f9a7db6d960c11e8258327d2d6d"
ORIGINAL = "research/S3_parameter_realizability/T001/design.json"
OLD_ROWS = "validation/RQ03_T001/projection_summary.json"


@dataclass(frozen=True)
class Pair:
    G: int
    index: int
    A: tuple
    B: tuple
    spawn_A: tuple
    spawn_B: tuple

    def entry(self):
        return {"G": self.G, "pair": self.index,
                "A": [x.tolist() for x in self.A], "B": [x.tolist() for x in self.B],
                "spawn_key_A": self.spawn_A, "spawn_key_B": self.spawn_B}


def file_sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_design():
    canonical = DESIGN_PATH.read_bytes().replace(b"\r\n", b"\n")
    frozen_path = DESIGN_PATH.relative_to(ROOT).as_posix()
    expected = subprocess.check_output(["git", "show", f"{FREEZE}:{frozen_path}"], cwd=ROOT)
    if canonical != expected:
        raise ValueError("Current experiment design differs from the protocol commit")
    design = json.loads(canonical)
    for name, digest in design["legacy_inputs"].items():
        if file_sha(ROOT / name) != digest:
            raise ValueError(f"Baseline SHA-256 mismatch: {name}")
    return design, json.loads((ROOT / ORIGINAL).read_bytes())


def make_models(which, old):
    if which == "M1":
        master = make_nested(old["nested"], np.random.default_rng(old["nested"]["seed"]))
        return (master,), np.ones(1)
    return tuple(Model.from_dict(x) for x in old["multi_prefix"]["cases"]), np.array(old["multi_prefix"]["nu"])


def seeds_and_draws(keys, models, size, repeats):
    groups = tuple(tuple(np.random.default_rng(k).multinomial(size, model.q, size=repeats)
                         for k, model in zip(side, models, strict=True))
                   for side in keys)
    return groups


def nested_draws(design, old, models):
    inherited = old["finite_sample"]
    sizes = design["G"]
    legacy_cells = [(name, size) for name in inherited["cases"] for size in inherited["G"]]
    keys = np.random.SeedSequence(inherited["seed"]).spawn(len(legacy_cells))
    nested_archive = {cell["G_each"]: cell["paired_rows"]
                      for cell in json.loads((ROOT / OLD_ROWS).read_bytes())["cases"]
                      if cell["case"] == design["M1"]["legacy_cell"]}
    historic = {}
    mismatch = []
    for size in sizes:
        left, right = keys[legacy_cells.index((design["M1"]["legacy_cell"], size))].spawn(2)
        sides = ((left,), (right,))
        actual = seeds_and_draws(sides, models, size, design["pairs_per_G"])
        reference = [[row[f"counts_{side}"] for row in nested_archive[size]] for side in ("A", "B")]
        if not all(np.array_equal(arr[0], orig) for arr, orig in zip(actual, reference, strict=True)):
            mismatch.append(size)
        historic[size] = sides, actual
    if mismatch:
        fallback = np.random.SeedSequence(design["M1"]["fallback_seed"]).spawn(len(sizes))
        historic = {}
        for size, cell in zip(sizes, fallback, strict=True):
            left, right = cell.spawn(2)
            sides = ((left,), (right,))
            historic[size] = sides, seeds_and_draws(sides, models, size, design["pairs_per_G"])
    return historic, {"scheme": "FALLBACK" if mismatch else "RECOVERED_NESTED_5",
                      "mismatch_G": mismatch, "historical_row_counts_checked": len(sizes) * design["pairs_per_G"]}


def produce_pairs(which, design, old, models):
    sizes, repeats = design["G"], design["pairs_per_G"]
    if which == "M1":
        plan, provenance = nested_draws(design, old, models)
    else:
        plan = {}
        for size, cell in zip(sizes, np.random.SeedSequence(design["M2"]["root_seed"]).spawn(len(sizes)), strict=True):
            sides = tuple(tuple(batch.spawn(len(models))) for batch in cell.spawn(2))
            plan[size] = sides, seeds_and_draws(sides, models, size, repeats)
        provenance = {"scheme": "FRESH_STRATIFIED", "root_seed": design["M2"]["root_seed"]}
    pairs = []
    for size, (seeds, (A, B)) in plan.items():
        spawn_A, spawn_B = (tuple(k.spawn_key for k in side) for side in seeds)
        for i in range(repeats):
            pairs.append(Pair(size, i, tuple(batch[i] for batch in A), tuple(batch[i] for batch in B),
                              spawn_A, spawn_B))
    return pairs, provenance
