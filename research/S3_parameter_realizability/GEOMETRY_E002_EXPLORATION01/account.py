"""Post-hoc attribution of the already observed differences, with no new policies fitted."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys


def median(data):
    ordered = sorted(data)
    if len(ordered) != 96:
        raise ValueError("timing coverage")
    return (ordered[47] + ordered[48]) / 2


def records(folder, name):
    path = folder / name
    with (gzip.open(path, "rt", encoding="utf8") if name.endswith(".gz")
          else path.open(encoding="utf8")) as handle:
        yield from csv.DictReader(handle)


def identity(row):
    return tuple(row[k] for k in ("arm", "rep", "i", "l", "b"))


def split(tree, fee):
    """Change the second decision first. Attribute downstream fees to opening that branch."""
    p = float(tree[0, 0]["auto"])
    later = sum(float(s["weight"]) * int(s["value"]) for (t, h), s in tree.items() if t)
    for (t, h), state in tree.items():
        chosen = int(state["value"])
        gain = float(state["gain"])
        mass = float(state["weight"]) * (p if t else 1.)
        moved = mass * (chosen - float(state["auto"]))
        extra = moved * fee * (1 if t else 1 + later)
        net = moved * gain
        yield t, int(gain > 0), chosen, extra, net, extra + net


def describe(root):
    trees = defaultdict(dict)
    for row in records(root, "decisions.csv.gz"):
        trees[identity(row)][int(row["t"]), int(row["h"])] = row
    groups, nums, errors = defaultdict(list), defaultdict(int), []
    for delta in records(root, "effects.csv.gz"):
        key = identity(delta)
        group = key[0], "seen" if int(key[3]) in (20, 60, 120) else "unseen"
        nums[group] += 1
        tree = trees.pop(key)
        parts = list(split(tree, int(key[3])/1000))
        for idx, field in enumerate(("cost", "net", "success"), 3):
            errors.append(abs(sum(x[idx] for x in parts) - float(delta[field])))
        for t, positive, predicted, *values in parts:
            groups[group + (t, positive, predicted)].append(values)
    if trees or sum(nums.values()) != 9600 or len(groups) != 48 or max(errors) > 1e-12:
        raise ValueError("attribution coverage or arithmetic")
    table = []
    for (arm, subset, step, positive, predicted), data in sorted(groups.items()):
        n = nums[arm, subset]
        cost, net, success = (sum(x)/n for x in zip(*data))
        table.append(dict(arm=arm, subset=subset, step=step, actual_positive=positive,
                          predicted_positive=predicted, histories=len(data), denominator=n,
                          cost=cost, net=net, success=success))

    train = defaultdict(lambda: defaultdict(int))
    for row in records(root, "training.csv.gz"):
        for k in ("n", "forced", "voluntary", "second", "second_after_forced", "wins",
                  "cost_units", "forced_units"):
            train[row["arm"]][k] += int(row[k])
    for row in records(root, "interventions.csv.gz"):
        dest = train[row["arm"]]
        dest["value_trials"] += int(row["stop_n"]) + int(row["ask_n"])
        dest["value_cost_units"] += int(row["cost_units"])
        dest["value_queries"] += int(row["cost_units"]) // int(row["l"])
    times = list(records(root, "timing.csv"))
    info = dict(scope="POST_HOC_ACCOUNTING", cells=sum(nums.values()), max_error=max(errors),
                training=train, table_time_median_ms={
                    col: median(float(r[col]) / 1e6 for r in times)
                    for col in ("policy_table_ns", "value_table_ns")})
    return info, table


if __name__ == "__main__":
    root, output = map(Path, sys.argv[1:])
    info, table = describe(root)
    output.mkdir(exist_ok=True, parents=True)
    with (output / "attribution.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    with (output / "accounting.json").open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(info, indent=2, allow_nan=False) + "\n")
