"""Choose a validation-only price or mixture at an expected operation target."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ravec.records import read_jsonl

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--decisions", nargs="+", required=True)
p.add_argument("--target-c0", type=float, default=2.4)
p.add_argument("--method", default="ravec")
p.add_argument("--output", required=True)
args = p.parse_args()
cells = defaultdict(list)
for path in args.decisions:
    for row in read_jsonl(path):
        if row["method"] == args.method:
            cells[row["price"], row["benchmark"], row["question_id"]].append(
                (row["cost"], row["c0"])
            )
tasks = defaultdict(list)
for (price, task, question), records in cells.items():
    tasks[price, task].append(np.mean(records, axis=0))
prices = defaultdict(list)
for (price, task), means in tasks.items():
    mean = np.mean(means, axis=0)
    prices[price].append(mean[0] / mean[1])
points = sorted((float(np.mean(values)), price) for price, values in prices.items())
below = [x for x in points if x[0] <= args.target_c0]
above = [x for x in points if x[0] >= args.target_c0]
if not below or not above:
    raise ValueError(
        "Validation prices do not bracket the requested mean cost; extend the price grid"
    )
low, high = below[-1], above[0]
weight = 0.0 if low[0] == high[0] else (args.target_c0 - low[0]) / (high[0] - low[0])
policy = {
    "method": args.method,
    "target_c0": args.target_c0,
    "prices": [low[1], high[1]],
    "probabilities": [1 - weight, weight],
    "selection_split": "validation",
}
Path(args.output).write_text(json.dumps(policy, indent=2) + "\n")
print(json.dumps(policy))
