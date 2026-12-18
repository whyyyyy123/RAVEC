"""Join offline correctness labels and compute paired question-cluster intervals."""

import argparse
import json
from pathlib import Path

from ravec.records import read_jsonl
from ravec.statistics import bootstrap_gain, paired_arrays

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--decisions", nargs="+", required=True)
p.add_argument("--labels", nargs="+", required=True)
p.add_argument("--comparator", default="bon")
p.add_argument("--method", default="ravec")
p.add_argument("--output", required=True)
p.add_argument("--benchmarks", nargs="+")
args = p.parse_args()
labels = {r["id"]: r["correct"] for path in args.labels for r in read_jsonl(path)}
records = [
    r
    for path in args.decisions
    for r in read_jsonl(path)
    if r["method"] in {args.comparator, args.method}
    and (not args.benchmarks or r["benchmark"] in args.benchmarks)
]
for row in records:
    row["correct"] = labels[row["selected_id"]] if row["selected_id"] else 0
    if row["method"] in {"single", "bon"}:
        row["fit"] = -1
fits = sorted({r["fit"] for r in records if r["fit"] >= 0}) or [0]
arrays = paired_arrays(records, [args.comparator, args.method], fits)
result = {
    "point_and_cluster_ci": bootstrap_gain(arrays),
    "nested_ci": bootstrap_gain(arrays, nested=True),
    "benchmarks": list(arrays),
    "independent_questions": {k: a.shape[1] for k, a in arrays.items()},
}
Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
