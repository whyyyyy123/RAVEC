"""Grade exact strings or rational numbers offline. Use benchmark graders for code."""

import argparse
from fractions import Fraction

from ravec.records import read_jsonl, write_jsonl


def matches(answer, reference):
    if answer is None:
        return False
    if answer.strip() == str(reference).strip():
        return True
    try:
        return Fraction(answer) == Fraction(str(reference))
    except (ValueError, ZeroDivisionError):
        return False


parser = argparse.ArgumentParser(description=__doc__)
for key in ("references", "candidates", "output"):
    parser.add_argument("--" + key, required=True)
args = parser.parse_args()
refs = {r["id"]: r["answer"] for r in read_jsonl(args.references)}
labels = {}
for row in read_jsonl(args.candidates):
    if row["domain"] == "code":
        raise ValueError("Supply labels from the task's isolated code grader")
    correct = matches(row["answer"], refs[row["question_id"]])
    labels[row["id"]] = {"id": row["id"], "correct": int(correct)}
write_jsonl(args.output, labels.values())
