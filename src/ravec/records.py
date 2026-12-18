"""Task input, candidate export and offline correctness joins."""

import json
from pathlib import Path

import torch


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def public_candidate(candidate, task):
    return {
        "id": candidate["id"],
        "question_id": task["id"],
        "domain": task["domain"],
        "benchmark": task["benchmark"],
        "prompt": task["prompt"],
        "text": candidate["text"],
        "answer": candidate["answer"],
        "score": candidate["score"],
        "valid": candidate["answer"] is not None,
    }


def attach(args):
    bank = torch.load(args.bank, weights_only=True, map_location="cpu")
    labels = {row["id"]: row["correct"] for row in read_jsonl(args.labels)}
    if not set(labels.values()) <= {0, 1}:
        raise ValueError("Correctness labels must be binary")
    labels = {k: int(v) for k, v in labels.items()}
    for parent in bank:
        parent["y0"] = labels[parent["selected_id"]] if parent["selected_id"] else 0
        for t in parent["transitions"]:
            t["y1"] = labels[t["selected_id"]] if t["selected_id"] else 0
    torch.save(bank, args.output)
    print(json.dumps({"labeled_parents": len(bank)}))
