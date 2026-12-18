"""Calibration and action ranking on labeled intervention banks."""

from collections import defaultdict
from statistics import mean

import torch

from .model import predict


def calibration_summary(rows, bins=10):
    """Each row contains prediction, observed response and parent-normalized weight."""
    groups = defaultdict(list)
    total = sum(w for _, _, w in rows)
    if not total:
        return {"support": 0}
    for prediction, observed, weight in rows:
        groups[min(int(prediction * bins), bins - 1)].append((prediction, observed, weight))
    error = sum(abs(sum((p - y) * w for p, y, w in group)) for group in groups.values())
    brier = sum(w * (p - y) ** 2 for p, y, w in rows)
    return {"support": len(rows), "brier": brier / total, "ece": error / total}


@torch.no_grad()
def controller_report(model, bank):
    heads = {"reliability": [], "repair": [], "damage": []}
    questions = defaultdict(list)
    for parent in bank:
        state = parent["state"]
        out = predict(model, state)
        initial = parent["y0"]
        if state["valid"][0]:
            heads["reliability"].append((float(out["r"][0]), initial, 1.0))
        labels = defaultdict(list)
        for t in parent["transitions"]:
            labels[t["action"]].append(t["y1"])
        head, key = ("damage", "beta") if initial else ("repair", "alpha")
        for action, outcomes in labels.items():
            weight = 1 / (len(labels) * len(outcomes))
            heads[head].extend(
                (float(out[key][action]), abs(y - initial), weight) for y in outcomes
            )
        chosen = int(out["gain"].argmax())
        gains = [mean(ys) - initial for ys in labels.values()]
        questions[parent["question_id"]].append(mean(labels[chosen]) - initial - mean(gains))
    return {
        "questions": len(questions),
        "parents": len(bank),
        "gain_over_uniform": mean(mean(values) for values in questions.values()),
        "calibration": {name: calibration_summary(rows) for name, rows in heads.items()},
    }
