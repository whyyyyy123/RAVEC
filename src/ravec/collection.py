"""Paired suffix sampling and sampling reached parents by domain."""

import json
from pathlib import Path

import numpy as np
import torch

from .costs import feasible
from .episode import Episode
from .model import load_controller
from .records import public_candidate, read_jsonl, write_jsonl
from .runtime import cost_key, run


def tensors(state):
    return {k: v for k, v in state.items() if k != "grid"}


def expand(parent, parent_id, seed, repeats=2):
    """Reset the identical parent before every independently sampled suffix."""
    data = parent.inputs(0.0, parent.config["horizon"] - parent.steps)
    rng = np.random.default_rng(seed)
    mask = feasible(
        data["bounds"],
        data["remaining"],
        data["decision_cost"],
        parent.config["horizon"] - parent.steps,
        data["token_left"],
        data["caps"],
    )
    indices = np.flatnonzero(mask)
    if not len(indices):
        return None, []
    record = {
        "parent_id": parent_id,
        "question_id": parent.question_id,
        "domain": parent.domain,
        "selected_id": parent.selected["id"] if parent.selected else None,
        "state": tensors(data),
        "transitions": [],
        "action_indices": indices.tolist(),
    }
    # Compact the grid to available actions so action weights sum to one.
    for key in ("vectors", "scalars", "valid", "bounds", "caps"):
        record["state"][key] = record["state"][key][indices]
    candidates = list(parent.candidates)
    for compact, original in enumerate(indices):
        for replicate in range(repeats):
            child = parent.clone()
            child.paid += child.decision_cost
            child.controller_cost += child.decision_cost
            candidate = child.execute(data["grid"][original], int(rng.integers(0, 2**31 - 1)))
            candidates.append(candidate)
            record["transitions"].append(
                {
                    "action": compact,
                    "replicate": replicate,
                    "selected_id": child.selected["id"] if child.selected else None,
                    "cost": candidate["cost"],
                    "parts": candidate["cost_parts"],
                    "assignment_probability": 1.0,
                    "candidate_id": candidate["id"],
                    "next": tensors(
                        child.inputs(0.0, max(1, parent.config["horizon"] - child.steps))
                    ),
                    "cost_key_terminal": cost_key(parent, data["grid"][original], True),
                    "cost_key_nonterminal": cost_key(parent, data["grid"][original], False),
                }
            )
    return record, candidates


def collect(args):
    from .backend import Backend

    config = json.loads(Path(args.config).read_text())
    backend = Backend(config)
    model = load_controller(args.controller)[0] if args.controller else None
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    questions = read_jsonl(args.tasks)
    records, candidates = [], {}
    rng = np.random.default_rng(args.seed)
    # Optional aggregation uses a domain-stratified reservoir over reached visits.
    reservoirs, seen = {}, {}
    for task in questions:
        for attempt in range(1 if model else 2):
            seed = int(rng.integers(0, 2**31 - 1))
            episode = Episode(backend, task, config, seed)
            if model:
                visited = []
                run(episode, model, "ravec", seed + 1, args.price, visited)
                domain = task["domain"]
                reservoir = reservoirs.setdefault(domain, [])
                for parent in visited:
                    seen[domain] = seen.get(domain, 0) + 1
                    item = (parent, task)
                    if len(reservoir) < args.parents_per_domain:
                        reservoir.append(item)
                    else:
                        index = int(rng.integers(seen[domain]))
                        if index < len(reservoir):
                            reservoir[index] = item
            else:
                record, raw = expand(episode, f"{task['id']}:{attempt}", seed + 2, repeats=2)
                if record:
                    records.append(record)
                candidates.update({c["id"]: public_candidate(c, task) for c in raw})
    for reservoir in reservoirs.values():
        for parent, task in reservoir:
            record, raw = expand(
                parent, f"visit:{len(records)}", int(rng.integers(0, 2**31 - 1)), repeats=1
            )
            if record:
                records.append(record)
            candidates.update({c["id"]: public_candidate(c, task) for c in raw})
    torch.save(records, output / "transitions_unlabeled.pt")
    write_jsonl(output / "candidates.jsonl", candidates.values())
    print(
        json.dumps({"parents": len(records), "candidates": len(candidates), "output": str(output)})
    )
