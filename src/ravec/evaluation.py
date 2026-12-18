"""Paired policy evaluation using a shared initial candidate."""

import json
from pathlib import Path

import numpy as np

from .episode import Episode
from .model import load_controller
from .records import public_candidate, read_jsonl
from .runtime import run


def evaluate(args):
    from .backend import Backend

    config = json.loads(Path(args.config).read_text())
    backend = Backend(config)
    model, checkpoint = load_controller(args.controller) if args.controller else (None, {})
    if model is None and any(m not in {"single", "bon"} for m in args.methods):
        raise ValueError("Learned policies require --controller")
    config["expected_costs"] = checkpoint.get("expected_costs", {})
    policy = json.loads(Path(args.policy).read_text()) if args.policy else None
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # Stream completed outputs so a long job does not hold every trace in memory.
    with (
        (out / "decisions.jsonl").open("w") as decisions,
        (out / "candidates.jsonl").open("w") as candidates,
    ):
        for task_index, task in enumerate(read_jsonl(args.tasks)):
            for replicate in range(args.replicates):
                initial_seed = args.seed + task_index * 100000 + replicate
                initial = Episode(backend, task, config, initial_seed)
                for method_index, method in enumerate(args.methods):
                    price = args.price
                    if policy and method == policy["method"]:
                        price = float(
                            np.random.default_rng(initial_seed + 77).choice(
                                policy["prices"], p=policy["probabilities"]
                            )
                        )
                    result = run(
                        initial.clone(),
                        model,
                        method,
                        initial_seed + 1000 + method_index * 100,
                        price,
                    )
                    row = {
                        "question_id": task["id"],
                        "benchmark": task["benchmark"],
                        "method": method,
                        "fit": args.fit,
                        "replicate": replicate,
                        "initial_seed": initial_seed,
                        "price": price,
                        "cost": result.paid,
                        "c0": result.c0,
                        "decoded_tokens": result.decoded,
                        "trace": result.trace,
                        "initial_parts": initial.candidates[0]["cost_parts"],
                        "controller_cost": result.controller_cost,
                        "answer": result.selected["answer"] if result.selected else None,
                        "selected_id": result.selected["id"] if result.selected else None,
                        "cost_mode": "full_prefix_replay",
                    }
                    decisions.write(json.dumps(row) + "\n")
                    for c in result.candidates:
                        candidates.write(
                            json.dumps(public_candidate(c, task), ensure_ascii=False) + "\n"
                        )
                    decisions.flush()
                    candidates.flush()
