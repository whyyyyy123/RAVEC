"""Command-line collection, learning and label-free evaluation."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .model import load_controller
from .runtime import Episode, run, expand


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("collect", "evaluate"):
        p = commands.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--tasks", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--controller")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--price", type=float, default=0.01)
    commands.choices["collect"].add_argument("--parents-per-domain", type=int, default=4000)
    p = commands.choices["evaluate"]
    p.add_argument(
        "--methods",
        nargs="+",
        choices=["single", "bon", "root", "greedy", "ravec"],
        default=["single", "bon", "ravec"],
    )
    p.add_argument("--replicates", type=int, default=64)
    p.add_argument("--fit", type=int, default=0)
    p.add_argument("--policy", help="Frozen validation-selected price mixture JSON")
    p = commands.add_parser("attach-labels")
    for key in ("bank", "labels", "output"):
        p.add_argument("--" + key, required=True)
    p = commands.add_parser("train")
    for key in ("train", "calibration", "validation", "config", "output"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "train":
        from .train import fit, load_bank

        fit(
            load_bank(args.train),
            load_bank(args.calibration),
            load_bank(args.validation),
            json.loads(Path(args.config).read_text()),
            args.output,
            args.seed,
        )
    else:
        {"collect": collect, "evaluate": evaluate, "attach-labels": attach}[args.command](args)


if __name__ == "__main__":
    main()
