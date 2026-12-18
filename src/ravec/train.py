"""Parent-normalized probability fitting and frozen finite-horizon backups."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .bellman import expected_table, make_targets, value_loss
from .model import Controller, save_controller
from .probability import calibrate, probability_loss


def load_bank(path):
    bank = torch.load(path, map_location="cpu", weights_only=True)
    if not bank:
        raise ValueError("Empty transition bank")
    for p in bank:
        if "y0" not in p or any("y1" not in t for t in p["transitions"]):
            raise ValueError("Run attach-labels with offline grader results before training")
    return bank


def disjoint(*banks):
    sets = [{p["question_id"] for p in bank} for bank in banks]
    for i in range(len(sets)):
        for j in range(i):
            if sets[i] & sets[j]:
                raise ValueError("Question IDs overlap across train/calibration/validation")


def optimize(model, train, validation, loss, config, seed):
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    rng = np.random.default_rng(seed)
    best, best_state, history = float("inf"), None, []
    # Parent batches preserve equal-parent weighting regardless of action count.
    batch_size = config["parent_batch_size"]
    for epoch in range(config["epochs"]):
        order = rng.permutation(len(train))
        model.train()
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            for i in batch:
                (loss(model, train, int(i)) / len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = float(
                torch.stack([loss(model, validation, i) for i in range(len(validation))]).mean()
            )
        history.append({"epoch": epoch + 1, "validation_loss": val})
        if val < best:
            best, best_state = val, deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return history


def fit(train, calibration, validation, config, output, seed=0):
    disjoint(train, calibration, validation)
    torch.manual_seed(seed)
    torch.set_num_threads(config.get("threads", 2))
    model = Controller(train[0]["state"]["vectors"].shape[-1])
    logs = []
    eta = config["centered_weight"]
    logs.append(
        {
            "stage": "probability",
            "epochs": optimize(
                model,
                train,
                validation,
                lambda m, b, i: probability_loss(m, b[i], eta),
                config,
                seed,
            ),
        }
    )
    lookup = expected_table(train)
    for horizon in range(1, config["horizon"] + 1):
        target = deepcopy(model).eval().requires_grad_(False)
        tables = {
            id(bank): make_targets(target, bank, horizon, config["prices"])
            for bank in (train, validation)
        }

        def objective(m, bank, i):
            value = value_loss(
                m, bank[i], tables[id(bank)][i], lookup, config["consistency_weight"]
            )
            return value + probability_loss(m, bank[i], eta) if m.training else value

        logs.append(
            {
                "stage": f"horizon_{horizon}",
                "epochs": optimize(model, train, validation, objective, config, seed + horizon),
            }
        )
    model.requires_grad_(False)
    calibrate(model, calibration)
    frozen = deepcopy(model).eval()
    tables = {
        id(bank): make_targets(frozen, bank, config["horizon"], config["prices"])
        for bank in (train, validation)
    }
    model.q.requires_grad_(True)
    logs.append(
        {
            "stage": "calibrated_q_readout",
            "epochs": optimize(
                model,
                train,
                validation,
                lambda m, b, i: value_loss(
                    m, b[i], tables[id(b)][i], lookup, config["consistency_weight"]
                ),
                config,
                seed + 100,
            ),
        }
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_controller(
        model.eval(), output / "controller.pt", seed=seed, config=config, expected_costs=lookup
    )
    (output / "training.json").write_text(json.dumps(logs, indent=2) + "\n")
    return model
