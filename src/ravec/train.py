"""Parent-normalized probability fitting and frozen finite-horizon backups."""

from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .model import Controller, parent_probability_loss, save_controller
from .actions import feasible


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


def predict(model, state, h=None, price=None, remaining=None):
    scalar = state["scalars"].clone()
    if remaining is not None:
        scalar[:, 2] = remaining
    if h is not None:
        scalar[:, 3] = h
    if price is not None:
        scalar[:, 4] = price
    return model(state["vectors"], scalar, state["valid"])


def probability_loss(model, parent, eta):
    output = predict(model, parent["state"])
    actions = torch.tensor([t["action"] for t in parent["transitions"]])
    y1 = torch.tensor([t["y1"] for t in parent["transitions"]], dtype=torch.float32)
    return parent_probability_loss(output, actions, parent["y0"], y1, eta=eta)


def next_value(target, transition, h, price, budget=None):
    if h == 1:
        return 0.0, 0.0
    state = transition["next"]
    # The next state stores its balance after reserving its scoring pass.
    balance = (
        state["remaining"]
        if budget is None
        else budget - transition["cost"] - state["decision_cost"]
    )
    mask = feasible(
        state["bounds"], balance, state["decision_cost"], h - 1, state["token_left"], state["caps"]
    )
    if not mask.any():
        return 0.0, 0.0
    # A feasible next decision executes even when its learned choice is STOP.
    with torch.no_grad():
        values = predict(target, state, h - 1, price, balance)["q"]
        return max(0.0, float(values[mask].max())), state["decision_cost"]


def make_targets(target, bank, horizons, prices):
    result = []
    for parent in bank:
        rows = []
        max_h = int(parent["state"]["scalars"][0, 3])
        for h in range(1, min(horizons, max_h) + 1):
            # Relabel with the smallest balance supporting this entire grid.
            state = parent["state"]
            reserve = state["decision_cost"] if h > 1 else 0.0
            tight = float(state["bounds"].max()) + reserve
            for budget in sorted({tight, state["remaining"]}):
                for price in prices:
                    targets = []
                    for t in parent["transitions"]:
                        future, next_call = next_value(target, t, h, price, budget)
                        targets.append(
                            t["y1"] - parent["y0"] - price * (t["cost"] + next_call) + future
                        )
                    rows.append((h, price, budget, torch.tensor(targets, dtype=torch.float32)))
        result.append(rows)
    return result


def expected_table(bank):
    table = {}
    for p in bank:
        for t in p["transitions"]:
            for terminal in (True, False):
                key = t["cost_key_terminal" if terminal else "cost_key_nonterminal"]
                state = t["next"]
                can_score = feasible(
                    state["bounds"],
                    state["remaining"],
                    state["decision_cost"],
                    int(state["scalars"][0, 3]),
                    state["token_left"],
                    state["caps"],
                ).any()
                next_call = state["decision_cost"] if not terminal and can_score else 0.0
                table.setdefault(key, []).append(t["cost"] + next_call)
    return {key: float(np.mean(values)) for key, values in table.items()}


def value_loss(model, parent, target_rows, lookup, consistency):
    index = torch.tensor([t["action"] for t in parent["transitions"]])
    losses = []
    for h, price, budget, targets in target_rows:
        output = predict(model, parent["state"], h, price, budget)
        per_transition = F.huber_loss(output["q"][index], targets, reduction="none", delta=1.0)
        groups = [per_transition[index == a].mean() for a in range(len(output["q"]))]
        value = torch.stack(groups).mean()
        if h == 1:
            costs = []
            for a in range(len(output["q"])):
                t = next(t for t in parent["transitions"] if t["action"] == a)
                costs.append(
                    lookup.get(t["cost_key_terminal"], float(parent["state"]["bounds"][a]))
                )
            one_step = output["gain"] - price * torch.tensor(costs)
            value = value + consistency * F.huber_loss(output["q"], one_step.detach())
        losses.append(value)
    return torch.stack(losses).mean()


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


def calibrate(model, bank):
    # Scalar optimization only. Equal parent/action/replicate weighting is retained.
    cached = []
    with torch.no_grad():
        for p in bank:
            cached.append((p, predict(model, p["state"])["logits"].detach()))
    log_temperature = torch.zeros(3, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        r_loss, alpha_loss, beta_loss = [], [], []
        for p, raw in cached:
            logits = raw / log_temperature.exp()
            if bool(p["state"]["valid"][0]):
                r_loss.append(
                    F.binary_cross_entropy_with_logits(logits[0, 0], torch.tensor(float(p["y0"])))
                )
            groups = []
            for a in range(len(logits)):
                values = [
                    t["y1"] if not p["y0"] else 1 - t["y1"]
                    for t in p["transitions"]
                    if t["action"] == a
                ]
                labels = torch.tensor(values, dtype=torch.float32)
                groups.append(
                    F.binary_cross_entropy_with_logits(
                        logits[a, 1 if not p["y0"] else 2].expand_as(labels), labels
                    )
                )
            (alpha_loss if not p["y0"] else beta_loss).append(torch.stack(groups).mean())
        branches = [
            torch.stack(values).mean() for values in (r_loss, alpha_loss, beta_loss) if values
        ]
        loss = torch.stack(branches).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    model.temperatures.copy_(log_temperature.detach().exp())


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
