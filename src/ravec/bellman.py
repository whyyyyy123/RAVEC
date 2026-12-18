"""Frozen value backups under compatible price, budget and horizon labels."""

import numpy as np
import torch
from torch.nn import functional as F

from .costs import feasible
from .model import predict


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
