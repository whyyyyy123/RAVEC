"""Feasible action selection and stopping for a scored candidate pool."""

import numpy as np
import torch

from .costs import feasible


def run(episode, model, method, seed, price, visited=None):
    rng = np.random.default_rng(seed)
    if method == "single":
        # Shared feature preparation belongs to the controller, not the common
        # generator+selector baseline. Single never consumes these features.
        episode.paid = episode.initial_cost
        return episode
    for h in range(episode.config["horizon"], 0, -1):
        data = episode.inputs(price, h, decision=method != "bon")
        mask = feasible(
            data["bounds"],
            data["remaining"],
            0 if method == "bon" else data["decision_cost"],
            h,
            data["token_left"],
            data["caps"],
        )
        if method in {"bon", "root"}:
            mask &= np.array([a.offset == 0 for a in data["grid"]])
        if not mask.any():
            break
        if visited is not None:
            visited.append(episode.clone())
        if method == "bon":
            # Fixed largest affordable root suffix, up to six extra candidates.
            index = max(np.flatnonzero(mask), key=lambda i: data["grid"][i].cap)
        else:
            episode.paid += episode.decision_cost
            episode.controller_cost += episode.decision_cost
            size = len(data["grid"])
            # Charge one padded 12-slot pass, including a learned STOP.
            vectors = torch.zeros(12, 4, episode.backend.width)
            scalars = torch.zeros(12, 20)
            valid = torch.zeros(12, dtype=torch.bool)
            vectors[:size], scalars[:size], valid[:size] = (
                data["vectors"],
                data["scalars"],
                data["valid"],
            )
            with torch.no_grad():
                output = model(vectors, scalars, valid)
            values = output["q"][:size].numpy()
            if method == "greedy":
                # Cost lookup is fitted on collection only; absent cells use bounds.
                values = output["gain"][:size].numpy() - price * expected_costs(episode, data, h)
            values[~mask] = -np.inf
            index = int(values.argmax())
            if values[index] <= 0:
                break
        episode.execute(data["grid"][index], int(rng.integers(0, 2**31 - 1)))
    return episode


def cost_key(episode, action, terminal):
    return f"{(len(episode.prompt_ids) + action.offset) // 256}:{action.cap}:{len(episode.pool)}:{int(terminal)}"


def expected_costs(episode, data, h):
    table = episode.config.get("expected_costs", {})
    return np.array(
        [
            table.get(cost_key(episode, a, h == 1), float(bound))
            for a, bound in zip(data["grid"], data["bounds"])
        ]
    )
