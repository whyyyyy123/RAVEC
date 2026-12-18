"""Candidate pool, checkpoint features and per-episode resource state."""

from copy import copy

import numpy as np
import torch

from .actions import actions, checkpoints
from .costs import controller_operations


class Episode:
    def __init__(self, backend, task, config, seed):
        self.backend, self.config = backend, config
        # Reference answers and tests are deliberately absent from the online state.
        self.question, self.domain = task["prompt"], task["domain"]
        self.question_id = task["id"]
        self.prompt_ids = backend.prompt(self.question)
        initial = backend.candidate(
            self.question, self.prompt_ids, [], config["initial_cap"], self.domain, seed
        )
        initial["id"] = f"{self.question_id}:initial:{seed}"
        self.cache_features(initial)
        self.candidates = [initial]
        self.pool = [initial] if initial["answer"] is not None else []
        self.initial_length = len(initial["tokens"])
        self.question_vector = initial["checkpoints"][0]
        self.initial_cost = initial["cost"] - initial["cost_parts"]["features"]
        self.c0 = task.get("c0", self.initial_cost)
        self.budget = self.c0 * config["hard_cost_c0"]
        self.paid = initial["cost"]
        self.decoded = initial["decoded"]
        if self.paid > self.budget or self.decoded > config["max_tokens"]:
            raise ValueError("Reduce the common initial cap to fit the task budget")
        self.steps = self.roots = self.invalid = 0
        self.last_fraction = self.last_length = 0
        self.locations = {}
        self.trace = []
        self.controller_cost = 0.0
        self.decision_cost = controller_operations(backend.width) / backend.unit

    def cache_features(self, candidate):
        hidden = candidate.pop("hidden")
        offsets = (
            checkpoints(self.backend.tokenizer, candidate["tokens"], self.domain)
            if candidate["answer"] is not None
            else [0]
        )
        candidate["checkpoints"] = {
            j: hidden[len(self.prompt_ids) + j - 1].clone() for j in offsets
        }
        candidate["endpoint"] = hidden[-1].clone()

    @property
    def selected(self):
        # Python's max returns the first item on ties: preserve earlier arrival.
        return max(self.pool, key=lambda c: c["score"]) if self.pool else None

    def clone(self):
        result = copy(self)
        for name in ("candidates", "pool", "trace"):
            setattr(result, name, list(getattr(self, name)))
        result.locations = dict(self.locations)
        return result

    def grid(self):
        selected = self.selected
        offsets = selected["checkpoints"] if selected else [0]
        return actions(offsets, self.config["suffix_caps"])

    def inputs(self, price, horizon, decision=True):
        grid = self.grid()
        selected = self.selected
        zero = torch.zeros(self.backend.width)
        endpoint = selected["endpoint"] if selected else zero
        pooled = torch.stack([c["endpoint"] for c in self.pool]).mean(0) if self.pool else zero
        scores = sorted([c["score"] for c in self.pool], reverse=True)
        length = len(selected["tokens"]) if selected else 0
        paid = self.paid + (self.decision_cost if decision else 0.0)
        remaining = self.budget - paid
        state = [
            scores[0] if scores else 0,
            scores[0] - scores[1] if len(scores) > 1 else 0,
            float(np.mean(scores)) if scores else 0,
            float(np.std(scores)) if scores else 0,
            len(scores),
            length,
            self.initial_length,
            self.decoded,
            paid,
            self.steps,
            self.roots,
            self.invalid,
        ]
        vectors, scalars, bounds = [], [], []
        for a in grid:
            checkpoint = selected["checkpoints"][a.offset] if a.offset else self.question_vector
            fraction = a.offset / max(length, 1)
            vectors.append(torch.stack([self.question_vector, checkpoint, endpoint, pooled]))
            scalars.append(
                [
                    fraction,
                    a.cap,
                    remaining,
                    horizon,
                    price,
                    *state,
                    self.locations.get(a.offset, 0),
                    self.last_fraction,
                    self.last_length,
                ]
            )
            bounds.append(self.backend.bound(self.prompt_ids, a.offset, a.cap, length))
        return {
            "vectors": torch.stack(vectors),
            "scalars": torch.tensor(scalars, dtype=torch.float32),
            "valid": torch.full((len(grid),), bool(selected)),
            "bounds": torch.tensor(bounds, dtype=torch.float64),
            "caps": torch.tensor([a.cap for a in grid]),
            "grid": grid,
            "token_left": self.config["max_tokens"] - self.decoded,
            "decision_cost": self.decision_cost,
            "remaining": remaining,
        }

    def execute(self, action, seed):
        selected = self.selected
        retained = selected["tokens"][: action.offset] if selected else []
        candidate = self.backend.candidate(
            self.question, self.prompt_ids, retained, action.cap, self.domain, seed
        )
        ancestry = selected["id"] if selected else self.candidates[0]["id"]
        candidate["id"] = f"{ancestry}/s{seed}:j{action.offset}:l{action.cap}"
        self.cache_features(candidate)
        self.candidates.append(candidate)
        self.paid += candidate["cost"]
        self.decoded += candidate["decoded"]
        self.steps += 1
        self.roots += action.offset == 0
        self.invalid += candidate["answer"] is None
        self.locations[action.offset] = self.locations.get(action.offset, 0) + 1
        self.last_fraction = action.offset / max(len(selected["tokens"]) if selected else 0, 1)
        self.last_length = candidate["decoded"]
        if candidate["answer"] is not None:
            self.pool.append(candidate)
        self.trace.append(
            {
                "offset": action.offset,
                "cap": action.cap,
                "seed": seed,
                "candidate_id": candidate["id"],
                "cost": candidate["cost"],
                "parts": candidate["cost_parts"],
                "paid": self.paid,
                "selected_id": self.selected["id"] if self.selected else None,
            }
        )
        if self.paid > self.budget + 1e-6 or self.decoded > self.config["max_tokens"]:
            raise RuntimeError("Executed action exceeded its hard budget")
        return candidate
