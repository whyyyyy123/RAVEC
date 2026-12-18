"""Controller architecture, prediction inputs and checkpoint I/O."""

import torch
from torch import nn

SCALARS = (
    "retained_fraction",
    "suffix_cap",
    "remaining_ops",
    "remaining_horizon",
    "price",
    "selected_score",
    "score_margin",
    "score_mean",
    "score_std",
    "valid_pool_size",
    "selected_length",
    "initial_length",
    "decoded_tokens",
    "paid_ops",
    "reopen_count",
    "root_count",
    "invalid_count",
    "location_count",
    "last_retained_fraction",
    "last_suffix_length",
)


class Controller(nn.Module):
    def __init__(self, width, scales=None):
        super().__init__()
        self.width = width
        self.projection = nn.Linear(width, 256)
        self.action = nn.Sequential(nn.Linear(1044, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.probability = nn.Linear(256, 2)
        self.q = nn.Linear(256, 1)
        self.reliability = nn.Sequential(nn.Linear(780, 256), nn.GELU(), nn.Linear(256, 1))
        self.register_buffer(
            "scales",
            torch.tensor(
                scales
                or [
                    1,
                    2048,
                    64,
                    6,
                    0.05,
                    1,
                    1,
                    1,
                    1,
                    7,
                    16384,
                    4096,
                    16384,
                    64,
                    6,
                    6,
                    6,
                    6,
                    1,
                    2048,
                ],
                dtype=torch.float32,
            ),
        )
        self.register_buffer("temperatures", torch.ones(3))

    def forward(self, vectors, scalars, valid):
        z = self.projection(vectors)
        s = scalars / self.scales
        action = self.action(torch.cat((z.flatten(-2), s), -1))
        state = torch.cat((z[..., [0, 2, 3], :].flatten(-2), s[..., 5:17]), -1)
        logits = torch.cat((self.reliability(state), self.probability(action)), -1)
        r, alpha, beta = (logits / self.temperatures).sigmoid().unbind(-1)
        r = r * valid.to(r.dtype)
        return {
            "logits": logits,
            "valid": valid,
            "r": r,
            "alpha": alpha,
            "beta": beta,
            "gain": (1 - r) * alpha - r * beta,
            "q": self.q(action).squeeze(-1),
        }


def load_controller(path, device="cpu"):
    record = torch.load(path, map_location=device, weights_only=True)
    model = Controller(record["width"]).to(device)
    model.load_state_dict(record["state_dict"])
    return model.eval(), record


def save_controller(model, path, **metadata):
    torch.save({"width": model.width, "state_dict": model.state_dict(), **metadata}, path)


def predict(model, state, h=None, price=None, remaining=None):
    scalar = state["scalars"].clone()
    if remaining is not None:
        scalar[:, 2] = remaining
    if h is not None:
        scalar[:, 3] = h
    if price is not None:
        scalar[:, 4] = price
    return model(state["vectors"], scalar, state["valid"])
