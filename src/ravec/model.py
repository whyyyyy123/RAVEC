"""Controller architecture and same-parent probability objectives."""

import torch
from torch import nn
from torch.nn import functional as F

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


def parent_probability_loss(output, action_index, y0, y1, eta=0.2):
    """One parent, equal actions, equal suffix replicates; r counted once.

    Collection enumerates every feasible action and never subsamples by outcome.
    """
    logits = output["logits"]
    y1 = y1.to(logits.dtype)
    y0 = torch.as_tensor(y0, device=logits.device, dtype=logits.dtype)
    loss = F.binary_cross_entropy_with_logits(logits[0, 0], y0)
    if "valid" in output:
        loss = loss * output["valid"][0]
    groups, targets = [], []
    for a in range(len(logits)):
        mask = action_index == a
        if not mask.any():
            raise ValueError("A parent must retain support for every recorded action")
        alpha = logits[a, 1].expand_as(y1[mask])
        beta = logits[a, 2].expand_as(y1[mask])
        branch = (1 - y0) * F.binary_cross_entropy_with_logits(
            alpha, y1[mask], reduction="none"
        ) + y0 * F.binary_cross_entropy_with_logits(beta, 1 - y1[mask], reduction="none")
        groups.append(branch.mean())
        targets.append((y1[mask] - y0).mean())
    loss = loss + torch.stack(groups).mean()
    if len(groups) > 1:
        target = torch.stack(targets)
        gain = output["gain"]
        loss = loss + eta * ((gain - gain.mean()) - (target - target.mean())).square().mean()
    return loss


def load_controller(path, device="cpu"):
    record = torch.load(path, map_location=device, weights_only=True)
    model = Controller(record["width"]).to(device)
    model.load_state_dict(record["state_dict"])
    return model.eval(), record


def save_controller(model, path, **metadata):
    torch.save({"width": model.width, "state_dict": model.state_dict(), **metadata}, path)
