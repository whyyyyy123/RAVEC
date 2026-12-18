"""Parent-normalized branch losses, centered action contrasts and calibration."""

import torch
from torch.nn import functional as F

from .model import predict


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


def probability_loss(model, parent, eta):
    output = predict(model, parent["state"])
    actions = torch.tensor([t["action"] for t in parent["transitions"]])
    y1 = torch.tensor([t["y1"] for t in parent["transitions"]], dtype=torch.float32)
    return parent_probability_loss(output, actions, parent["y0"], y1, eta=eta)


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
