"""Token-offset action construction, cost bounds, and search controls."""

import re
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Action:
    offset: int
    cap: int


def checkpoints(tokenizer, tokens, domain):
    # Prefixes are sliced in the original token array, never re-tokenized.
    text = tokenizer.decode(tokens, skip_special_tokens=False)
    stop = text.find("</think>")
    if stop < 0:
        stop = text.find("\\boxed{") if domain == "math" else len(text)
    if stop < 0:
        stop = len(text)
    if domain != "code":
        cue = re.search(r"(?im)^\s*(?:final answer|answer)\s*[:：]", text)
        if cue:
            stop = min(stop, cue.start())
    boundaries = []
    region = len(tokens)
    for i in range(1, len(tokens)):
        prefix = tokenizer.decode(tokens[:i], skip_special_tokens=False)
        if len(prefix) >= stop:
            region = i if len(prefix) == stop else i - 1
            break
        # Newlines are legal code boundaries; math uses step/paragraph ends.
        if prefix.endswith("\n") or (domain == "math" and prefix.endswith((". ", "。"))):
            boundaries.append(i)
    if not boundaries:
        return [0]
    return sorted(
        {0, *(min(boundaries, key=lambda j: (abs(j - f * region), j)) for f in (0.25, 0.5, 0.75))}
    )


def actions(offsets, caps=(512, 1024, 2048)):
    return [Action(j, cap) for j in offsets for cap in caps]


def pb_proposal(values, rng, gamma=2):
    """Four with-replacement proposals and one importance-corrected choice."""
    w = np.clip(np.asarray(values, dtype=float), 1e-4, 1) ** gamma
    p = w / w.sum()
    q = 0.8 * p + 0.2 / len(p)
    proposals = rng.choice(len(p), size=4, replace=True, p=q)
    importance = p[proposals] / q[proposals]
    return int(proposals[rng.choice(4, p=importance / importance.sum())])
