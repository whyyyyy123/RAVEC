"""Token-offset action construction, cost bounds, and search controls."""

from dataclasses import dataclass
import re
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


def format_answer(text, domain):
    """Format only: this function never receives answers or hidden tests."""
    final = text.rsplit("</think>", 1)[-1].strip()
    if domain == "code":
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", final, re.S)
        program = blocks[-1] if blocks else final
        try:
            compile(program, "<candidate>", "exec")
        except (SyntaxError, ValueError):
            return None
        return program if program.strip() else None
    if domain == "choice":
        choices = re.findall(
            r"(?:final answer|answer)\s*[:：]?\s*\(?([A-P])\)?(?=[.\s]|$)", final, re.I
        )
        if choices:
            labels = {c.upper() for c in choices}
            return choices[0].upper() if len(labels) == 1 else None
        match = re.fullmatch(r"\(?([A-P])\)?[.\s]*", final)
        return match.group(1).upper() if match else None
    start = final.rfind("\\boxed{")
    if start >= 0:
        depth = 1
        for i in range(start + 7, len(final)):
            depth += (final[i] == "{") - (final[i] == "}")
            if depth == 0:
                return final[start + 7 : i].strip() or None
    match = re.search(r"(?:final answer|answer)\s*[:：]\s*([^\n]+)$", final, re.I)
    return match.group(1).strip() if match else None


def feasible(bounds, remaining, decision_cost, horizon, token_left, caps):
    next_reserve = decision_cost if horizon > 1 else 0
    return (np.asarray(bounds) + next_reserve <= remaining) & (np.asarray(caps) <= token_left)


def pb_proposal(values, rng, gamma=2):
    """Four with-replacement proposals and one importance-corrected choice."""
    w = np.clip(np.asarray(values, dtype=float), 1e-4, 1) ** gamma
    p = w / w.sum()
    q = 0.8 * p + 0.2 / len(p)
    proposals = rng.choice(len(p), size=4, replace=True, p=q)
    importance = p[proposals] / q[proposals]
    return int(proposals[rng.choice(4, p=importance / importance.sum())])


class DenseOperations:
    """Dense decoder linear + attention arithmetic, 1 multiply-add = 2 ops.

    Includes Q/K/V/O, gated MLP, causal QK/AV and vocabulary projection.
    Elementwise activations/norms are not hardware FLOPs measurements.
    Hybrid/recurrent models need their own architecture ledger.
    """

    def __init__(self, config):
        if config.model_type not in {"qwen3", "qwen2", "llama"}:
            raise ValueError("This execution ledger supports dense Qwen2/Qwen3/Llama only")
        self.d = config.hidden_size
        self.layers = config.num_hidden_layers
        self.heads = config.num_attention_heads
        head_dim = getattr(config, "head_dim", self.d // self.heads)
        q = self.heads * head_dim
        kv = getattr(config, "num_key_value_heads", self.heads) * head_dim
        self.attn_width = q
        self.linear = 2 * self.d * (2 * q + 2 * kv + 3 * config.intermediate_size) * self.layers
        self.vocab = config.vocab_size

    def forward(self, n, past=0, lm_head=True):
        attention_pairs = n * past + n * (n + 1) / 2
        return (
            n * self.linear
            + 4 * self.attn_width * self.layers * attention_pairs
            + (2 * n * self.d * self.vocab if lm_head else 0)
        )

    def decode(self, prefix, count):
        return sum(self.forward(1, prefix + i) for i in range(count))


def controller_operations(width, slots=12):
    # Padded action grid. Repeated state projections/readouts are charged.
    return slots * 2 * (4 * width * 256 + 1044 * 256 + 256 * 256 + 256 * 3 + 780 * 256 + 256)
