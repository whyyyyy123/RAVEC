"""Operation counts for generation, selection and padded controller decisions."""

import numpy as np


def feasible(bounds, remaining, decision_cost, horizon, token_left, caps):
    next_reserve = decision_cost if horizon > 1 else 0
    return (np.asarray(bounds) + next_reserve <= remaining) & (np.asarray(caps) <= token_left)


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
