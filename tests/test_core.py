import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ravec.actions import checkpoints, pb_proposal
from ravec.answers import format_answer
from ravec.bellman import next_value
from ravec.costs import DenseOperations, feasible
from ravec.model import Controller, load_controller, save_controller
from ravec.probability import parent_probability_loss
from ravec.statistics import bootstrap_gain, frontier_cost, paired_arrays
from ravec.train import disjoint, fit


class CharacterTokenizer:
    def decode(self, tokens, **kwargs):
        return "".join(chr(i) for i in tokens)


def fixture(prefix, n=3):
    """Labeled parent states with paired actions."""
    rng = torch.Generator().manual_seed(31)
    parents = []
    for i in range(n):
        vectors = torch.randn(2, 4, 8, generator=rng)
        vectors[1, [0, 2, 3]] = vectors[0, [0, 2, 3]]
        scalar = torch.zeros(2, 20)
        scalar[:, 1:5] = torch.tensor([512, 20, 2, 0.01])
        scalar[:, 5:17] = torch.tensor([0.5, 0, 0.5, 0, 1, 100, 100, 100, 1, 0, 0, 0])
        scalar[1, 0] = 0.5
        state = {
            "vectors": vectors,
            "scalars": scalar,
            "valid": torch.ones(2, dtype=torch.bool),
            "bounds": torch.tensor([1.0, 1.0]),
            "caps": torch.tensor([512, 512]),
            "remaining": 20.0,
            "token_left": 1024,
            "decision_cost": 0.01,
        }
        p = {
            "question_id": f"{prefix}:{i}",
            "parent_id": f"{prefix}:{i}",
            "y0": i % 2,
            "state": state,
            "transitions": [],
        }
        for a in range(2):
            p["transitions"].append(
                {
                    "action": a,
                    "y1": a,
                    "cost": 0.5,
                    "next": state,
                    "cost_key_terminal": str(a) + ":1",
                    "cost_key_nonterminal": str(a) + ":0",
                }
            )
        parents.append(p)
    return parents


class ControllerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(2)

    def test_exact_parameter_count(self):
        for width in (8, 4096):
            model = Controller(width)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 256 * width + 534532)

    def test_reliability_excludes_action_features(self):
        model = Controller(8)
        state = fixture("x")[0]["state"]
        out = model(state["vectors"], state["scalars"], state["valid"])
        self.assertEqual(out["r"][0], out["r"][1])
        state["scalars"][1, :5] *= 20
        state["vectors"][1, 1] *= -13
        changed = model(state["vectors"], state["scalars"], state["valid"])
        self.assertEqual(changed["r"][1], out["r"][1])

    def test_invalid_incumbent_reliability_zero(self):
        p = fixture("x")[0]["state"]
        out = Controller(8)(p["vectors"], p["scalars"], torch.zeros(2, dtype=torch.bool))
        self.assertTrue((out["r"] == 0).all())
        torch.testing.assert_close(out["gain"], out["alpha"])

    def test_conditional_damage_branch_mask(self):
        logits = torch.zeros(2, 3, requires_grad=True)
        loss = parent_probability_loss(
            {"logits": logits, "gain": torch.zeros(2)},
            torch.tensor([0, 1]),
            0.0,
            torch.tensor([1.0, 0.0]),
            eta=0,
        )
        loss.backward()
        self.assertTrue((logits.grad[:, 2] == 0).all())
        self.assertLess(logits.grad[0, 1], 0)
        self.assertGreater(logits.grad[1, 1], 0)

    def test_terminal_backup_does_not_charge_next_controller(self):
        t = fixture("x")[0]["transitions"][0]
        self.assertEqual(next_value(Controller(8), t, 1, 0.01), (0.0, 0.0))
        t["next"]["remaining"] = 0.0
        self.assertEqual(next_value(Controller(8), t, 2, 0.01), (0.0, 0.0))

    def test_relabel_recomputes_next_call_and_stop(self):
        t = fixture("x")[0]["transitions"][0]
        model = Controller(8)
        with torch.no_grad():
            model.q.weight.zero_()
            model.q.bias.fill_(-1)
        self.assertEqual(next_value(model, t, 2, 0.01, budget=1.0), (0.0, 0.0))
        self.assertEqual(next_value(model, t, 2, 0.01, budget=2.0), (0.0, 0.01))
        self.assertEqual(next_value(model, t, 1, 0.01, budget=2.0), (0.0, 0.0))

    def test_centered_loss_uses_action_means(self):
        pred = {"logits": torch.zeros(2, 3), "gain": torch.tensor([0.2, -0.2])}
        indexes = torch.tensor([0, 0, 1, 1])
        labels = torch.tensor([1.0, 1.0, 0.0, 0.0])

        def loss(eta):
            return parent_probability_loss(pred, indexes, 0.0, labels, eta)

        torch.testing.assert_close(loss(0.2) - loss(0), torch.tensor(0.2 * 0.3**2))

    def test_checkpoint_roundtrip(self):
        model = Controller(8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "controller.pt"
            save_controller(model, path)
            other, _ = load_controller(path)
            for a, b in zip(model.parameters(), other.parameters()):
                torch.testing.assert_close(a, b)

    def test_short_training_pipeline(self):
        config = {
            "learning_rate": 3e-4,
            "weight_decay": 0.01,
            "parent_batch_size": 2,
            "epochs": 1,
            "horizon": 2,
            "centered_weight": 0.2,
            "consistency_weight": 0.1,
            "prices": [0.0, 0.01],
        }
        with tempfile.TemporaryDirectory() as tmp:
            model = fit(fixture("train"), fixture("cal"), fixture("val"), config, tmp)
            self.assertTrue(torch.isfinite(model.temperatures).all())
            self.assertTrue((model.temperatures > 0).all())
            self.assertEqual(
                [n for n, p in model.named_parameters() if p.requires_grad], ["q.weight", "q.bias"]
            )

    def test_split_overlap_rejected(self):
        with self.assertRaises(ValueError):
            disjoint(fixture("same"), fixture("same"))


class ProtocolTests(unittest.TestCase):
    def test_boundaries_and_root(self):
        tokenizer = CharacterTokenizer()
        text = "one\ntwo\nthree\nfour\n\\boxed{3}"
        offsets = checkpoints(tokenizer, list(map(ord, text)), "math")
        self.assertEqual(offsets[0], 0)
        self.assertEqual(len(set(offsets)), len(offsets))
        self.assertTrue(all(j == 0 or text[j - 1] == "\n" for j in offsets))
        self.assertEqual(checkpoints(tokenizer, list(map(ord, "no boundary")), "math"), [0])

    def test_format_never_uses_correctness(self):
        self.assertEqual(format_answer("\\boxed{wrong}", "math"), "wrong")
        self.assertIsNone(format_answer("not finished", "math"))
        self.assertEqual(format_answer("Answer: (C)", "choice"), "C")
        self.assertIsNone(format_answer("Answer: B\nFinal answer: C", "choice"))
        self.assertIsNone(format_answer("def f(:", "code"))
        self.assertEqual(format_answer("return_value = 0", "code"), "return_value = 0")

    def test_feasibility_reserves_next_pass_and_tokens(self):
        self.assertEqual(feasible([0.9, 0.8], 1, 0.2, 2, 600, [512, 1024]).tolist(), [False, False])
        self.assertEqual(feasible([0.9], 1, 0.2, 1, 600, [512]).tolist(), [True])

    def test_dense_cost_context_growth(self):
        c = SimpleNamespace(
            model_type="qwen3",
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=32,
            vocab_size=100,
        )
        ops = DenseOperations(c)
        self.assertGreater(ops.forward(1, 200), ops.forward(1, 20))
        self.assertGreater(ops.forward(32), ops.forward(16))

    def test_pb_sampler_index(self):
        rng = np.random.default_rng(0)
        self.assertTrue(all(0 <= pb_proposal([0.1, 0.4, 0.8], rng) < 3 for _ in range(20)))

    def test_cluster_unit_and_shared_baseline_bank(self):
        rows = [
            {
                "benchmark": "math",
                "question_id": q,
                "method": m,
                "fit": fit,
                "replicate": r,
                "correct": int(m == "ravec"),
            }
            for q in ("a", "b")
            for m, fit in (("bon", -1), ("ravec", 0), ("ravec", 1))
            for r in range(4)
        ]
        arrays = paired_arrays(rows, ["bon", "ravec"], [0, 1])
        self.assertEqual(arrays["math"].shape, (2, 2, 2))
        self.assertEqual(bootstrap_gain(arrays, draws=10)["gain_pp"], 100.0)

    def test_unattained_frontier_is_not_extrapolated(self):
        self.assertIsNone(frontier_cost([1, 2], [0.5, 0.7], 0.9))
        self.assertAlmostEqual(frontier_cost([1, 2, 3], [0.5, 0.7, 0.6], 0.6), 1.5)


if __name__ == "__main__":
    unittest.main()
