"""Online invariants in a finite scripted environment, without a model download."""

import unittest

import torch
from test_core import CharacterTokenizer

from ravec.collection import expand
from ravec.episode import Episode
from ravec.model import Controller
from ravec.runtime import run


class FiniteBackend:
    width = 8
    unit = 1e9
    tokenizer = CharacterTokenizer()

    def prompt(self, question):
        return [ord("Q")]

    def candidate(self, question, prompt_ids, retained, cap, domain, seed):
        text = "a\nb\nc\nFinal answer: 2"
        tokens = list(map(ord, text))
        return {
            "tokens": tokens,
            "text": text,
            "answer": "2",
            "score": 0.5,
            "hidden": torch.zeros(len(tokens) + 1, 8),
            "decoded": min(4, cap),
            "cost": 1.0,
            "cost_parts": {"generation_and_replay": 0.8, "features": 0.1, "selector": 0.1},
        }

    def bound(self, *args):
        return 1.0


class RuntimeTests(unittest.TestCase):
    def episode(self):
        cfg = {
            "initial_cap": 32,
            "suffix_caps": [4, 8, 12],
            "hard_cost_c0": 16,
            "max_tokens": 100,
            "horizon": 2,
        }
        return Episode(FiniteBackend(), {"id": "test", "prompt": "1+1?", "domain": "math"}, cfg, 0)

    def test_stop_pass_is_charged(self):
        episode = self.episode()
        before = episode.paid
        model = Controller(8)
        with torch.no_grad():
            model.q.weight.zero_()
            model.q.bias.fill_(-1.0)
        run(episode, model, "ravec", 0, 0.01)
        self.assertEqual(episode.steps, 0)
        self.assertAlmostEqual(episode.paid, before + episode.decision_cost)

    def test_forced_stop_does_not_charge_reserved_pass(self):
        episode = self.episode()
        before = episode.paid
        episode.budget = episode.paid + 0.01
        run(episode, Controller(8), "ravec", 0, 0.01)
        self.assertEqual(episode.paid, before)

    def test_selector_ties_preserve_incumbent(self):
        episode = self.episode()
        old = episode.selected["id"]
        episode.execute(episode.grid()[0], 42)
        self.assertEqual(episode.selected["id"], old)

    def test_collection_resets_parent(self):
        episode = self.episode()
        before = episode.paid
        record, candidates = expand(episode, "parent", 0, repeats=2)
        self.assertEqual(episode.steps, 0)
        self.assertEqual(episode.paid, before)
        self.assertEqual(len(record["transitions"]), 2 * len(record["state"]["vectors"]))
        self.assertTrue(
            all(t["selected_id"] == episode.selected["id"] for t in record["transitions"])
        )

    def test_no_reference_answer_in_online_state(self):
        episode = self.episode()
        self.assertNotIn("correct", vars(episode))
        self.assertNotIn("reference_answer", vars(episode))


if __name__ == "__main__":
    unittest.main()
