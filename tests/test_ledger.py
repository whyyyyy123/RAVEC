import unittest

from ravec.ledger import ledger_report


class LedgerTests(unittest.TestCase):
    def test_single_and_paid_stop(self):
        base = {
            "benchmark": "math",
            "c0": 1.0,
            "trace": [],
            "initial_parts": {"generation_and_replay": 0.8, "features": 0.1, "selector": 0.2},
        }
        rows = [
            dict(base, method="single", cost=1.0, controller_cost=0),
            dict(base, method="ravec", cost=1.15, controller_cost=0.05),
        ]
        result = {r["method"]: r for r in ledger_report(rows)}
        self.assertEqual(result["single"]["components_c0"]["features"], 0.0)
        self.assertAlmostEqual(result["ravec"]["maximum_accounting_error"], 0.0)
        self.assertIsNone(result["ravec"]["root_fraction"])

    def test_replay_and_invalid_attempt_charges(self):
        parts = {"generation_and_replay": 1.0, "features": 0.1, "selector": 0.0}
        row = {
            "benchmark": "math",
            "method": "ravec",
            "initial_parts": parts,
            "c0": 1.0,
            "cost": 2.25,
            "controller_cost": 0.05,
            "trace": [{"offset": 0, "parts": parts}],
        }
        result = ledger_report([row])[0]
        self.assertEqual(result["root_fraction"], 1.0)
        self.assertAlmostEqual(result["maximum_accounting_error"], 0.0)
        self.assertEqual(result["components_c0"]["generation_and_replay"], 2.0)
