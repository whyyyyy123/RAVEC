import unittest

import torch
from test_core import fixture

from ravec.diagnostics import calibration_summary, controller_report
from ravec.model import Controller


class DiagnosticsTests(unittest.TestCase):
    def test_calibration_uses_parent_weights(self):
        result = calibration_summary([(0.25, 0, 0.5), (0.25, 0, 0.5), (0.75, 1, 1)])
        self.assertAlmostEqual(result["ece"], 0.25)
        self.assertAlmostEqual(result["brier"], 0.0625)

    def test_masked_branches_and_equal_action_weights(self):
        model = Controller(8)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        bank = fixture("calibration", 2)
        bank[0]["transitions"].append(bank[0]["transitions"][0])
        bank[0]["state"]["valid"].fill_(False)
        report = controller_report(model, bank)
        self.assertEqual(report["calibration"]["reliability"]["support"], 1)
        self.assertEqual(report["calibration"]["damage"]["support"], 2)
        self.assertEqual(report["calibration"]["repair"]["support"], 3)
        self.assertAlmostEqual(report["calibration"]["repair"]["ece"], 0.0)
        self.assertAlmostEqual(report["gain_over_uniform"], -0.5)

    def test_empty_branch_is_reported_without_a_score(self):
        report = controller_report(Controller(8), fixture("heldout", 1))
        self.assertEqual(report["calibration"]["damage"], {"support": 0})
