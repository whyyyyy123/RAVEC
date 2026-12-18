"""Report conditional calibration and within-parent action selection on held-out data."""

import argparse
import json

from ravec.diagnostics import controller_report
from ravec.model import load_controller
from ravec.train import load_bank

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--controller", required=True)
parser.add_argument("--bank", required=True)
args = parser.parse_args()
model, _ = load_controller(args.controller)
print(json.dumps(controller_report(model, load_bank(args.bank)), indent=2))
