"""Break down decision costs by benchmark and method."""

import argparse
import json

from ravec.ledger import ledger_report

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("decisions")
args = parser.parse_args()
with open(args.decisions) as stream:
    print(json.dumps(ledger_report(json.loads(line) for line in stream if line.strip()), indent=2))
