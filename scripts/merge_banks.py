"""Append uniformly collected aggregation rounds to the existing training bank."""

import argparse

import torch

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--inputs", nargs="+", required=True)
p.add_argument("--output", required=True)
args = p.parse_args()
bank = [
    parent
    for path in args.inputs
    for parent in torch.load(path, weights_only=True, map_location="cpu")
]
torch.save(bank, args.output)
print(f"Saved {len(bank)} parent visits")
