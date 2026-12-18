#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
python -m unittest discover -s tests -v
python -m ravec.cli --help
