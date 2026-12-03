#!/usr/bin/env sh
# One command, no Docker: ./run.sh
set -eu
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/pip install --quiet --no-deps --require-hashes -r requirements.txt
export PYTHONPATH=src PYTHONHASHSEED=0
.venv/bin/python -m pytest
.venv/bin/python -m bondengine run --data data/sample --out out "$@"
