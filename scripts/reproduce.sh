#!/usr/bin/env bash
# Reproduit le premier benchmark depuis un environnement vierge (Linux, macOS, Raspberry Pi OS).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/python -m singularai run configs/itsm_pi5.yaml
