#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${LEROBOT_PYTHON:-$HOME/work/lerobot-hw/.venv/bin/python}"

cd "$REPO_ROOT"
PYTHONPATH="$REPO_ROOT/src" exec "$PYTHON_BIN" -m so101_classical_control.eval.layout_live "$@"
