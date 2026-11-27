#!/usr/bin/env bash
# Quality gate: lint, format and tests (no GPU, no models).
set -euo pipefail
cd "$(dirname "$0")/.."
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen python -m unittest discover -s tests -t .
