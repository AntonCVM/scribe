#!/usr/bin/env bash
# Puerta de calidad: lint y formato.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run --frozen ruff check .
uv run --frozen ruff format --check .
