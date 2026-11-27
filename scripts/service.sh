#!/usr/bin/env bash
# Start the transcription service with the models' environment (GPU, ffmpeg, uv).
# The client launches it when needed; running it by hand shows why it does not start.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Paths of this machine (VOICE_MODELS_DIR…): outside the repo direnv does not load them.
if [ -f "$ROOT/.env.local" ]; then
  set -a
  # shellcheck disable=SC1091
  . "$ROOT/.env.local"
  set +a
fi

# Inside the devShell (or on a machine without Nix, with the toolchain installed) run directly.
if [ -n "${TRITON_LIBCUDA_PATH:-}" ] || ! command -v nix >/dev/null 2>&1; then
  exec uv run --frozen transcribe serve "$@"
fi
exec nix develop "$ROOT" -c uv run --frozen transcribe serve "$@"
