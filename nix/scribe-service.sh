#!/usr/bin/env bash
# The installed service (flake.nix fills in the store paths).
#
# Nix brings what is light and exact: this code, Python, uv, ffmpeg and the libraries the
# PyPI wheels expect. The heavy part (PyTorch, NeMo, the DiCoW stage: several GB of wheels)
# uv installs from the locked versions (uv.lock, in the store) into environments outside the
# store, in ~/.local/share/scribe, reusing its cache. They are synced again whenever Python
# or a lock changes, so a nixpkgs update cannot leave them pointing at a deleted Python.
#
#   scribe-service           sync if needed, then run the service (systemd starts it so)
#   scribe-service --setup   sync both environments now and exit (`scribe setup`)
#
# The service is exec'd, not a child: systemd socket activation hands the sockets to this
# PID (LISTEN_PID).
set -euo pipefail

export PATH="@path@${PATH:+:$PATH}"
export UV_PYTHON="@python@" UV_PYTHON_DOWNLOADS=never
# PyPI wheels expect libstdc++/zlib from a regular Linux; libcuda is in /run/opengl-driver.
export LD_LIBRARY_PATH="@libPath@:/run/opengl-driver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Triton (torch.compile) looks for libcuda with /sbin/ldconfig, which NixOS lacks.
export TRITON_LIBCUDA_PATH=/run/opengl-driver/lib
# Triton compiles a small C launcher the first time it builds a kernel (flex_attention in
# the diarizer): it needs a C compiler, which the devShell brings without saying so.
export CC="@cc@"

data="${XDG_DATA_HOME:-$HOME/.local/share}/scribe"
main_env="$data/env"
export SCRIBE_DICOW_PROJECT="@share@/dicow" SCRIBE_DICOW_ENV="$data/dicow-env"
export VOICE_MODELS_DIR="${VOICE_MODELS_DIR:-$data/models}"

sync_main() {
  echo "[setup] models' environment → $main_env (the first time: several GB, from uv's cache if there)"
  UV_PROJECT_ENVIRONMENT="$main_env" uv sync --frozen --no-dev --no-install-project \
    --project "@share@/project"
  echo "@stamp@" >"$main_env/.scribe-stamp"
}

sync_dicow() {
  echo "[setup] DiCoW's environment → $SCRIBE_DICOW_ENV"
  UV_PROJECT_ENVIRONMENT="$SCRIBE_DICOW_ENV" uv sync --frozen --project "$SCRIBE_DICOW_PROJECT"
}

if [ "${1:-}" = "--setup" ]; then
  sync_main
  sync_dicow # the service syncs it itself on first use (`uv run`); here, now
  echo "[setup] done"
  exit 0
fi

if [ "$(cat "$main_env/.scribe-stamp" 2>/dev/null)" != "@stamp@" ]; then
  sync_main
fi

export PYTHONPATH="@site@${PYTHONPATH:+:$PYTHONPATH}"
exec "$main_env/bin/python" -m scribe.cli serve "$@"
