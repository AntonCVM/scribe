"""Messages between client and service: one JSON line per message over a Unix socket.

The socket lives in `$XDG_RUNTIME_DIR/transcribe/` (0700, in memory, gone at logout): its
permissions are the access control, there is no network port.

Requests ({"op": …}) and replies:

- `submit` {type, params, follow?} → {"id"}; with `follow`, continues like `follow`.
- `follow` {id} → {"progress": line}… and finally {"state": "done", "result": …} or
  {"state": "error" | "cancelled", "error": …}. Delivering the result deletes it.
- `collect` {id} → the end of `follow` if it finished; otherwise {"state": "queued" | "running"}.
- `queue` → {"jobs": [{id, type, state, seconds}]}.
- `cancel` {id} → {"cancelled": bool, "was": "queued" | "running" | null}. A running job
  stops at its next step and then ends as "cancelled".
- `stop` → {"ok": true} and the service exits.

Job types: `transcribe` {audios, profile, asr, language, prints, ephemeral}, `prints`
{audio, segments, speakers} and `llm` {files, seed, auto, correct, translate, minutes, model,
prompt_lang}.
"""

import json
import os
from pathlib import Path


def socket_path():
    if path := os.environ.get("TRANSCRIBE_SOCKET"):
        return Path(path)
    base = os.environ.get("XDG_RUNTIME_DIR")
    if not base:
        raise RuntimeError("XDG_RUNTIME_DIR (or TRANSCRIBE_SOCKET) is needed to place the socket.")
    return Path(base) / "transcribe" / "service.sock"


def write(f, message):
    """`f`: the socket's binary file (`socket.makefile("rwb")`)."""
    f.write(json.dumps(message, ensure_ascii=False).encode() + b"\n")
    f.flush()


def read(f):
    line = f.readline()
    return json.loads(line) if line else None
