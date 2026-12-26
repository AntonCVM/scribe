"""HTTP between client and service, over a Unix socket (local) or TCP (other machines).

The same API on both, the way Docker and llama.cpp do it: only the address changes.

- **Unix socket** (default, `$XDG_RUNTIME_DIR/scribe/service.sock`, 0700 folder): its
  permissions are the access control. The caller is "local", the machine's owner: it sees
  and can cancel every job, and stop the service.
- **Behind a front** (`SCRIBE_FRONT=127.0.0.1:port` on the service): something in between
  has checked who the client is and says it in `X-Scribe-Client`; each sees only its own.
- **TCP** (`SCRIBE_LISTEN=host:port` on the service, `SCRIBE_HOST` on the client): every
  request but `/v1/health` needs `Authorization: Bearer <token>`, from the service's tokens
  file (`SCRIBE_TOKENS`, one `name token` per line, readable only by its owner). Each token
  sees only its own jobs and uploads. There is no TLS: put it on a private network
  (Tailscale) or behind a proxy that adds it.

Requests carrying an `Origin` header are refused on both: no web page gets to drive the
service through a browser (the DNS-rebinding class of bugs Ollama had, CVE-2024-28224).

The audio travels in the request, never as a path: the service reads nothing of the
client's disk, so it can live on another machine.

    GET    /v1/health                → {"ok": true, "llm": bool, "loaded": bool, "gpu": bool}  (no token
                                     needed); llm: it takes `llm` jobs, else the client runs
                                     that stage; loaded: it keeps a model in the GPU; gpu: it holds
                                     some of it, model or not
    PUT    /v1/uploads?name=a.m4a    body: the audio → {"upload": id}
    POST   /v1/jobs[?follow=1]       {type, params} → {"id"}; with follow, a stream of JSON
                                     lines: {"id"}, {"progress": line}…, and the final state
    GET    /v1/jobs                  → {"jobs": [{id, type, state, seconds}]}
    GET    /v1/jobs/ID/events        the stream of `follow`, from the start
    POST   /v1/jobs/ID/collect       the final state if it finished, else {"state": queued|running}
    DELETE /v1/jobs/ID               cancel → {"cancelled": bool, "was": queued|running|null}
    POST   /v1/unload                free the GPU now; 409 while a job runs or waits
    POST   /v1/stop                  local only: the service exits

Final states: {"state": "done", "result": …} or {"state": "error" | "cancelled", "error": …}.
Delivering a result deletes it. Errors: an HTTP status and {"error": reason}.

Job types: `transcribe` {audios: [{upload, ref}], profile, asr, language, prints, ephemeral},
`prints` {upload, segments, speakers} and `llm` {files, seed, auto, correct, translate,
minutes, summary, model, prompt_lang}. An upload belongs to whoever sent it, serves one job and is
deleted when that job ends (or after 10 minutes unused). `ref` is the client's name for the
audio: returned as each result's `audio`, never opened.

Standard library only: the client starts in milliseconds without the models' environment.
"""

import http.client
import json
import os
import socket
from pathlib import Path
from urllib.parse import quote


class Unreachable(Exception):
    """Nothing answers at the address (the service is not running, or not there)."""


def socket_path():
    if path := os.environ.get("SCRIBE_SOCKET"):
        return Path(path)
    base = os.environ.get("XDG_RUNTIME_DIR")
    if not base:
        raise RuntimeError("XDG_RUNTIME_DIR (or SCRIBE_SOCKET) is needed to place the socket.")
    return Path(base) / "scribe" / "service.sock"


def parse_address(text):
    """`/path`, `unix:/path` → ("unix", path); `host:port`, `http://host:port`, `[::1]:port`
    → ("tcp", (host, port))."""
    text = text.strip()
    if text.startswith("unix:"):
        return "unix", Path(text[5:])
    if text.startswith("/"):
        return "unix", Path(text)
    text = text.removeprefix("http://").rstrip("/")
    host, sep, port = text.rpartition(":")
    if not sep or not port.isdigit():
        raise ValueError(f"not an address (host:port, http://host:port or a socket path): {text}")
    return "tcp", (host.strip("[]") or "127.0.0.1", int(port))


def target():
    """Where the client talks to: `SCRIBE_HOST`, else this machine's socket."""
    if address := os.environ.get("SCRIBE_HOST"):
        return parse_address(address)
    return "unix", socket_path()


def is_local_default():
    """The client talks to this user's own socket: the one it may start a service on."""
    kind, where = target()
    return kind == "unix" and where == socket_path()


def client_token():
    """`SCRIBE_TOKEN`, or the first line of `SCRIBE_TOKEN_FILE`
    (default `~/.config/scribe/token`, if it exists)."""
    if token := os.environ.get("SCRIBE_TOKEN"):
        return token.strip()
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    path = Path(os.environ.get("SCRIBE_TOKEN_FILE") or config / "scribe" / "token")
    if path.is_file() and (text := path.read_text().strip()):
        return text.splitlines()[0].strip()
    return None


def read_tokens(path):
    """The service's tokens file: {token: name}. Refused if others can read it."""
    path = Path(path)
    if path.stat().st_mode & 0o077:
        raise SystemExit(f"{path} is readable by others: chmod 600 it.")
    tokens = {}
    for n, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, token = line.partition(" ")
        token = token.strip()
        if not name or len(token) < 32:
            raise SystemExit(f"{path}:{n}: expected `name token`, with a token of 32+ characters.")
        if name == "local":
            raise SystemExit(f"{path}:{n}: `local` is reserved for the Unix socket.")
        tokens[token] = name
    if not tokens:
        raise SystemExit(f"{path} has no tokens.")
    return tokens


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path, timeout=None):
        super().__init__("localhost", timeout=timeout)
        self.unix_path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        try:
            self.sock.connect(self.unix_path)
        except OSError:
            self.sock.close()
            raise


def describe():
    kind, where = target()
    return str(where) if kind == "unix" else f"{where[0]}:{where[1]}"


def open_request(method, path, body=None, headers=None, timeout=None):
    """Send a request; returns the response (status, headers, a body to read or stream)."""
    kind, where = target()
    if kind == "unix":
        conn = _UnixConnection(where, timeout=timeout)
    else:
        conn = http.client.HTTPConnection(*where, timeout=timeout)
    headers = dict(headers or {})
    if kind == "tcp" and (token := client_token()):
        headers["Authorization"] = f"Bearer {token}"
    if isinstance(body, (dict, list)):
        body = json.dumps(body, ensure_ascii=False).encode()
        headers["Content-Type"] = "application/json"
    try:
        conn.request(method, path, body=body, headers=headers)
        return conn.getresponse()
    except (ConnectionRefusedError, FileNotFoundError, socket.gaierror) as e:
        conn.close()
        raise Unreachable(f"nothing answers at {describe()} ({e.strerror or e})") from None


def call(method, path, body=None, headers=None):
    """One request, one JSON reply: (status, data)."""
    with open_request(method, path, body, headers) as r:
        raw = r.read()
    try:
        data = json.loads(raw) if raw else {}
    except ValueError:
        data = {"error": raw.decode(errors="replace")[:200]}
    return r.status, data


def upload(path, name):
    """Send an audio file; returns its upload id."""
    path = Path(path)
    with path.open("rb") as f:
        status, data = call(
            "PUT",
            f"/v1/uploads?name={quote(name)}",
            body=f,
            headers={"Content-Length": str(path.stat().st_size)},
        )
    if status != 200:
        raise ValueError(data.get("error") or f"HTTP {status}")
    return data["upload"]


# --- the service's side ----------------------------------------------------------------------


def write(f, message):
    """One JSON line to a stream (`follow`)."""
    f.write(json.dumps(message, ensure_ascii=False).encode() + b"\n")
    f.flush()
