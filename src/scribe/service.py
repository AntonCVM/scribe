"""Local transcription service: a single queue in front of the GPU. It stores nothing.

It receives jobs over HTTP (`protocol.py`: a Unix socket, and optionally TCP for other
machines), runs them one at a time and returns the result to whoever asked, who decides
where it is kept. The only things it writes are the uploaded audio and the intermediate
WAVs, in temporary directories next to the socket (`$XDG_RUNTIME_DIR`, in memory) deleted
when each job ends. Uncollected results live in memory and expire.

- `transcribe` jobs queued at the same time are processed as one batch, to load each model
  once, whoever sent them.
- A running job can be cancelled: it stops at the next step (an audio, a Canary window, an
  LLM block; DiCoW is stopped at once). In a joint batch, the batch only stops when all its
  jobs are cancelled; otherwise the cancelled one's result is discarded.
- After `SCRIBE_UNLOAD_S` (300 s) without work it frees the GPU; after
  `SCRIBE_EXIT_S` (1800 s) without work, pending results or uploads, it exits. The client
  starts it when needed (`scripts/service.sh`), or systemd does (socket activation).

Standard output (the journal, if systemd launches it) only carries progress: file names and
counts, never transcribed text, and no request log (URLs carry file names).
"""

import collections
import contextlib
import functools
import hmac
import http.server
import json
import os
import queue
import re
import secrets
import shutil
import signal
import socket
import socketserver
import sys
import tempfile
import threading
import time
import traceback
from urllib.parse import parse_qs, urlsplit

from scribe import core, correction, protocol

UNLOAD_S = float(os.environ.get("SCRIBE_UNLOAD_S") or 300)
EXIT_S = float(os.environ.get("SCRIBE_EXIT_S") or 1800)
EXPIRY_S = 3600  # uncollected results
UPLOAD_EXPIRY_S = 600  # uploads no job has claimed
MAX_UPLOAD = int(float(os.environ.get("SCRIBE_MAX_UPLOAD_MB") or 4096) * 2**20)
MAX_JSON = 64 * 2**20  # an `llm` job carries whole transcripts
FINAL = ("done", "error", "cancelled")
LANGUAGE_CODE = re.compile(r"^[a-z]{2,3}(-[A-Za-z]{2,4})?$")
# Without a way to Ollama (a sandbox with no network): `llm` jobs are refused, and
# `/v1/health` says so, so that the client runs that stage itself.
NO_LLM = bool(os.environ.get("SCRIBE_NO_LLM"))
# Behind a front, how long after its last job a service with no model loaded starts afresh.
AFRESH_S = 60
JOB_URL = re.compile(r"^/v1/jobs/([0-9a-f]{8})(/events|/collect)?$")

log = functools.partial(print, flush=True)


class Cancelled(Exception):  # the running job was cancelled: a state, not a failure
    pass


class Refused(Exception):
    """A request the service answers with an HTTP error."""

    def __init__(self, status, error):
        super().__init__(error)
        self.status, self.error = status, error


class Job:
    def __init__(self, owner, type_, params):
        self.id = secrets.token_hex(4)
        self.owner, self.type, self.params = owner, type_, params
        self.uploads = []
        self.state = "queued"
        self.cancel_requested = False
        self.progress, self.result, self.error = [], None, None
        self.created, self.finished = time.time(), None

    def final(self):
        if self.state == "done":
            return {"state": "done", "result": self.result}
        return {"state": self.state, "error": self.error}


class Upload:
    def __init__(self, owner, path):
        self.id = path.parent.name.removeprefix("job-up-")
        self.owner, self.path = owner, path
        self.job = None  # the job that uses it
        self.created = time.time()


def safe_name(name):
    """A file name for an uploaded audio: no folders, no hidden files, nothing odd. The name
    shows in the progress (and the journal), and its extension helps ffmpeg."""
    name = re.sub(r"[^\w.\- ]", "_", os.path.basename(name or ""))[-100:]
    rest = name.lstrip(".")
    if not rest:
        return "audio"
    return name if rest == name else f"audio.{rest}"  # ".m4a" → "audio.m4a", never hidden


def validate(type_, p):
    """Check just enough to fail early with a clear message."""

    def upload(u):
        if not isinstance(u, str) or not re.fullmatch(r"[0-9a-f]{8}", u):
            raise ValueError(f"not an upload id: {u!r}")

    if type_ == "transcribe":
        if not p.get("audios") or not isinstance(p["audios"], list):
            raise ValueError("no audios given")
        for a in p["audios"]:  # {upload, ref}
            upload(a.get("upload") if isinstance(a, dict) else a)
        if p.get("profile") not in ("meeting", "note"):
            raise ValueError("profile must be meeting or note")
        if p.get("asr") not in ("dicow", "canary"):
            raise ValueError("asr must be dicow or canary")
        if p.get("language", "auto") != "auto" and not LANGUAGE_CODE.match(str(p["language"])):
            raise ValueError("language must be auto or a code such as es, en or pt-BR")
    elif type_ == "prints":
        upload(p.get("upload"))
    elif type_ == "llm":
        if NO_LLM:
            raise ValueError("this service does not reach an LLM: the client runs that stage")
        if not p.get("files") or not any(
            p.get(k) for k in ("correct", "translate", "minutes", "summary")
        ):
            raise ValueError(
                "missing the files or what to do with them (correct, translate, minutes, summary)"
            )
        if p.get("prompt_lang", "es") not in correction.PROMPTS:
            raise ValueError(f"prompt_lang must be one of {', '.join(correction.PROMPTS)}")
        if p.get("translate") and not LANGUAGE_CODE.match(str(p["translate"])):
            raise ValueError("translate must be a language code such as en, fr or pt-BR")
    else:
        raise ValueError(f"unknown job type: {type_!r}")


class Service:
    def __init__(self, folder):
        self.folder = folder  # next to the socket: temporary files go here
        self.cond = threading.Condition()
        self.jobs, self.queue = {}, collections.deque()
        self.uploads = {}
        self.running = []
        self.abort = threading.Event()  # all of the running batch was cancelled
        self.last = time.time()
        self.asked = False  # to let go of the GPU: whole, as soon as nobody waits for anything
        # Stage progress comes out of their modules' `print`: forward it to the clients. And
        # between steps they ask whether to go on.
        core.print = correction.print = self.report
        core.check_cancelled = correction.check_cancelled = self.check_cancelled

    # --- what clients ask for ---

    def visible(self, owner, id_):
        """The job exists and this caller may see it ("local", the machine's owner, sees all)."""
        with self.cond:
            job = self.jobs.get(id_)
            return job is not None and owner in ("local", job.owner)

    def store_upload(self, owner, name, source, length):
        """Copy an uploaded audio from `source` (the request body) to a temporary file."""
        if length is None:
            raise Refused(411, "Content-Length is needed")
        if length > MAX_UPLOAD:
            raise Refused(413, f"larger than {MAX_UPLOAD // 2**20} MB (SCRIBE_MAX_UPLOAD_MB)")
        folder = self.folder / f"job-up-{secrets.token_hex(4)}"
        folder.mkdir()
        path = folder / safe_name(name)
        try:
            with path.open("wb") as f:
                left = length
                while left:
                    chunk = source.read(min(2**20, left))
                    if not chunk:
                        raise ConnectionResetError("the upload was cut short")
                    f.write(chunk)
                    left -= len(chunk)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        up = Upload(owner, path)
        with self.cond:
            self.uploads[up.id] = up
            self.last = time.time()
        return up.id

    def submit(self, owner, type_, params):
        validate(type_, params)
        job = Job(owner, type_, params)
        if type_ == "transcribe":
            wanted = [a["upload"] for a in params["audios"]]
        else:
            wanted = [params["upload"]] if type_ == "prints" else []
        with self.cond:
            ups = [self.uploads.get(u) for u in wanted]
            if len(set(wanted)) < len(wanted) or any(
                u is None or u.owner != owner or u.job for u in ups
            ):
                raise ValueError("unknown or already used upload")
            for u in ups:
                u.job = job.id
            job.uploads = wanted
            self.jobs[job.id] = job
            self.queue.append(job)
            self.cond.notify_all()
        log(f"[queue] {job.id} {type_} received" + (f" from {owner}" if owner != "local" else ""))
        return job

    def cancel(self, id_):
        """Returns the state the job was in when cancelled ("queued", "running"), or None if
        there is nothing to cancel."""
        with self.cond:
            job = self.jobs.get(id_)
            if job is None or job.state in FINAL:
                return None
            if job.state == "queued":
                self.queue.remove(job)
                self._finish(job, "cancelled", error="cancelled before it started")
                return "queued"
            job.cancel_requested = True
            if all(j.cancel_requested for j in self.running):
                self.abort.set()
        log(f"[queue] {id_}: cancelling")
        return "running"

    def check_cancelled(self):
        if self.abort.is_set():
            raise Cancelled

    def listing(self, owner):
        now = time.time()
        with self.cond:
            return [
                {
                    "id": j.id,
                    "type": j.type,
                    "state": "cancelling"
                    if j.cancel_requested and j.state == "running"
                    else j.state,
                    "seconds": round(now - j.created),
                }
                | ({"owner": j.owner} if owner == "local" and j.owner != "local" else {})
                for j in self.jobs.values()
                if owner in ("local", j.owner)
            ]

    def collect(self, id_):
        with self.cond:
            job = self.jobs.get(id_)
            if job is None:
                return {"state": "unknown", "error": "it does not exist or was already collected"}
            if job.state not in FINAL:
                return {"state": job.state}
            del self.jobs[id_]
            return job.final()

    def follow(self, id_, out):
        """Send progress as it arrives and finally the result (deleted once delivered)."""
        seen = 0
        while True:
            with self.cond:
                job = self.jobs.get(id_)
                if job is None:
                    protocol.write(out, {"state": "unknown", "error": "it does not exist"})
                    return
                while seen >= len(job.progress) and job.state not in FINAL:
                    self.cond.wait()
                lines, seen = job.progress[seen:], len(job.progress)
                finished = job.state in FINAL
            for line in lines:
                protocol.write(out, {"progress": line})
            if finished:
                protocol.write(out, job.final())
                with self.cond:  # only if it arrived: if the client left, it waits for `collect`
                    self.jobs.pop(id_, None)
                return

    # --- the worker: one at a time ---

    def report(self, *args, **_):
        line = " ".join(str(a) for a in args)
        log(line)
        with self.cond:
            for job in self.running:
                job.progress.append(line)
            self.cond.notify_all()

    def _drop_upload(self, id_):
        if up := self.uploads.pop(id_, None):
            shutil.rmtree(up.path.parent, ignore_errors=True)

    def _finish(self, job, state, result=None, error=None):
        job.state, job.result, job.error, job.finished = state, result, error, time.time()
        for u in job.uploads:  # its audio is not kept a moment longer than the job
            self._drop_upload(u)
        self.cond.notify_all()

    def _housekeeping(self):
        """With the queue empty: expire results and unused uploads, let go of the GPU and,
        when due, exit."""
        now = time.time()
        for id_ in [k for k, j in self.jobs.items() if j.finished and now - j.finished > EXPIRY_S]:
            del self.jobs[id_]
        for id_, up in list(self.uploads.items()):
            if up.job is None and now - up.created > UPLOAD_EXPIRY_S:
                self._drop_upload(id_)
        if core.has_resident() and now - self.last > UNLOAD_S:
            core.release_models()
            log("[gpu] models released after being idle")
        if not self.jobs and not self.uploads and now - self.last > EXIT_S:
            log("[service] no work: exiting")
            os.kill(os.getpid(), signal.SIGTERM)

    def worker(self):
        while True:
            with self.cond:
                while not self.queue:
                    self.cond.wait(timeout=20)
                    if not self.queue:
                        self._housekeeping()
                batch = [self.queue.popleft()]
                if batch[0].type == "transcribe":  # everything there is to transcribe, together
                    batch += [j for j in self.queue if j.type == "transcribe"]
                    for job in batch[1:]:
                        self.queue.remove(job)
                for job in batch:
                    job.state = "running"
                self.running = batch
                self.abort.clear()
                self.cond.notify_all()
            try:
                results = self._run(batch)
                with self.cond:
                    for job, r in zip(batch, results, strict=True):
                        if job.cancel_requested:
                            self._finish(job, "cancelled", error="cancelled while running")
                        else:
                            self._finish(job, "done", result=r)
            except Cancelled:
                with self.cond:
                    for job in batch:
                        self._finish(job, "cancelled", error="cancelled while running")
            except Exception as e:  # noqa: BLE001 — a failing job must not bring the service down
                if not isinstance(e, core.CoreError):
                    traceback.print_exc()
                with self.cond:
                    for job in batch:
                        self._finish(job, "error", error=f"{type(e).__name__}: {e}")
            finally:
                with self.cond:
                    self.running = []
                    self.last = time.time()
            log(f"[queue] {', '.join(j.id for j in batch)}: {batch[0].state}")

    def _run(self, batch):
        with tempfile.TemporaryDirectory(dir=self.folder, prefix="job-") as tmp:
            if batch[0].type == "transcribe":
                items = [
                    {
                        "audio": str(self.uploads[a["upload"]].path),
                        "ref": a.get("ref") or self.uploads[a["upload"]].path.name,
                        # a note is a single voice: Canary directly, no diarization or DiCoW
                        "asr": "canary" if j.params["profile"] == "note" else j.params["asr"],
                        "profile": j.params["profile"],
                        "language": j.params.get("language") or "auto",
                        "prints": bool(j.params.get("prints")),
                        "ephemeral": bool(j.params.get("ephemeral")),
                    }
                    for j in batch
                    for a in j.params["audios"]
                ]
                done = iter(
                    # the client's name for the audio, not where the service kept it; and
                    # whether it was ephemeral, so `collect` knows not to save it
                    {**r, "audio": it["ref"], "ephemeral": it["ephemeral"]}
                    for r, it in zip(core.process_batch(items, tmp), items, strict=True)
                )
                return [{"audios": [next(done) for _ in j.params["audios"]]} for j in batch]
            (job,) = batch
            if job.type == "prints":
                p = job.params
                audio = self.uploads[p["upload"]].path
                return [
                    {
                        "prints": core.prints_of_audio(
                            audio, p.get("segments"), p.get("speakers"), tmp
                        )
                    }
                ]
            core.release_models()  # the LLM needs the whole VRAM
            return [correction.run(job.params)]

    def unload(self):
        """Let go of the GPU now, if nothing is running or queued. Returns whether it did."""
        with self.cond:
            if self.running or self.queue:
                return False
            core.release_models()  # under the lock: the worker cannot start a job meanwhile
            self.asked = True
        log("[gpu] models released on request")
        return True

    def spent(self):
        """Nothing here is of use to anyone, but the process still holds the GPU: PyTorch keeps
        almost 1 GB of it for as long as it lives, enough for an LLM not to fit."""
        with self.cond:
            return (
                core.holds_gpu()
                and not core.has_resident()
                and not (self.running or self.queue or self.jobs or self.uploads)
                and (self.asked or time.time() - self.last > AFRESH_S)
            )


class Handler(http.server.BaseHTTPRequestHandler):
    """The HTTP API of `protocol.py`. One request per connection (HTTP/1.0): a streamed reply
    (`follow`) simply ends when the connection closes."""

    protocol_version = "HTTP/1.0"
    server_version = "scribe"
    sys_version = ""

    def log_message(self, *args):
        pass  # no request log: URLs carry file names, and the journal keeps none

    def address_string(self):
        return "client"  # over a Unix socket there is no address

    def reply(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()

    def length(self):
        value = self.headers.get("Content-Length")
        return int(value) if value and value.isdigit() else None

    def identity(self):
        """Who is asking: "local" over the Unix socket, a token's name over TCP; behind a front
        (`SCRIBE_FRONT`), who the front says. Its header is the front's own, never the
        client's; without one, whoever is let past the front."""
        if self.server.front:
            return f"front:{self.headers.get('X-Scribe-Client') or 'direct'}"
        tokens = self.server.tokens
        if tokens is None:
            return "local"
        scheme, _, given = self.headers.get("Authorization", "").partition(" ")
        given = given.strip().encode()
        if scheme.lower() == "bearer" and given:
            for token, name in tokens.items():
                if hmac.compare_digest(token.encode(), given):
                    return name
        raise Refused(401, "a valid token is needed (Authorization: Bearer …)")

    def json_body(self):
        n = self.length() or 0
        if n > MAX_JSON:
            raise Refused(413, "request too large")
        try:
            data = json.loads(self.rfile.read(n) or b"{}")
        except ValueError as e:
            raise Refused(400, f"malformed JSON: {e}") from None
        if not isinstance(data, dict):
            raise Refused(400, "a JSON object was expected")
        return data

    def do_GET(self):
        self.route("GET")

    def do_POST(self):
        self.route("POST")

    def do_PUT(self):
        self.route("PUT")

    def do_DELETE(self):
        self.route("DELETE")

    def route(self, method):
        service = self.server.service
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        try:
            if self.headers.get("Origin") is not None:
                raise Refused(403, "requests from web pages are refused")
            if (method, url.path) == ("GET", "/v1/health"):
                return self.reply(
                    200,
                    {
                        "ok": True,
                        "llm": not NO_LLM,
                        "loaded": core.has_resident(),
                        "gpu": core.holds_gpu(),
                    },
                )
            who = self.identity()
            if (method, url.path) == ("PUT", "/v1/uploads"):
                name = (query.get("name") or ["audio"])[0]
                upload = service.store_upload(who, name, self.rfile, self.length())
                return self.reply(200, {"upload": upload})
            if (method, url.path) == ("POST", "/v1/jobs"):
                m = self.json_body()
                job = service.submit(who, m.get("type"), m.get("params") or {})
                if query.get("follow") != ["1"]:
                    return self.reply(200, {"id": job.id})
                self.stream()
                protocol.write(self.wfile, {"id": job.id})
                return service.follow(job.id, self.wfile)
            if (method, url.path) == ("GET", "/v1/jobs"):
                return self.reply(200, {"jobs": service.listing(who)})
            if (method, url.path) == ("POST", "/v1/unload"):
                self.json_body()
                if not service.unload():
                    raise Refused(409, "a job is running or queued")
                return self.reply(200, {"ok": True})
            if (method, url.path) == ("POST", "/v1/stop"):
                if who != "local":
                    raise Refused(403, "only the machine's owner stops the service")
                self.reply(200, {"ok": True})
                return os.kill(os.getpid(), signal.SIGTERM)
            if m := JOB_URL.match(url.path):
                id_, part = m.groups()
                if not service.visible(who, id_):
                    return self.reply(
                        404, {"state": "unknown", "error": "it does not exist or was collected"}
                    )
                if (method, part) == ("DELETE", None):
                    was = service.cancel(id_)
                    return self.reply(200, {"cancelled": was is not None, "was": was})
                if (method, part) == ("GET", "/events"):
                    self.stream()
                    return service.follow(id_, self.wfile)
                if (method, part) == ("POST", "/collect"):
                    return self.reply(200, service.collect(id_))
            raise Refused(404, f"no such endpoint: {method} {url.path}")
        except Refused as e:
            with contextlib.suppress(OSError):
                self.reply(e.status, {"error": e.error})
        except ValueError as e:
            with contextlib.suppress(OSError):
                self.reply(400, {"error": str(e)})
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client left: a job goes on and its result waits for `collect`


class UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    tokens = None  # the socket's permissions are the access control
    front = False


class TCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True
    front = False

    def __init__(self, *args, **kwargs):
        self.answering, self.lock = 0, threading.Lock()
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        with self.lock:
            self.answering += 1
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self.lock:
                self.answering -= 1


class TCP6Server(TCPServer):
    address_family = socket.AF_INET6


def systemd_sockets():
    """Sockets systemd opened for us (socket activation), or [] if it did not start us."""
    if os.environ.get("LISTEN_PID") != str(os.getpid()):
        return []
    n = int(os.environ.get("LISTEN_FDS") or 0)
    for v in ("LISTEN_PID", "LISTEN_FDS", "LISTEN_FDNAMES"):
        os.environ.pop(v, None)
    return [socket.socket(fileno=3 + i) for i in range(n)]


def adopt(sock, tokens):
    """A server around an already listening socket (from systemd)."""
    if sock.family == socket.AF_UNIX:
        server = UnixServer(sock.getsockname(), Handler, bind_and_activate=False)
    else:
        cls = TCP6Server if sock.family == socket.AF_INET6 else TCPServer
        server = cls(sock.getsockname()[:2], Handler, bind_and_activate=False)
        server.tokens = tokens
    server.socket.close()
    server.socket = sock
    return server


def bind_unix(path):
    if path.exists():
        with socket.socket(socket.AF_UNIX) as s:
            try:
                s.connect(str(path))
            except OSError:
                path.unlink()  # left over from a service that died
            else:
                sys.exit(f"A service is already listening on {path}.")
    return UnixServer(str(path), Handler)


def bind_tcp(address, tokens):
    host, port = address
    server = (TCP6Server if ":" in host else TCPServer)((host, port), Handler)
    server.tokens = tokens
    return server


def start_afresh(server, service):
    """Become a new process, which holds none of the GPU, on the same listening socket: whoever
    connects meanwhile waits in its queue. Returns only if someone came at the last moment."""
    server.shutdown()  # no new connections; those being answered finish
    limit = time.time() + 5
    while server.answering and time.time() < limit:
        time.sleep(0.01)
    if server.answering or not service.spent():
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return
    log("[gpu] starting afresh, to let go of all of it")
    sys.stdout.flush()
    os.set_inheritable(server.fileno(), True)
    os.environ["SCRIBE_FRONT_FD"] = str(server.fileno())
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])


def clean_temporaries(folder):
    """Delete leftover job directories (uploads, intermediate WAVs) and return how many
    remain: no copies of audio may be left behind, not even if the service dies halfway."""
    for d in folder.glob("job-*"):
        shutil.rmtree(d, ignore_errors=True)
    return len(list(folder.glob("job-*")))


def main(listen=()):
    """Serve on this user's Unix socket and on `listen` + `SCRIBE_LISTEN` (TCP, needs
    `SCRIBE_TOKENS`); or on whatever sockets systemd passes (socket activation).

    `SCRIBE_FRONT=host:port` instead: only there, without tokens, for a front that checks who
    each client is and says it in `X-Scribe-Client`. Loopback only: whoever reaches that port
    could claim to be anyone."""
    os.umask(0o077)  # socket and temporaries, the user's only
    path = protocol.socket_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    listen = [*listen, *filter(None, (os.environ.get("SCRIBE_LISTEN") or "").split(","))]
    tokens_file = os.environ.get("SCRIBE_TOKENS")
    tokens = protocol.read_tokens(tokens_file) if tokens_file else None

    def network(where):
        if tokens is None:
            sys.exit(f"Listening on {where} needs tokens: SCRIBE_TOKENS=<file of `name token`>.")
        return tokens

    servers, owned = [], []
    if front := os.environ.get("SCRIBE_FRONT"):
        kind, where = protocol.parse_address(front)
        if kind != "tcp" or where[0] != "127.0.0.1":
            sys.exit(f"SCRIBE_FRONT takes 127.0.0.1:port: {front}")
        if fd := os.environ.pop("SCRIBE_FRONT_FD", None):  # from `start_afresh`
            servers.append(adopt(socket.socket(fileno=int(fd)), None))
        else:
            servers.append(bind_tcp(where, None))
        servers[0].front = True
    elif activated := systemd_sockets():
        for s in activated:
            tcp = s.family != socket.AF_UNIX
            servers.append(adopt(s, network(s.getsockname()) if tcp else None))
    else:
        servers.append(bind_unix(path))
        owned.append(path)
        for address in listen:
            kind, where = protocol.parse_address(address)
            if kind != "tcp":
                sys.exit(f"SCRIBE_LISTEN takes host:port, not a socket path: {address}")
            servers.append(bind_tcp(where, network(f"{where[0]}:{where[1]}")))

    models = core.configure_caches()
    clean_temporaries(path.parent)  # audio from a previous service that died halfway
    service = Service(path.parent)
    # Not an Event: its `set` hangs if a second signal lands inside the first one's, and the
    # stop of a systemd unit sends two when a launcher passes its own on.
    stopping = queue.SimpleQueue()
    for server in servers:
        server.service = service
        threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=service.worker, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: stopping.put(None))
    signal.signal(signal.SIGINT, lambda *_: stopping.put(None))
    where = ", ".join(
        str(s.server_address)
        if s.tokens is None or s.front
        else "{}:{} (tokens)".format(*s.server_address)
        for s in servers
    )
    log(f"[service] listening on {where} (models in {models})")
    try:
        while True:
            with contextlib.suppress(queue.Empty):
                stopping.get(timeout=1 if front else None)
                break
            if service.spent():
                start_afresh(servers[0], service)
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
        service.abort.set()
        core.stop_children()  # a DiCoW halfway through would otherwise be orphaned
        for p in owned:  # systemd's sockets stay: they start the next service
            with contextlib.suppress(OSError):
                p.unlink()
        left = clean_temporaries(path.parent)
        log(
            "[service] stopped"
            + (f"; WARNING: {left} temporary directories could not be deleted" if left else "")
        )


if __name__ == "__main__":
    main()
