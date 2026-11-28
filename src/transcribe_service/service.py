"""Local transcription service: a single queue in front of the GPU. It stores nothing.

It receives jobs over a Unix socket (`protocol.py`), runs them one at a time and returns the
result to whoever asked, who decides where it is kept. The only thing it writes are the
intermediate WAVs, in a temporary directory next to the socket (`$XDG_RUNTIME_DIR`, in
memory) deleted when each job ends. Uncollected results live in memory and expire.

- `transcribe` jobs queued at the same time are processed as one batch, to load each model
  once.
- A running job can be cancelled: it stops at the next step (an audio, a Canary window, an
  LLM block; DiCoW is stopped at once). In a joint batch, the batch only stops when all its
  jobs are cancelled; otherwise the cancelled one's result is discarded.
- After `TRANSCRIBE_UNLOAD_S` (300 s) without work it frees the GPU; after
  `TRANSCRIBE_EXIT_S` (1800 s) without work or pending results, it exits. The client starts
  it when needed (`scripts/service.sh`).

Standard output (the journal, if systemd launches it) only carries progress: file names and
counts, never transcribed text.
"""

import collections
import contextlib
import functools
import os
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

from transcribe_service import core, correction, protocol, render

UNLOAD_S = float(os.environ.get("TRANSCRIBE_UNLOAD_S") or 300)
EXIT_S = float(os.environ.get("TRANSCRIBE_EXIT_S") or 1800)
EXPIRY_S = 3600  # uncollected results
FINAL = ("done", "error", "cancelled")
LANGUAGE_CODE = re.compile(r"^[a-z]{2,3}(-[A-Za-z]{2,4})?$")

log = functools.partial(print, flush=True)


class Cancelled(Exception):  # the running job was cancelled: a state, not a failure
    pass


class Job:
    def __init__(self, type_, params):
        self.id = secrets.token_hex(4)
        self.type, self.params = type_, params
        self.state = "queued"
        self.cancel_requested = False
        self.progress, self.result, self.error = [], None, None
        self.created, self.finished = time.time(), None

    def final(self):
        if self.state == "done":
            return {"state": "done", "result": self.result}
        return {"state": self.state, "error": self.error}


def validate(type_, p):
    """Check just enough to fail early with a clear message."""

    def file(path):
        if not isinstance(path, str) or not os.path.isabs(path) or not os.path.isfile(path):
            raise ValueError(f"not the absolute path of a file: {path!r}")

    if type_ == "transcribe":
        if not p.get("audios"):
            raise ValueError("no audios given")
        for a in p["audios"]:
            file(a)
        if p.get("profile") not in ("meeting", "note"):
            raise ValueError("profile must be meeting or note")
        if p.get("asr") not in ("dicow", "canary"):
            raise ValueError("asr must be dicow or canary")
    elif type_ == "prints":
        file(p.get("audio"))
    elif type_ == "llm":
        if not p.get("files") or not (p.get("correct") or p.get("minutes") or p.get("translate")):
            raise ValueError(
                "missing the files or what to do with them (correct, translate, minutes)"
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
        self.running = []
        self.abort = threading.Event()  # all of the running batch was cancelled
        self.last = time.time()
        # Stage progress comes out of their modules' `print`: forward it to the clients. And
        # between steps they ask whether to go on.
        core.print = correction.print = self.report
        core.check_cancelled = correction.check_cancelled = self.check_cancelled

    # --- what clients ask for ---

    def submit(self, type_, params):
        validate(type_, params)
        job = Job(type_, params)
        with self.cond:
            self.jobs[job.id] = job
            self.queue.append(job)
            self.cond.notify_all()
        log(f"[queue] {job.id} {type_} received")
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

    def listing(self):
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
                for j in self.jobs.values()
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

    def _finish(self, job, state, result=None, error=None):
        job.state, job.result, job.error, job.finished = state, result, error, time.time()
        self.cond.notify_all()

    def _housekeeping(self):
        """With the queue empty: expire results, let go of the GPU and, when due, exit."""
        now = time.time()
        for id_ in [k for k, j in self.jobs.items() if j.finished and now - j.finished > EXPIRY_S]:
            del self.jobs[id_]
        if core.has_resident() and now - self.last > UNLOAD_S:
            core.release_models()
            log("[gpu] models released after being idle")
        if not self.jobs and now - self.last > EXIT_S:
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
                        "audio": a,
                        # a note is a single voice: Canary directly, no diarization or DiCoW
                        "asr": "canary" if j.params["profile"] == "note" else j.params["asr"],
                        "profile": j.params["profile"],
                        "language": j.params.get("language") or "es",
                        "prints": bool(j.params.get("prints")),
                        "ephemeral": bool(j.params.get("ephemeral")),
                    }
                    for j in batch
                    for a in j.params["audios"]
                ]
                done = iter(
                    {**r, "ephemeral": it["ephemeral"]}  # so `collect` knows not to save it
                    for r, it in zip(core.process_batch(items, tmp), items, strict=True)
                )
                return [{"audios": [next(done) for _ in j.params["audios"]]} for j in batch]
            (job,) = batch
            if job.type == "prints":
                p = job.params
                return [
                    {
                        "prints": core.prints_of_audio(
                            p["audio"], p.get("segments"), p.get("speakers"), tmp
                        )
                    }
                ]
            return [self._llm(job.params)]

    def _llm(self, p):
        """Shared glossary → correction → minutes, with a single load of the LLM (Ollama)."""
        core.release_models()  # the LLM needs the whole VRAM
        model, files, lang = p.get("model"), p["files"], p.get("prompt_lang") or "es"
        target = p.get("translate")
        res = {
            "glossary": list(p.get("seed") or []),
            "corrected": {},
            "translated": {},
            "minutes": {},
            # minutes in the translation's language; otherwise in the prompts' one
            "minutes_lang": target or lang,
        }
        try:
            if p.get("correct"):
                res["corrected"], res["glossary"] = correction.correct(
                    {k: f["turns"] for k, f in files.items()},
                    model,
                    res["glossary"],
                    auto=bool(p.get("auto")),
                    lang=lang,
                )
            text = {k: res["corrected"].get(k) or f["turns"] for k, f in files.items()}
            if target:
                res["translated"] = correction.translate(text, target, model, res["glossary"])
                text = res["translated"]
            if p.get("minutes"):
                lines = {
                    k: render.minutes_lines(text[k], f.get("names"), f.get("voices"))
                    for k, f in files.items()
                }
                res["minutes"] = correction.write_minutes(
                    lines, model, res["glossary"], res["minutes_lang"]
                )
        finally:
            correction.unload(model)
        return res


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        service = self.server.service
        reader, out = self.rfile, self.wfile
        try:
            m = protocol.read(reader)
            if m is None:
                return
            op = m.get("op")
            if op == "submit":
                try:
                    job = service.submit(m.get("type"), m.get("params") or {})
                except ValueError as e:
                    protocol.write(out, {"state": "error", "error": str(e)})
                    return
                protocol.write(out, {"id": job.id})
                if m.get("follow"):
                    service.follow(job.id, out)
            elif op == "follow":
                service.follow(m.get("id"), out)
            elif op == "collect":
                protocol.write(out, service.collect(m.get("id")))
            elif op == "queue":
                protocol.write(out, {"jobs": service.listing()})
            elif op == "cancel":
                was = service.cancel(m.get("id"))
                protocol.write(out, {"cancelled": was is not None, "was": was})
            elif op == "stop":
                protocol.write(out, {"ok": True})
                os.kill(os.getpid(), signal.SIGTERM)
            else:
                protocol.write(out, {"state": "error", "error": f"unknown op: {op}"})
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client left: the job goes on and the result waits for `collect`
        except ValueError as e:  # malformed JSON
            with contextlib.suppress(OSError):
                protocol.write(out, {"state": "error", "error": str(e)})


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


def clean_temporaries(folder):
    """Delete leftover job directories (intermediate WAVs) and return how many remain: no
    copies of audio may be left behind, not even if the service dies halfway through a job."""
    for d in folder.glob("job-*"):
        shutil.rmtree(d, ignore_errors=True)
    return len(list(folder.glob("job-*")))


def main():
    os.umask(0o077)  # socket and temporaries, the user's only
    path = protocol.socket_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with socket.socket(socket.AF_UNIX) as s:
            try:
                s.connect(str(path))
            except OSError:
                path.unlink()  # left over from a service that died
            else:
                sys.exit(f"A service is already listening on {path}.")
    models = core.configure_caches()
    clean_temporaries(path.parent)  # audio from a previous service that died halfway
    service = Service(path.parent)
    with Server(str(path), Handler) as server:
        server.service = service
        threading.Thread(target=service.worker, daemon=True).start()

        def stop(*_):
            threading.Thread(target=server.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        log(f"[service] listening on {path} (models in {models})")
        try:
            server.serve_forever()
        finally:
            service.abort.set()
            core.stop_children()  # a DiCoW halfway through would otherwise be orphaned
            with contextlib.suppress(OSError):
                path.unlink()
            left = clean_temporaries(path.parent)
            log(
                "[service] stopped"
                + (f"; WARNING: {left} temporary directories could not be deleted" if left else "")
            )


if __name__ == "__main__":
    main()
