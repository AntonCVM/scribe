"""Client of the transcription service: decides where everything is kept.

The service (`service.py`) computes and returns; here the caller's folder conventions are
applied and the files are written:

- `./output/` (or `-o DIR`): `<name>.json`, `.md`, `.corrected.md`, `.<lang>.md`
  (translation), `.minutes.md`, `.summary.md`. With `-o -`, none of it: the result goes to
  stdout.
- `./voices/library.json` (or `--voices`): this project's voices.
- `~/.local/share/scribe/voices/`: voices shared between projects.
- `./glossary.txt`, if present: this project's reviewed glossary.

Standard library only: it starts instantly from any folder and without the models'
environment. Progress goes to stderr; stdout carries only the result (the text with `-o -`,
metadata with `--meta-only`).

The service is this machine's (started on demand) unless `SCRIBE_HOST` names another one
(`host:port`, with a token in `SCRIBE_TOKEN` or `~/.config/scribe/token`). Either way the
audio is uploaded with the job: the service never reads the client's disk.

    scribe note AUDIO…        a voice message: one voice, the text to stdout
    scribe meeting AUDIO…     a conversation: who said what, into ./output
    scribe refine JSON…       LLM stage on saved transcripts: correction, translation,
                                  minutes, summary
    scribe label JSON a=B…    name the speakers of a recording
    scribe voices …           saved voices: list, name, link, promote…
    scribe queue | collect ID | cancel ID
    scribe setup | serve      the service's environments; the service itself
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from scribe import protocol, render, sources, voices

# What starts the service when nothing answers on this machine's socket. Installed, the
# package's wrapper (nix/scribe-service.sh) sets it; from a checkout, the repo's script.
SERVICE = os.environ.get("SCRIBE_SERVICE_CMD") or str(
    Path(__file__).resolve().parents[2] / "scripts" / "service.sh"
)


def note(*args):
    print(*args, file=sys.stderr, flush=True)


# --- talking to the service ------------------------------------------------------------------


def call(method, path, body=None):
    """One request to a service that should be there: (status, data). Not reaching it, or
    being refused the token, ends the command."""
    try:
        status, data = protocol.call(method, path, body)
    except protocol.Unreachable as e:
        raise SystemExit(f"The service is not running: {e}.") from None
    if status == 401:
        raise SystemExit(f"{protocol.describe()}: {data.get('error')}")
    return status, data


def start_service():
    """Launch the service as a transient user unit (logs in the journal); without systemd,
    as a detached process."""
    script = SERVICE
    note("[service] not running: starting it")
    if shutil.which("systemd-run"):
        command = ["systemd-run", "--user", "--unit=scribe", "--collect", "--quiet"]
        for v in ("PATH", "OLLAMA_HOST", "SCRIBE_SOCKET"):
            if os.environ.get(v):
                command.append(f"--setenv={v}={os.environ[v]}")
        # If the unit already exists (it is starting), this fails and it does not matter:
        # we wait for the socket.
        subprocess.run([*command, script], capture_output=True, check=False)
    else:
        subprocess.Popen(
            [script],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def ensure_service(wait=180):
    """Make sure the service answers and takes our token; on this machine's own socket,
    start it if it is not running."""
    try:
        status, data = protocol.call("GET", "/v1/jobs")
    except protocol.Unreachable as e:
        if not protocol.is_local_default() or os.environ.get("SCRIBE_NO_AUTOSTART"):
            raise SystemExit(f"The service is not running: {e}.") from None
        start_service()
        limit = time.time() + wait
        while True:
            try:
                status, data = protocol.call("GET", "/v1/jobs")
                break
            except protocol.Unreachable:
                if time.time() > limit:
                    raise SystemExit(
                        "The service does not start. Check `journalctl --user -u scribe` or "
                        f"run it by hand to see the error: {SERVICE}"
                    ) from None
                time.sleep(0.5)
    if status != 200:
        raise SystemExit(f"{protocol.describe()}: {data.get('error') or f'HTTP {status}'}")


def send_audio(path, ephemeral=False):
    """Upload an audio for a job; returns its upload id. An ephemeral job does not even tell
    the service the file's name."""
    path = Path(path)
    name = f"audio{path.suffix}" if ephemeral else path.name
    try:
        return protocol.upload(path, name)
    except protocol.Unreachable as e:
        raise SystemExit(f"The service is not running: {e}.") from None
    except (ValueError, OSError) as e:
        raise SystemExit(f"The service did not take {path.name}: {e}") from None


def collect(id_):
    return call("POST", f"/v1/jobs/{id_}/collect")[1]


def cancel(id_):
    status, data = call("DELETE", f"/v1/jobs/{id_}")
    return data if status == 200 else {"cancelled": False, "was": None}


def queue():
    return call("GET", "/v1/jobs")[1]["jobs"]


def _final(m, id_):
    if m.get("state") == "done":
        return m["result"]
    raise SystemExit(f"Job {id_} ended as «{m.get('state')}»: {m.get('error')}")


def _next(response):
    """The next JSON line of a streamed reply, or None when the stream ends."""
    while line := response.readline():
        if line.strip():
            return json.loads(line)
    return None


def job(type_, params, wait=True):
    """Submit a job and follow it to its result. With `wait=False`, return its id."""
    ensure_service()
    body = {"type": type_, "params": params}
    if not wait:
        status, data = call("POST", "/v1/jobs", body)
        if status != 200:
            raise SystemExit(f"The service does not accept the job: {data.get('error')}")
        return data["id"]
    try:
        response = protocol.open_request("POST", "/v1/jobs?follow=1", body)
    except protocol.Unreachable as e:
        raise SystemExit(f"The service is not running: {e}.") from None
    with response:
        if response.status != 200:
            error = json.loads(response.read() or b"{}").get("error")
            raise SystemExit(f"The service does not accept the job: {error}")
        id_ = _next(response)["id"]
        cancelling = False
        while True:
            try:
                while (m := _next(response)) is not None:
                    if "progress" in m:
                        note(m["progress"])
                    elif m.get("state") == "cancelled":
                        raise SystemExit("Cancelled.")
                    else:
                        return _final(m, id_)
                break
            except KeyboardInterrupt:
                if cancelling:  # a second Ctrl-C: stop waiting, the service finishes cancelling
                    raise SystemExit(f"Job {id_} is being cancelled in the service.") from None
                r = cancel(id_)
                if not r.get("cancelled"):
                    raise SystemExit(f"Job {id_} had already finished.") from None
                if r.get("was") == "queued":
                    raise SystemExit("Cancelled.") from None
                note(f"[cancel] {id_}: it stops at its next step (Ctrl-C again to not wait)")
                cancelling = True
    raise SystemExit(f"The connection to the service was lost (job {id_}).")


# --- voice libraries -------------------------------------------------------------------------


class Libraries:
    def __init__(self, folder=None):
        self.local_path, self.shared_path = voices.local_path(folder), voices.shared_path()
        self.changed = False
        try:
            self.local, self.shared = voices.load(self.local_path), voices.load(self.shared_path)
        except voices.VoiceError as e:
            raise SystemExit(str(e)) from None

    def save(self, local=True, shared=False):
        if local:
            voices.save(self.local_path, self.local)
        if shared:
            voices.save(self.shared_path, self.shared)

    def has_someone_to_compare(self):
        return bool(self.local.get("auto") or voices.candidates(self.local, self.shared))

    def name(self, vid):
        return voices.name_of(self.local, self.shared, vid) if vid in self.local["voices"] else None


# --- files of a recording --------------------------------------------------------------------


def save_json(j, d):
    j.write_text(json.dumps(d, ensure_ascii=False, indent=1))


def _labels(d):
    return render.labels(d.get("corrected_turns") or d["turns"], d.get("names"), d.get("voices"))


def write_markdowns(j, d):
    """Regenerate a transcript's .md files from its JSON (e.g. after naming speakers)."""
    names, ids = d.get("names"), d.get("voices")
    j.with_suffix(".md").write_text(render.to_markdown(j.stem, d["turns"], names, ids))
    if "corrected_turns" in d:
        j.with_name(f"{j.stem}.corrected.md").write_text(
            render.to_markdown(j.stem, d["corrected_turns"], names, ids)
        )
    for lang, turns in d.get("translations", {}).items():
        j.with_name(f"{j.stem}.{lang}.md").write_text(render.to_markdown(j.stem, turns, names, ids))


SYNTHESES = ("minutes", "summary")  # what the LLM writes from a transcript: <name>.<kind>.md


def relabel_syntheses(j, d, before):
    """Replace the old labels in the minutes and the summary ("Speaker 2", "voice_a3f9c1")
    with the new ones."""
    after = _labels(d)
    for kind in SYNTHESES:
        f = j.with_name(f"{j.stem}.{kind}.md")
        if not f.exists():
            continue
        text = f.read_text()
        for h, old in before.items():
            if after.get(h, old) != old:
                text = re.sub(rf"\b{re.escape(old)}\b", after[h], text)
        f.write_text(text)


def propagate(libs, mapping, sources, skip=None):
    """Carry a voice change (`mapping`: {old id: new id}) or a new name to the recordings
    where that voice appears: update their JSON and regenerate their .md and minutes.
    Returns how many were touched."""
    touched = 0
    for f in sources:
        j = Path(f)
        if j == skip or j.suffix != ".json" or not j.is_file():
            continue
        d = json.loads(j.read_text())
        before, changed = _labels(d), False
        for h, vid in list(d.get("voices", {}).items()):
            if vid in mapping:
                d["voices"][h] = mapping[vid]
                if name := libs.name(mapping[vid]):
                    d.setdefault("names", {})[h] = name
                changed = True
        if changed:
            save_json(j, d)
            write_markdowns(j, d)
            relabel_syntheses(j, d, before)
            touched += 1
    return touched


def save_transcript(r, out, libs, attendees, quiet):
    """Write the JSON and .md of a transcribed audio and recognise its voices."""
    stem = r.get("stem") or Path(r["audio"]).stem
    j = out / f"{stem}.json"
    d = {
        "audio": r["audio"],
        "asr": r["asr"],
        "profile": r["profile"],
        "language": r["language"],
        "duration": r["duration"],
        "segments": r["segments"],
        "names": {},
        "voices": {},
        "voice_scores": {},
        "attendees": attendees,
        "words": r["words"],
        "turns": r["turns"],
    }
    if r["prints"]:
        rec = voices.recognize(libs.local, libs.shared, r["prints"], str(j))
        d.update(names=rec["names"], voices=rec["voices"], voice_scores=rec["scores"])
        libs.changed |= rec["changed"]
        if libs.local.get("auto") and attendees:
            libs.local.setdefault("attendees", {})[str(j)] = attendees
            libs.changed = True
        if not quiet:
            for h in sorted(r["prints"]):
                who = rec["names"].get(h) or rec["voices"].get(h)
                best = next(iter(rec["scores"].get(h, {}).items()), None)
                if who:
                    detail = f" ({best[1]:.2f})" if best and best[0] == who else " (new)"
                    note(f"[voices] {stem}: {h} → {who}{detail}")
                else:
                    near = f" (closest: {best[0]} {best[1]:.2f})" if best else ""
                    note(f"[voices] {stem}: {h} not recognised{near}")
    save_json(j, d)
    write_markdowns(j, d)
    return j, d


def metadata(j, d):
    """What can be told about a transcript without showing its content."""
    speakers = {t["speaker"] for t in d["turns"]}
    return {
        "audio": d["audio"],
        "json": str(j),
        "md": str(j.with_suffix(".md")),
        "duration_s": d.get("duration"),
        "speakers": len(speakers),
        "named": sum(bool(d.get("names", {}).get(h)) for h in speakers),
        "turns": len(d["turns"]),
        "words": sum(len(t["text"].split()) for t in d["turns"]),
    }


# --- LLM stage -------------------------------------------------------------------------------


def llm_job(params):
    """Run the LLM stage in the service or, if it does not reach Ollama, here."""
    ensure_service()
    if protocol.call("GET", "/v1/health")[1].get("llm", True):
        return job("llm", params)
    from scribe import correction

    # The LLM needs the whole VRAM; if the service is busy, both share it as they can.
    if call("POST", "/v1/unload", {})[0] == 200:
        limit = time.time() + 10
        while protocol.call("GET", "/v1/health")[1].get("gpu") and time.time() < limit:
            time.sleep(0.2)
    correction.print = note
    return correction.run(params)


def llm_stage(stems, docs, args, ephemeral=False):
    """Shared glossary → correction → translation → minutes and summary for a batch of
    transcripts, as `args` asks, in a single job (one LLM load). `docs` (dicts shaped like a
    saved JSON) get `corrected_turns`, `glossary` and `translations` in place; translation,
    minutes and summary start from the correction if there is one. Returns (the proposed
    glossary, or None if a reviewed one was used; per doc, {"minutes"|"summary": Markdown
    without its title} plus "lang", the language they are written in). `ephemeral`: the
    service is not told the names (it logs its progress per file)."""
    correct = args.correct
    target = args.translate
    seed = [s.strip() for s in (args.glossary or "").split(",") if s.strip()]
    reviewed = args.glossary_file
    if reviewed is None and Path("glossary.txt").is_file():
        reviewed = Path("glossary.txt")
        note("[glossary] using ./glossary.txt (reviewed), no automatic extraction")
    if reviewed:  # reviewed glossary: used as is
        seed += [s.strip() for s in reviewed.read_text().splitlines() if s.strip()]
    if not correct and not reviewed:  # the rest: the earlier correction's glossary
        for d in docs:
            seed += d.get("glossary") or []
        seed = list(dict.fromkeys(seed))
    # Prompts: the given language; otherwise Spanish for Spanish audio and the
    # language-neutral English ones for anything else.
    languages = {d.get("language") or "es" for d in docs}
    prompt_lang = args.prompt_lang or ("es" if languages == {"es"} else "en")
    repeated = len(set(stems)) < len(stems)
    keys = [
        f"audio-{i + 1}" if ephemeral else f"{i}-{s}" if repeated else s
        for i, s in enumerate(stems)
    ]
    res = llm_job(
        {
            "files": {
                k: {
                    "turns": d["turns"] if correct else d.get("corrected_turns") or d["turns"],
                    "names": d.get("names"),
                    "voices": d.get("voices"),
                }
                for k, d in zip(keys, docs, strict=True)
            },
            "seed": seed,
            "auto": not reviewed,
            "correct": correct,
            "translate": target,
            "minutes": args.minutes,
            "summary": args.summary,
            "model": args.llm,
            "prompt_lang": prompt_lang,
        },
    )
    lang = res.get("minutes_lang") or "en"
    written = []
    for k, d in zip(keys, docs, strict=True):
        if correct:
            d["corrected_turns"] = res["corrected"][k]
            d["glossary"] = res["glossary"]
        if target:
            d.setdefault("translations", {})[target] = res["translated"][k]
        w = {kind: t for kind in SYNTHESES if (t := (res.get(kind) or {}).get(k))}
        written.append({"lang": lang, **w})
    return (res["glossary"] if correct and not reviewed else None), written


def titled(kind, stem, w):
    """The minutes or the summary of `w` (from `llm_stage`) as a Markdown document."""
    title = render.minutes_title if kind == "minutes" else render.summary_title
    return f"{title(stem, w['lang'])}\n\n{w[kind].strip()}\n"


def refine_files(jsons, args):
    """The LLM stage on saved transcripts: `<name>.corrected.md`, `<name>.<lang>.md`,
    `<name>.minutes.md`, `<name>.summary.md`, and the proposed glossary next to them."""
    data = [json.loads(j.read_text()) for j in jsons]
    proposal, written = llm_stage([j.stem for j in jsons], data, args)
    for j, d, w in zip(jsons, data, written, strict=True):
        save_json(j, d)
        write_markdowns(j, d)
        if args.correct:
            note(f"[ok] {j.with_name(f'{j.stem}.corrected.md')}")
        if args.translate:
            note(f"[ok] {j.with_name(f'{j.stem}.{args.translate}.md')}")
        for kind in SYNTHESES:
            if kind in w:
                md = j.with_name(f"{j.stem}.{kind}.md")
                md.write_text(titled(kind, j.stem, w))
                note(f"[ok] {md}")
    if proposal is not None:  # a proposal to review by hand and leave as ./glossary.txt
        g = jsons[0].with_name("glossary.txt")
        g.write_text("\n".join(proposal) + "\n")
        note(f"[ok] {g}")


def llm_options(ap):
    ap.add_argument(
        "-c", "--correct", action="store_true", help="correct the transcript with the local LLM"
    )
    ap.add_argument(
        "-t",
        "--translate",
        metavar="LANG",
        type=language_code,
        help="translate the transcript into LANG (en, fr, pt-BR…; with -o DIR, <name>.LANG.md); "
        "the minutes and the summary are then written in LANG",
    )
    ap.add_argument(
        "-m",
        "--minutes",
        action="store_true",
        help="minutes of a meeting (local LLM): participants, summary, topics, decisions, "
        "tasks, figures, open questions",
    )
    ap.add_argument(
        "-s",
        "--summary",
        action="store_true",
        help="summarise it in a few lines of prose (local LLM): for a voice message, a talk, a "
        "video",
    )
    ap.add_argument("--llm", help="Ollama model for the LLM stage (default: qwen3.8 q6)")
    ap.add_argument(
        "-g",
        "--glossary",
        help="glossary seed: names and terms separated by commas (the LLM adds more)",
    )
    ap.add_argument(
        "--glossary-file",
        type=Path,
        help="reviewed glossary, one term per line: only that one is used, no automatic "
        "extraction (default: ./glossary.txt if it exists)",
    )
    ap.add_argument(
        "--prompt-lang",
        choices=["es", "en"],
        help="language of the LLM prompts: es (tuned for Spanish) or en (language-neutral, "
        "minutes and summary in English). Default: es for Spanish audio, en otherwise",
    )


def language_code(value):
    if not re.fullmatch(r"[a-z]{2,3}(-[A-Za-z]{2,4})?", value):
        raise argparse.ArgumentTypeError(f"not a language code (en, fr, pt-BR…): {value!r}")
    return value


def audio_language(value):
    return value if value == "auto" else language_code(value)


# --- scribe note / meeting -------------------------------------------------------------------

STDIN = "-"


def stage_stdin(workdir):
    """Copy standard input to a file in the private `workdir` (an upload needs its length
    first)."""
    if sys.stdin.isatty():
        raise SystemExit("`-` reads the audio from standard input, and nothing is piped in.")
    path = workdir / "stdin"
    with path.open("wb") as f:
        shutil.copyfileobj(sys.stdin.buffer, f)
    return path


def prepare(a, workdir, args, stdout):
    """One input (a file, `-` or a link) ready to go: {path to upload, ref, display, stem,
    result}. `result` is already the transcript when `--captions` found some (then nothing
    is uploaded). `ref`: how the result names the audio. A saved transcript remembers where
    its audio is (to name voices later: the file, or the link); one to stdout tells the
    service no name at all. `display` and `stem` stay on this side."""
    info = None
    if a == STDIN:
        path, display, stem = stage_stdin(workdir), "stdin", "stdin"
        ref = "audio" if stdout else "stdin"
    elif sources.is_url(a):
        info, info_path = sources.probe(a, workdir)
        display = stem = sources.stem_of(info)
        note(f"[link] {display}")
        path, ref = None, a
    else:
        path, display, stem = Path(a), Path(a).name, Path(a).stem
        ref = str(path.resolve())
    found = None
    if args.captions:
        if info is not None:
            found = sources.site_captions(info, info_path, args.language, workdir)
        else:
            found = sources.file_captions(path, args.language)
        if not found:
            note(f"[captions] {display}: none in the audio's language, transcribing it")
    if found:
        text, lang, kind = found
        r = sources.result(text, lang, kind, "audio" if stdout else ref, args.profile,
                           (info or {}).get("duration"))  # fmt: skip
        if r:
            words = sum(len(t["text"].split()) for t in r["turns"])
            note(f"[captions] {display}: {kind}, {lang}, {words} words")
            return {"path": None, "ref": ref, "display": display, "stem": stem, "result": r}
        note(f"[captions] {display}: empty, transcribing it")
    if path is None:
        path = sources.download_audio(info_path, workdir)
    if stdout:
        ref = "audio" if a == STDIN else f"audio{path.suffix}"
    return {"path": path, "ref": ref, "display": display, "stem": stem, "result": None}


def plain_doc(r, names=None, voices_=None):
    """A transcription result shaped like a saved JSON, kept only in memory."""
    return {
        "audio": r["audio"],
        "asr": r["asr"],
        "profile": r["profile"],
        "language": r["language"],
        "duration": r["duration"],
        "segments": r["segments"],
        "names": names or {},
        "voices": voices_ or {},
        "words": r["words"],
        "turns": r["turns"],
    }


def render_doc(stem, d, w, fmt, target):
    """The most finished thing there is for one recording: the summary and/or the minutes
    (`w`, from `llm_stage`), else the translation, else the correction, else the transcript."""
    w = w or {}
    if fmt == "json":
        return json.dumps({**d, **{k: w[k] for k in SYNTHESES if k in w}}, ensure_ascii=False)
    if syntheses := [k for k in SYNTHESES[::-1] if k in w]:  # the summary first
        # plain text: a summary on its own needs no title
        if fmt == "text" and syntheses == ["summary"]:
            return w["summary"].strip()
        return "\n\n".join(titled(k, stem, w).rstrip("\n") for k in syntheses)
    turns = (d.get("translations") or {}).get(target) or d.get("corrected_turns") or d["turns"]
    if fmt == "md":
        return render.to_markdown(stem, turns, d["names"], d["voices"]).rstrip("\n")
    if d["profile"] == "note" or len({t["speaker"] for t in turns}) < 2:
        return render.plain_text(turns)
    lab = render.labels(turns, d["names"], d["voices"])
    return "\n".join(f"{lab[t['speaker']]}: {t['text']}" for t in turns)


def to_stdout(results, display, args, libs, read_only, llm):
    """`-o -`: everything to standard output, nothing written and no voice saved."""
    fmt = args.format or ("text" if results[0].get("profile") == "note" else "md")
    stems, docs, failures = [], [], 0
    for r, shown in zip(results, display, strict=True):
        if "error" in r:
            note(f"[error] {shown}: {r['error']}")
            failures += 1
            continue
        names = {}
        if r["prints"]:  # known voices put names, read-only
            names = voices.recognize(read_only, libs.shared, r["prints"], "")["names"]
        stems.append(Path(shown).stem)
        docs.append(plain_doc({**r, "audio": shown}, names))
    written = [None] * len(docs)
    if docs and llm:
        _, written = llm_stage(stems, docs, args, ephemeral=True)
    many = len(docs) > 1
    for i, (s, d, w) in enumerate(zip(stems, docs, written, strict=True)):
        text = render_doc(s, d, w, fmt, args.translate)
        if fmt == "text" and many:
            text = f"==> {s} <==\n{text}"
        print(("\n" if i and fmt != "json" else "") + text, flush=True)
    return failures


def to_files(results, out, args, libs, llm):
    """The usual: `<out>/<name>.json` and `.md` (+ the LLM stage), voices recognised and,
    where it is on, saved."""
    attendees = [s.strip() for s in (getattr(args, "attendees", None) or "").split(",")]
    attendees = [a for a in attendees if a]
    jsons, metas, failures = [], [], 0
    for r in results:
        if "error" in r:
            note(f"[error] {r['audio']}: {r['error']}")
            failures += 1
            continue
        out.mkdir(parents=True, exist_ok=True)
        j, d = save_transcript(r, out, libs, attendees, quiet=args.meta_only)
        jsons.append(j)
        metas.append(metadata(j, d))
        note(f"[ok] {j.with_suffix('.md')}")
    if libs.changed:
        if expired := voices.purge(libs.local):
            note(f"[voices] {expired} unnamed voices expired and deleted")
        libs.save()
    if jsons and llm:
        refine_files(jsons, args)
    if args.meta_only:
        print(json.dumps({"files": metas, "failed": failures}, ensure_ascii=False, indent=1))
    return failures


def check_output_options(ap, args, stdout):
    if stdout and args.meta_only:
        ap.error("--meta-only prints the metadata of written files: with -o -, use --format json")
    if not stdout and args.format:
        ap.error("--format is for -o - (the files are always .json and .md)")


def cmd_transcribe(ap, args):
    out = args.out or (STDIN if args.profile == "note" else "output")
    stdout = out == STDIN
    check_output_options(ap, args, stdout)
    llm = args.correct or args.minutes or args.summary or args.translate
    if args.no_wait and llm:
        ap.error("--no-wait does not chain the LLM stage: use `scribe refine` afterwards")
    if args.no_wait and args.captions:
        ap.error("--captions does not go through the queue: drop --no-wait")
    if args.audios.count(STDIN) > 1:
        ap.error("only one audio can come from standard input")
    for a in args.audios:
        if a != STDIN and not sources.is_url(a) and not Path(a).is_file():
            ap.error(f"the audio does not exist: {a}")

    libs = Libraries(args.voices)
    # Without saving, known voices are still recognised (read-only) to put names.
    read_only = {**libs.local, "auto": False}
    if args.no_voices:
        prints = False
    elif stdout:  # names only show where there are several speakers
        prints = args.profile == "meeting" and bool(voices.candidates(read_only, libs.shared))
    else:
        prints = libs.has_someone_to_compare()

    # Downloads and standard input wait in a private folder until they are uploaded.
    with tempfile.TemporaryDirectory(prefix="scribe-", dir=os.environ.get("XDG_RUNTIME_DIR")) as w:
        inputs = []
        for k, a in enumerate(args.audios):
            (workdir := Path(w) / str(k)).mkdir()
            inputs.append(prepare(a, workdir, args, stdout))
        audios = []
        if pending := [i for i in inputs if i["result"] is None]:
            ensure_service()
            for i in pending:
                audios.append({"upload": send_audio(i["path"], ephemeral=stdout), "ref": i["ref"]})
    params = {
        "audios": audios,
        "profile": args.profile,
        "asr": getattr(args, "asr", None) or "canary",
        "language": args.language,
        "prints": prints,
        "ephemeral": stdout,
    }
    if args.no_wait:
        print(job("transcribe", params, wait=False))
        return
    transcribed = iter(job("transcribe", params)["audios"] if audios else [])
    results = []
    for i in inputs:
        r = i["result"] or next(transcribed)
        results.append({**r, "stem": i["stem"]})
    if stdout:
        display = [i["display"] for i in inputs]
        failures = to_stdout(results, display, args, libs, read_only, llm)
    else:
        failures = to_files(results, Path(out).resolve(), args, libs, llm)
    if failures:
        sys.exit(1)


def cmd_collect(ap, args):
    m = collect(args.id)
    if m.get("state") in ("queued", "running"):
        raise SystemExit(f"Job {args.id} is still {m['state']}.")
    results = _final(m, args.id)["audios"]
    # How the job was submitted decides: one sent to stdout stays without files.
    ephemeral = any(r.get("ephemeral") for r in results)
    if ephemeral and args.out not in (None, STDIN):  # collected already: do not lose it
        note(f"[collect] {args.id} was sent with -o -: to stdout, not to {args.out}")
        args.out = STDIN
    out = args.out or (STDIN if ephemeral else "output")
    stdout = out == STDIN
    check_output_options(ap, args, stdout)
    args.correct = args.minutes = args.summary = args.translate = None
    libs = Libraries(args.voices)
    if stdout:
        read_only = {**libs.local, "auto": False}
        display = [r.get("audio") or "audio" for r in results]
        failures = to_stdout(results, display, args, libs, read_only, llm=False)
    else:
        failures = to_files(results, Path(out).resolve(), args, libs, llm=False)
    if failures:
        sys.exit(1)


def cmd_refine(ap, args):
    if not (args.correct or args.minutes or args.summary or args.translate):
        ap.error(
            "nothing to do: pass -c/--correct, -t/--translate LANG, -m/--minutes and/or "
            "-s/--summary"
        )
    for j in args.jsons:
        if not j.is_file():
            ap.error(f"the transcript does not exist: {j}")
    refine_files(args.jsons, args)


def cmd_cancel(ap, args):
    r = cancel(args.id)
    if not r.get("cancelled"):
        raise SystemExit(f"Nothing to cancel: {args.id} does not exist or has already finished.")
    if r.get("was") == "running":
        print(f"{args.id}: cancelling, it stops at its next step.")
    else:
        print(f"{args.id}: cancelled.")


def cmd_queue(ap, args):
    try:
        protocol.call("GET", "/v1/health")
    except protocol.Unreachable:
        if protocol.is_local_default():
            print("The service is not running (it starts by itself with the first job).")
            return
        raise SystemExit(f"Nothing answers at {protocol.describe()}.") from None
    jobs = queue()
    if not jobs:
        print("No jobs.")
    for j in jobs:
        who = f"  ({j['owner']})" if j.get("owner") else ""
        print(f"{j['id']}  {j['type']:<12} {j['state']:<10} {j['seconds']} s{who}")


def cmd_setup(ap, args):
    if not os.environ.get("SCRIBE_SERVICE_CMD"):
        raise SystemExit(
            "From a checkout the environments are the repo's: `uv sync --frozen` (DiCoW's "
            "syncs itself on first use)."
        )
    # The packaged wrapper: syncs both environments from the locks and exits.
    os.execv(SERVICE, [SERVICE, "--setup"])


def cmd_serve(ap, args):
    from scribe import service

    try:
        service.main(args.listen)
    except ValueError as e:
        ap.error(str(e))


# --- scribe label ----------------------------------------------------------------------------


def _prints_from_service(audio, segments, speakers):
    ensure_service()
    return job(
        "prints",
        {"upload": send_audio(audio), "segments": segments, "speakers": speakers},
    )["prints"]


def cmd_label(ap, args):
    j = args.json.resolve()
    d = json.loads(j.read_text())
    assignments = dict(a.split("=", 1) for a in args.assignments)
    known = {s["speaker"] for s in d["segments"]} | {t["speaker"] for t in d["turns"]}
    if unknown := set(assignments) - known:
        raise SystemExit(f"Not in the recording: {', '.join(sorted(unknown))}")
    before = _labels(d)
    d.setdefault("names", {}).update(assignments)
    d.setdefault("voices", {})

    if not args.no_voices:
        libs = Libraries(args.voices)
        mapping, sources = {}, set()
        # Whoever has no saved voice yet (library without automatic saving, or an expired
        # voice) needs a print, and that means going back to the audio.
        voiceless = [h for h in assignments if d["voices"].get(h) not in libs.local["voices"]]
        new = {}
        if voiceless:
            audio = args.audio or Path(d.get("audio", ""))
            if not audio.is_file():
                raise SystemExit("The original audio is not there: pass it with --audio.")
            new = _prints_from_service(audio, d["segments"] or None, voiceless)
        try:
            for h, name in assignments.items():
                vid = d["voices"].get(h)
                if vid in libs.local["voices"]:
                    sources |= set(voices.sources_of(libs.local, libs.shared, vid))
                    final, shared = voices.name_voice(
                        libs.local, libs.shared, vid, name, args.force
                    )
                    mapping[vid] = final
                    if shared:
                        note(
                            f"[voices] there is a shared voice «{name}»: if it is the same "
                            f"person, `scribe voices link {final} {name}`"
                        )
                elif h in new:
                    final = voices.enroll(
                        libs.local, libs.shared, name, new[h], str(j), h, args.force
                    )
                else:
                    note(f"[voices] {h} has no stretch without overlap: {name}'s voice not saved")
                    continue
                d["voices"][h] = final
                note(f"[voices] {h} → {name} ({final})")
        except voices.VoiceError as e:
            raise SystemExit(f"{e}\nNothing was changed.") from None
        libs.save()
        if others := propagate(libs, mapping, sources, skip=j):
            note(f"[voices] name also applied in {others} earlier recordings")

    save_json(j, d)
    write_markdowns(j, d)
    relabel_syntheses(j, d, before)
    note(f"[ok] names applied in {j.stem}")


# --- scribe voices ---------------------------------------------------------------------------


def _table(rows):
    if not rows:
        print("No voices saved.")
        return
    for r in rows:
        pending = f"  {r['pending']} to confirm" if r["pending"] else ""
        print(
            f"{r['scope']:<8} {r['id']:<13} {r['name'] or '(unnamed)':<22} "
            f"{r['recordings']:>3} rec. {r['seconds']:>5} s  last: {r['last']}"
            f"{pending}  {r['notes']}".rstrip()
        )


def _suggestions(libs):
    def who(vid, shared=False):
        name = libs.shared["voices"][vid].get("name") if shared else libs.name(vid)
        return f"{name} ({vid})" if name else vid

    items = voices.suggest(libs.local, libs.shared)
    if not items:
        print("No suggestions.")
    for s in items:
        v = who(s["voice"])
        if s["type"] == "link":
            print(f"link     {v} ≈ shared {who(s['with'], True)}  {s['sim']:.2f}  {s['grade']}")
        elif s["type"] == "merge":
            print(f"merge    {v} ≈ {who(s['with'])}  {s['sim']:.2f}  {s['grade']}")
        elif s["type"] == "confirm":
            print(f"confirm  {v}: {s['n']} observations recognised with a borderline match")
        elif s["type"] == "review":
            print(
                f"review   {v}: {Path(s['source']).stem} looks little like the rest "
                f"({s['sim']:.2f})"
            )
        else:
            print(f"promote  {v}: appears in {s['n']} recordings — a shared voice?")


def _candidates(libs, vid, shared_only):
    """`name<TAB>description` lines for completion, most likely first."""
    seen, lines = set(), []
    for name, sim, scope, _ in voices.similar(libs.local, libs.shared, vid):
        if sim < voices.setting(libs.local, "suggest_threshold"):
            break  # ordered by similarity: the rest are no longer candidates
        if name not in seen and (scope == "shared" or not shared_only):
            seen.add(name)
            lines.append(f"{name}\t{sim:.2f} · {scope}")
    if not shared_only:
        taken = {libs.name(v) for v in libs.local["voices"] if v != vid}
        for name, score, present, of in voices.attendee_contrast(
            voices.sources_of(libs.local, libs.shared, vid), libs.local.get("attendees", {})
        ):
            if name not in seen and name not in taken and score > 0:
                seen.add(name)
                lines.append(f"{name}\tattendee in {present} of {of}")
    return lines


def cmd_voices(ap, args):
    libs = Libraries(args.voices)
    local, shared, force = libs.local, libs.shared, args.force
    try:
        if args.action in (None, "list"):
            _table(voices.listing(local, shared))
            if local.get("auto"):
                print("Automatic saving: on in this project.")
        elif args.action == "suggest":
            _suggestions(libs)
        elif args.action == "_voices":
            for r in voices.listing(local, shared):
                if r["scope"] == "project":
                    print(f"{r['id']}\t{r['name'] or 'unnamed'} · {r['recordings']} rec.")
        elif args.action == "_candidates":
            print("\n".join(_candidates(libs, voices.find(local, args.voice), args.shared)))
        elif args.action == "auto":
            local["auto"] = args.value == "on"
            libs.save()
            if local["auto"]:
                print(
                    f"On in {libs.local_path.parent}: the voice print of everyone who speaks in "
                    "the recordings you process here will be saved, named or not.\n"
                    "It is biometric data: turn it on only where everyone has consented."
                )
            else:
                print("Off. Voices already saved stay (`delete` to remove them).")
        elif args.action == "name":
            vid = voices.find(local, args.voice)
            sources = voices.sources_of(local, shared, vid)
            final, same = voices.name_voice(local, shared, vid, args.name, force)
            libs.save()
            n = propagate(libs, {vid: final}, sources)
            print(f"{vid} → {args.name}" + (f" (merged into {final})" if final != vid else ""))
            print(f"Name applied in {n} recordings.")
            if same:
                print(
                    f"There is a shared voice «{args.name}»: if it is the same person, "
                    f"`scribe voices link {final} {args.name}`."
                )
        elif args.action == "merge":
            a, b = voices.find(local, args.voice), voices.find(local, args.other)
            sources = voices.sources_of(local, shared, b)
            voices.merge(local, shared, a, b, force)
            libs.save()
            print(f"{b} merged into {a}; {propagate(libs, {b: a}, sources)} recordings updated.")
        elif args.action in ("link", "promote"):
            vid = voices.find(local, args.voice)
            sources = voices.sources_of(local, shared, vid)
            if args.action == "link":
                cid = voices.link(local, shared, vid, voices.find(shared, args.shared), force)
            else:
                cid = voices.promote(local, shared, vid, force)
            libs.save(shared=True)
            n = propagate(libs, {vid: vid}, sources)
            print(f"{vid} → shared {shared['voices'][cid]['name']} ({cid}); {n} recordings.")
        elif args.action == "confirm":
            vid = voices.find(local, args.voice)
            done, outliers = voices.confirm(local, shared, vid, force)
            libs.save()
            print(f"{done} observations confirmed.")
            for source, h, s in outliers:
                print(
                    f"Not confirmed, looks little alike ({s:.2f}): {Path(source).stem}/{h} (--force)"
                )
        elif args.action == "delete":
            where = shared if args.shared else local
            vid = voices.find(where, args.voice)
            voices.delete(where, vid)
            libs.save(local=not args.shared, shared=args.shared)
            print(f"{vid} deleted. Transcripts already written do not change.")
        elif args.action == "always":
            cid = voices.find(shared, args.shared)
            shared["voices"][cid]["always"] = args.value == "on"
            libs.save(local=False, shared=True)
            print(f"{cid}: always consulted = {args.value}")
        elif args.action == "enroll":
            if not args.audio.is_file():
                raise SystemExit(f"the audio does not exist: {args.audio}")
            voice_print = _prints_from_service(args.audio, None, None).get("speaker_0")
            if not voice_print:
                raise SystemExit("No print could be extracted from that audio (too short?).")
            source = str(args.audio.resolve())
            vid = voices.enroll(local, shared, args.name, voice_print, source, "speaker_0", force)
            if args.shared:
                voices.promote(local, shared, vid, force)
            libs.save(shared=args.shared)
            print(f"{args.name} ({vid}): {voice_print['sec']:.0f} s of voice saved.")
    except voices.VoiceError as e:
        raise SystemExit(f"{e}\nNothing was changed.") from None


# --- command line ----------------------------------------------------------------------------


def _voices_dir(ap):
    ap.add_argument("--voices", type=Path, help="project voices folder (default ./voices)")


def _output_options(ap, default):
    ap.add_argument(
        "-o",
        "--out",
        metavar="DIR",
        help=f"output folder, or - for standard output (default {default}). To stdout nothing "
        "is written and no voice is saved, and the audio's name stays out of the service log",
    )
    ap.add_argument(
        "-f",
        "--format",
        choices=["text", "md", "json"],
        help="with -o -: text (default for a note), md (default for a meeting: speakers and "
        "times) or json (the whole result, one line per audio). What comes out is the most "
        "finished thing asked for: summary and/or minutes, else translation, else correction, "
        "else transcript",
    )
    ap.add_argument(
        "--meta-only",
        action="store_true",
        help="print only metadata of the written files as JSON, never their content (for "
        "agents and scripts that must not read the transcript)",
    )


def _transcribe_parser(sub, profile, help_, description, out_default):
    p = sub.add_parser(profile, help=help_, description=description)
    p.add_argument(
        "audios",
        nargs="+",
        metavar="AUDIO",
        help="input audio (m4a, mp3, ogg, opus, wav, a video…), or a link to a video or audio "
        "online (YouTube, Instagram, podcasts…: fetched with yt-dlp); - reads it from standard "
        "input",
    )
    _output_options(p, out_default)
    p.add_argument(
        "-l",
        "--language",
        type=audio_language,
        default="auto",
        help="language of the audio (es, en, fr…); default auto: detected from the audio",
    )
    if profile == "meeting":
        p.add_argument(
            "--asr",
            choices=["dicow", "canary"],
            default="dicow",
            help="dicow: better with overlaps (default); canary: more readable on clean audio",
        )
    p.add_argument(
        "--captions",
        action="store_true",
        help="use the captions that come with the video instead of transcribing: the site's "
        "(human ones first, else its automatic ones in the language spoken) or a text "
        "subtitle track in the file. No GPU, but one speaker and the site's quality; where "
        "there are none, it is transcribed as usual",
    )
    llm_options(p)
    _voices_dir(p)
    p.add_argument("--no-voices", action="store_true", help="neither recognise nor save voices")
    if profile == "meeting":
        p.add_argument(
            "--attendees", help="who was there, comma-separated: candidates when naming voices"
        )
    p.add_argument(
        "--no-wait", action="store_true", help="queue and exit; prints the id for `collect`"
    )
    p.set_defaults(func=cmd_transcribe, profile=profile)


def build_parser():
    ap = argparse.ArgumentParser(
        prog="scribe",
        description="Local transcription service: who said what, minutes and known voices",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    _transcribe_parser(
        sub,
        "note",
        "transcribe a voice message: one voice, fast, the text to stdout",
        "Transcribe audio where one person speaks (a voice message, a dictation): no "
        "speaker separation, and the model stays loaded for the next one. The text goes to "
        "standard output and nothing is saved, unless -o DIR. -s summarises it.",
        "-",
    )
    _transcribe_parser(
        sub,
        "meeting",
        "transcribe a conversation: who said what (meetings, calls, interviews)",
        "Transcribe audio with several speakers, telling them apart and recognising known "
        "voices. Writes <name>.json and <name>.md into ./output (or -o DIR; -o - for "
        "standard output), and with -c/-t/-m/-s the correction, translation, minutes and summary.",
        "./output",
    )

    p = sub.add_parser(
        "refine",
        help="LLM stage on saved transcripts: correction, translation, minutes, summary",
        description="Run the local LLM on transcripts already saved by `meeting` (or `note "
        "-o DIR`). Translation, minutes and summary start from the earlier correction if there "
        "is one.",
    )
    p.add_argument("jsons", type=Path, nargs="+", metavar="JSON", help="output/<name>.json")
    llm_options(p)
    p.set_defaults(func=cmd_refine)

    p = sub.add_parser(
        "label",
        help="name the speakers of a recording and save their voice (with their consent)",
    )
    p.add_argument("json", type=Path, help="output/<name>.json")
    p.add_argument("assignments", nargs="+", help='speaker_1=Ana "speaker_3=Luis Pérez"')
    p.add_argument("--audio", type=Path, help="original audio, if the JSON's path is gone")
    _voices_dir(p)
    p.add_argument(
        "--no-voices",
        action="store_true",
        help="only rename this recording, without touching the voice library",
    )
    p.add_argument("--force", action="store_true", help="save even if it looks little alike")
    p.set_defaults(func=cmd_label)

    p = sub.add_parser("voices", help="saved voices: list, name, link, promote…")
    _voices_dir(p)
    p.add_argument(
        "--force", action="store_true", help="go on even if the voices look little alike"
    )
    public = "list suggest auto name merge link promote confirm delete always enroll"
    actions = p.add_subparsers(dest="action", metavar="{" + ",".join(public.split()) + "}")
    actions.add_parser("list", help="project and shared voices (default)")
    actions.add_parser("suggest", help="proposals to link, merge, confirm or promote")
    a = actions.add_parser("auto", help="automatic saving of voices in this project")
    a.add_argument("value", choices=["on", "off"])
    a = actions.add_parser("name", help="name a project voice")
    a.add_argument("voice")
    a.add_argument("name")
    a = actions.add_parser("merge", help="two project voices are the same person")
    a.add_argument("voice")
    a.add_argument("other")
    a = actions.add_parser("link", help="the project voice is one of the shared ones")
    a.add_argument("voice")
    a.add_argument("shared")
    a = actions.add_parser("promote", help="move a voice up to the shared catalogue (or update it)")
    a.add_argument("voice")
    a = actions.add_parser("confirm", help="accept the borderline observations of a voice")
    a.add_argument("voice")
    a = actions.add_parser("delete", help="delete a voice (e.g. when consent is withdrawn)")
    a.add_argument("voice")
    a.add_argument("--shared", action="store_true", help="from the shared catalogue")
    a = actions.add_parser("always", help="consult a shared voice in every project")
    a.add_argument("shared")
    a.add_argument("value", choices=["on", "off"])
    a = actions.add_parser("enroll", help="enrol a voice from an audio where only they speak")
    a.add_argument("audio", type=Path)
    a.add_argument("name")
    a.add_argument("--shared", action="store_true", help="and move it up to the shared catalogue")
    # For the completion: not in the help (no `help=`, and left out of the metavar).
    actions.add_parser("_voices")
    a = actions.add_parser("_candidates")
    a.add_argument("voice")
    a.add_argument("--shared", action="store_true")
    p.set_defaults(func=cmd_voices)

    p = sub.add_parser("queue", help="what the service has queued or running")
    p.set_defaults(func=cmd_queue)
    p = sub.add_parser(
        "collect",
        help="collect the result of a --no-wait job",
        description="Collect a job sent with --no-wait: written as it was asked for (files, "
        "or standard output if it was sent with -o -). Uncollected results expire in an hour.",
    )
    p.add_argument("id", help="as printed by --no-wait or shown by `scribe queue`")
    _output_options(p, "./output, or - if it was sent so")
    _voices_dir(p)
    p.add_argument(
        "--attendees", help="who was there, comma-separated: candidates when naming voices"
    )
    p.set_defaults(func=cmd_collect)
    p = sub.add_parser("cancel", help="cancel a job, queued or running")
    p.add_argument("id", help="as shown by `scribe queue` or printed by --no-wait")
    p.set_defaults(func=cmd_cancel)
    p = sub.add_parser(
        "setup",
        help="prepare the models' environments (several GB, once; the service does it too)",
        description="Install the Python packages the service needs (PyTorch, NeMo, the DiCoW "
        "stage) from the locked versions, into ~/.local/share/scribe. The service does it by "
        "itself when they are missing or out of date; this does it now, where you can see it. "
        "Reuses uv's cache: what was already downloaded is not downloaded again.",
    )
    p.set_defaults(func=cmd_setup)

    p = sub.add_parser(
        "serve",
        help="run the service (normally started on demand)",
        description="Serve on this user's Unix socket and, with --listen or SCRIBE_LISTEN, "
        "on TCP for other machines (every request then needs a token from SCRIBE_TOKENS: a "
        "file of `name token` lines, chmod 600). Under systemd socket activation, on the "
        "sockets it passes.",
    )
    p.add_argument(
        "--listen",
        metavar="HOST:PORT",
        action="append",
        default=[],
        help="also listen on TCP (repeatable), e.g. 127.0.0.1:8765 or a Tailscale address",
    )
    p.set_defaults(func=cmd_serve)
    return ap


def main():
    ap = build_parser()
    if sys.argv[1:] == ["__commands"]:  # for the completion and the man page
        (sub,) = (a for a in ap._actions if isinstance(a, argparse._SubParsersAction))
        print("\n".join(sub.choices))
        return
    args = ap.parse_args()
    args.func(ap, args)


if __name__ == "__main__":
    main()
