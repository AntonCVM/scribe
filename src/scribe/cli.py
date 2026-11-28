"""Client of the transcription service: decides where everything is kept.

The service (`service.py`) computes and returns; here the caller's folder conventions are
applied and the files are written:

- `./output/` (or `--out`): `<name>.json`, `.md`, `.corrected.md`, `.<lang>.md`
  (translation), `.minutes.md`.
- `./voices/library.json` (or `--voices`): this project's voices.
- `~/.local/share/scribe/voices/`: voices shared between projects.
- `./glossary.txt`, if present: this project's reviewed glossary.

Standard library only: it starts instantly from any folder and without the models'
environment. Progress goes to stderr; stdout carries only the result (paths, metadata with
`--json`, or the text when nothing is saved).

The service is this machine's (started on demand) unless `SCRIBE_HOST` names another one
(`host:port`, with a token in `SCRIBE_TOKEN` or `~/.config/scribe/token`). Either way the
audio is uploaded with the job: the service never reads the client's disk.

    scribe run AUDIO…        transcribe (meetings, calls, voice notes)
    scribe correct JSON…     LLM stage on saved transcripts: correction, translation,
                                 minutes
    scribe name JSON a=B…    name the speakers of a recording
    scribe voices …          saved voices: list, name, link, promote…
    scribe queue             what the service is doing
    scribe cancel ID         cancel a job, queued or running
    scribe serve             the service itself (normally started on demand)
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from scribe import protocol, render, voices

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


def relabel_minutes(j, d, before):
    """Replace the old labels in the minutes ("Speaker 2", "voice_a3f9c1") with the new ones."""
    minutes = j.with_name(f"{j.stem}.minutes.md")
    if not minutes.exists():
        return
    text = minutes.read_text()
    after = _labels(d)
    for h, old in before.items():
        if after.get(h, old) != old:
            text = re.sub(rf"\b{re.escape(old)}\b", after[h], text)
    minutes.write_text(text)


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
            relabel_minutes(j, d, before)
            touched += 1
    return touched


def save_transcript(r, out, libs, attendees, quiet):
    """Write the JSON and .md of a transcribed audio and recognise its voices."""
    audio = Path(r["audio"])
    j = out / f"{audio.stem}.json"
    d = {
        "audio": str(audio),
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
                    note(f"[voices] {audio.stem}: {h} → {who}{detail}")
                else:
                    near = f" (closest: {best[0]} {best[1]:.2f})" if best else ""
                    note(f"[voices] {audio.stem}: {h} not recognised{near}")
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


def llm_stage(jsons, args, correct, minutes):
    """Shared glossary → correction (`<name>.corrected.md`) → translation (`<name>.<lang>.md`)
    → minutes (`<name>.minutes.md`) for a batch of saved transcripts, in a single job (one LLM
    load). Translation and minutes start from the correction if there is one."""
    target = args.translate
    seed = [s.strip() for s in (args.glossary or "").split(",") if s.strip()]
    reviewed = args.glossary_file
    if reviewed is None and Path("glossary.txt").is_file():
        reviewed = Path("glossary.txt")
        note("[glossary] using ./glossary.txt (reviewed), no automatic extraction")
    if reviewed:  # reviewed glossary: used as is
        seed += [s.strip() for s in reviewed.read_text().splitlines() if s.strip()]
    data = {j: json.loads(j.read_text()) for j in jsons}
    if not correct and not reviewed:  # translation and minutes: the earlier correction's glossary
        for d in data.values():
            seed += d.get("glossary") or []
        seed = list(dict.fromkeys(seed))
    # Prompts: the given language; otherwise Spanish for Spanish audio and the
    # language-neutral English ones for anything else.
    languages = {d.get("language") or "es" for d in data.values()}
    prompt_lang = args.prompt_lang or ("es" if languages == {"es"} else "en")
    repeated = len({j.stem for j in jsons}) < len(jsons)
    key = {j: f"{i}-{j.stem}" if repeated else j.stem for i, j in enumerate(jsons)}
    res = job(
        "llm",
        {
            "files": {
                key[j]: {
                    "turns": d["turns"] if correct else d.get("corrected_turns") or d["turns"],
                    "names": d.get("names"),
                    "voices": d.get("voices"),
                }
                for j, d in data.items()
            },
            "seed": seed,
            "auto": not reviewed,
            "correct": correct,
            "translate": target,
            "minutes": minutes,
            "model": args.llm,
            "prompt_lang": prompt_lang,
        },
    )
    if correct:
        for j, d in data.items():
            d["corrected_turns"] = res["corrected"][key[j]]
            d["glossary"] = res["glossary"]
            save_json(j, d)
            write_markdowns(j, d)
            note(f"[ok] {j.with_name(f'{j.stem}.corrected.md')}")
        if not reviewed:  # a proposal to review by hand and leave as ./glossary.txt
            g = jsons[0].with_name("glossary.txt")
            g.write_text("\n".join(res["glossary"]) + "\n")
            note(f"[ok] {g}")
    if target:
        for j, d in data.items():
            d.setdefault("translations", {})[target] = res["translated"][key[j]]
            save_json(j, d)
            write_markdowns(j, d)
            note(f"[ok] {j.with_name(f'{j.stem}.{target}.md')}")
    for j in data:
        if key[j] in res["minutes"]:
            md = j.with_name(f"{j.stem}.minutes.md")
            title = render.minutes_title(j.stem, res.get("minutes_lang") or "en")
            md.write_text(f"{title}\n\n{res['minutes'][key[j]]}\n")
            note(f"[ok] {md}")


def llm_options(ap):
    ap.add_argument("--llm", help="Ollama model for the LLM stage (default: qwen3.8 q6)")
    ap.add_argument(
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
        "minutes in English). Default: es for Spanish audio, en otherwise",
    )
    ap.add_argument(
        "--translate",
        metavar="LANG",
        type=language_code,
        help="also translate the transcript into LANG (en, fr, pt-BR…) → <name>.LANG.md; the "
        "minutes are then written in LANG",
    )


def language_code(value):
    if not re.fullmatch(r"[a-z]{2,3}(-[A-Za-z]{2,4})?", value):
        raise argparse.ArgumentTypeError(f"not a language code (en, fr, pt-BR…): {value!r}")
    return value


# --- scribe run ------------------------------------------------------------------------------


def cmd_run(ap, args):
    if bool(args.audios) == bool(args.collect):
        ap.error("pass audios, or --collect ID")
    llm = args.correct or args.minutes or args.translate
    if args.no_save and (args.out or llm):
        ap.error(
            "--no-save writes no files: it does not accept --out, --correct, --translate or "
            "--minutes"
        )
    if args.no_wait and llm:
        ap.error("--no-wait does not chain the LLM stage: use `scribe correct` afterwards")
    for a in args.audios:
        if not a.is_file():
            ap.error(f"the audio does not exist: {a}")

    libs = Libraries(args.voices)
    to_files = not args.no_save and (args.profile == "meeting" or args.out is not None)
    # Without saving, known voices are still recognised (read-only) to put names.
    read_only = {**libs.local, "auto": False}
    compare = (
        bool(voices.candidates(read_only, libs.shared))
        if args.no_save
        else (to_files and libs.has_someone_to_compare())
    )
    if args.collect:
        m = collect(args.collect)
        if m.get("state") in ("queued", "running"):
            raise SystemExit(f"Job {args.collect} is still {m['state']}.")
        result = _final(m, args.collect)
        # What the job was submitted as decides, not this command's defaults: a --no-save job
        # stays without files, and a note is not saved as a meeting.
        if any(r.get("ephemeral") for r in result["audios"]):
            args.no_save = True
        to_files = not args.no_save and (
            args.out is not None or any(r.get("profile") == "meeting" for r in result["audios"])
        )
    else:
        ensure_service()
        params = {
            "audios": [
                # `ref`: how the result names the audio. A saved transcript remembers where its
                # audio is (to name voices later); an ephemeral one, only its file name.
                {
                    "upload": send_audio(a, ephemeral=args.no_save),
                    "ref": a.name if args.no_save else str(a.resolve()),
                }
                for a in args.audios
            ],
            "profile": args.profile,
            "asr": args.asr,
            "language": args.language,
            "prints": compare and not args.no_voices,
            "ephemeral": args.no_save,
        }
        if args.no_wait:
            print(job("transcribe", params, wait=False))
            return
        result = job("transcribe", params)

    attendees = [s.strip() for s in (args.attendees or "").split(",") if s.strip()]
    out = (args.out or Path("output")).resolve()  # the voices remember this path
    jsons, metas, failures = [], [], 0
    for r in result["audios"]:
        if "error" in r:
            note(f"[error] {r['audio']}: {r['error']}")
            failures += 1
        elif not to_files:
            if args.json:
                metas.append(
                    {
                        "audio": r["audio"],
                        "duration_s": r["duration"],
                        "speakers": len({t["speaker"] for t in r["turns"]}),
                        "turns": len(r["turns"]),
                        "words": sum(len(t["text"].split()) for t in r["turns"]),
                    }
                )
            elif r["profile"] == "note":
                print(render.plain_text(r["turns"]))
            else:
                names = (
                    voices.recognize(read_only, libs.shared, r["prints"], "")["names"]
                    if r["prints"]
                    else {}
                )
                print(render.to_markdown(Path(r["audio"]).stem, r["turns"], names))
        else:
            out.mkdir(parents=True, exist_ok=True)
            j, d = save_transcript(r, out, libs, attendees, quiet=args.json)
            jsons.append(j)
            metas.append(metadata(j, d))
            note(f"[ok] {j.with_suffix('.md')}")
    if libs.changed:
        if expired := voices.purge(libs.local):
            note(f"[voices] {expired} unnamed voices expired and deleted")
        libs.save()
    if jsons and llm:
        llm_stage(jsons, args, args.correct, args.minutes)
    if args.json:
        print(json.dumps({"files": metas, "failed": failures}, ensure_ascii=False, indent=1))
    if failures:
        sys.exit(1)


def cmd_correct(ap, args):
    correct = not (args.no_correct or args.only_minutes)
    minutes = args.minutes or args.only_minutes
    if not (correct or minutes or args.translate):
        ap.error("--no-correct leaves nothing to do: add --translate or --minutes")
    llm_stage(args.jsons, args, correct, minutes)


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


# --- scribe name -----------------------------------------------------------------------------


def _prints_from_service(audio, segments, speakers):
    ensure_service()
    return job(
        "prints",
        {"upload": send_audio(audio), "segments": segments, "speakers": speakers},
    )["prints"]


def cmd_name(ap, args):
    j = args.json.resolve()
    d = json.loads(j.read_text())
    assignments = dict(a.split("=", 1) for a in args.assignments)
    known = {s["speaker"] for s in d["segments"]} | {t["speaker"] for t in d["turns"]}
    if unknown := set(assignments) - known:
        raise SystemExit(f"Not in the recording: {', '.join(sorted(unknown))}")
    before = _labels(d)
    d.setdefault("names", {}).update(assignments)
    d.setdefault("voices", {})

    if not args.no_save:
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
    relabel_minutes(j, d, before)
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


def build_parser():
    ap = argparse.ArgumentParser(
        prog="scribe",
        description="Local transcription service: who said what, minutes and known voices",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="transcribe audio files")
    p.add_argument("audios", type=Path, nargs="*", help="input audio (m4a, mp3, wav…)")
    p.add_argument("--out", type=Path, help="output folder (default ./output)")
    p.add_argument(
        "--profile",
        choices=["meeting", "note"],
        default="meeting",
        help="meeting: several voices (meetings, calls). note: one person's voice message, "
        "fast; without --out the text goes to stdout and nothing is saved",
    )
    p.add_argument(
        "--asr",
        choices=["dicow", "canary"],
        default="dicow",
        help="dicow: better with overlaps (default); canary: more readable on clean audio",
    )
    p.add_argument("--language", default="es", help="language of the audio (default es)")
    p.add_argument("--correct", action="store_true", help="then correct with the local LLM")
    p.add_argument("--minutes", action="store_true", help="then write the minutes (local LLM)")
    llm_options(p)
    _voices_dir(p)
    p.add_argument("--no-voices", action="store_true", help="neither recognise nor save voices")
    p.add_argument(
        "--attendees", help="who was there, comma-separated: candidates when naming voices"
    )
    p.add_argument(
        "--json", action="store_true", help="to stdout, only metadata as JSON (no content)"
    )
    p.add_argument("--no-wait", action="store_true", help="queue and exit; prints the job id")
    p.add_argument("--collect", metavar="ID", help="collect the result of a --no-wait job")
    p.add_argument(
        "--no-save",
        action="store_true",
        help="leave no trace: the transcript goes to stdout and no file is written, no voice "
        "saved, and the audio's name stays out of the service log (e.g. a public video)",
    )
    p.set_defaults(func=cmd_run)

    p = sub.add_parser(
        "correct", help="LLM stage on saved transcripts: correction, translation, minutes"
    )
    p.add_argument("jsons", type=Path, nargs="+", help="output/<name>.json from `run`")
    p.add_argument("--minutes", action="store_true", help="also write the minutes")
    p.add_argument(
        "--no-correct",
        action="store_true",
        help="do not correct again: translate or write minutes from the existing correction",
    )
    p.add_argument(
        "--only-minutes", action="store_true", help="only the minutes (= --no-correct --minutes)"
    )
    llm_options(p)
    p.set_defaults(func=cmd_correct)

    p = sub.add_parser(
        "name",
        help="name the speakers of a recording and save their voice (with their consent)",
    )
    p.add_argument("json", type=Path, help="output/<name>.json from `run`")
    p.add_argument("assignments", nargs="+", help='speaker_1=Ana "speaker_3=Luis Pérez"')
    p.add_argument("--audio", type=Path, help="original audio, if the JSON's path is gone")
    _voices_dir(p)
    p.add_argument(
        "--no-save",
        action="store_true",
        help="only rename this recording, without touching the voice library",
    )
    p.add_argument("--force", action="store_true", help="save even if it looks little alike")
    p.set_defaults(func=cmd_name)

    p = sub.add_parser("voices", help="saved voices: list, name, link, promote…")
    _voices_dir(p)
    p.add_argument(
        "--force", action="store_true", help="go on even if the voices look little alike"
    )
    actions = p.add_subparsers(dest="action")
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
    actions.add_parser("_voices")  # for completion
    a = actions.add_parser("_candidates")
    a.add_argument("voice")
    a.add_argument("--shared", action="store_true")
    p.set_defaults(func=cmd_voices)

    p = sub.add_parser("queue", help="what the service has queued or running")
    p.set_defaults(func=cmd_queue)
    p = sub.add_parser("cancel", help="cancel a job, queued or running")
    p.add_argument("id", help="as shown by `scribe queue` or `run --no-wait`")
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
