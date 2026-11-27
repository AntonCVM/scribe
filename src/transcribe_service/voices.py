"""Voice-print libraries: recognise who speaks across recordings and give them a name.

Standard library only (no GPU, no models): the service (`core.py`) computes the prints and
this module only compares and stores them, so listing, suggesting or completing is instant.

Two libraries, same format:

- **Project** (`./voices/library.json`): the people of that client or matter. Only compared
  inside it.
- **Shared** (`~/.local/share/transcribe/voices/library.json`): voices that cross projects
  (your own). A project only consults the ones it has **linked**, plus those marked `always`.

Each voice keeps its **observations** separately (one print per recording, with its seconds
of clean speech and where it came from), not an average: the reference is recomputed from
scratch every time, so removing an observation or changing the formula leaves no residue.

    reference = normalise( Σ w(tᵢ) · eᵢ ),   w(t) = t / (t + τ)

With short samples time dominates; with long ones, the number of recordings (more audio from
the same session does not remove that session's bias: microphone, room).

When a recording is processed (`recognize`), each speaker is matched one-to-one with the
known voices if the cosine similarity is ≥ `threshold`. If the project library has automatic
saving on, the observation is stored; it counts towards the reference if the similarity is
≥ `update_threshold` (two thresholds: recognising is laxer than learning, so a borderline
match does not contaminate the print). Unmatched speakers create a new unnamed voice.
Naming, merging, linking to a shared voice and promoting to shared stay manual.

A voice print is biometric data (GDPR art. 9), named or not: automatic saving is enabled per
library and only where everyone speaking has consented. Unnamed voices expire. Libraries
never go into a repository.
"""

import contextlib
import datetime
import json
import math
import os
import secrets
import tempfile
from pathlib import Path

MODEL = "nvidia/speakerverification_en_titanet_large"
VERSION = 2

# Starting values, not calibrated on real recordings. Each library can override them in its
# "settings" key. Note: with averaged prints, the similarity of true matches grows with the
# number of observations (Sholokhov et al., ICASSP 2023), so a fixed threshold does not
# behave the same for a voice with one observation as with ten; that is why every observation
# records its similarity and how many there were, to calibrate later.
SETTINGS = {
    "threshold": 0.6,  # same person: the speaker gets that voice
    "update_threshold": 0.7,  # and it counts towards the reference without confirmation
    "outlier_threshold": 0.5,  # adding by hand below this warns and needs --force
    "suggest_threshold": 0.45,  # minimum to propose linking or merging
    "tau": 30.0,  # seconds of speech beyond which recordings weigh about the same
    "min_new_seconds": 3.0,  # minimum clean speech to create an unnamed voice
    "expiry_days": 90,  # unnamed voices are deleted if they do not reappear in this time
}


class VoiceError(Exception):
    pass


class OutlierObservation(VoiceError):
    """What is being added looks little like that voice: make it a conscious decision."""

    def __init__(self, name, outliers):
        self.outliers = outliers  # [(source, speaker, similarity)]
        detail = ", ".join(f"{Path(f).stem}/{h} {s:.2f}" for f, h, s in outliers)
        super().__init__(
            f"looks little like {name} ({detail}); if it really is the same person, --force"
        )


def today():
    return datetime.date.today().isoformat()


def local_path(folder=None):
    return Path(folder or "voices").resolve() / "library.json"


def shared_path():
    base = os.environ.get("TRANSCRIBE_SHARED_VOICES")
    if not base:
        data = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
        base = Path(data) / "transcribe" / "voices"
    return Path(base).resolve() / "library.json"


def new_library():
    return {"version": VERSION, "model": MODEL, "auto": False, "settings": {}, "voices": {}}


def load(path):
    if not path.exists():
        return new_library()
    lib = json.loads(path.read_text())
    if lib.get("version") != VERSION:
        raise VoiceError(f"{path}: unknown library format (expected v{VERSION})")
    if lib.get("model") != MODEL:
        # Prints from one model are not comparable with another's: better to stop than to
        # compare garbage silently. They have to be recomputed from audio.
        raise VoiceError(f"{path}: prints from another model ({lib.get('model')}), not {MODEL}")
    return lib


def save(path, lib):
    """Atomic write, readable only by the user (this is biometric data)."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".library-")
    try:
        with os.fdopen(fd, "w") as f:  # mkstemp already creates it 0600
            json.dump(lib, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def setting(lib, key):
    return lib.get("settings", {}).get(key, SETTINGS[key])


# --- maths -----------------------------------------------------------------------------------


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def weight(seconds, tau):
    return seconds / (seconds + tau)


def reference(observations, tau, without=None):
    """Reference print: weighted mean of the observations that count (or of all of them, if
    none counts yet). `without`: an observation left out (to compare it with the rest)."""
    obs = [o for o in observations if o is not without]
    obs = [o for o in obs if o["confirmed"]] or obs
    if not obs:
        return None
    total = [0.0] * len(obs[0]["emb"])
    for o in obs:
        w = weight(o["sec"], tau)
        for i, x in enumerate(o["emb"]):
            total[i] += w * x
    norm = math.sqrt(sum(x * x for x in total))
    return [x / norm for x in total] if norm else None


def observations_of(local, shared, vid):
    """The voice's own; for a link, the shared voice's plus its own not yet pushed up."""
    v = local["voices"][vid]
    c = shared["voices"].get(v.get("link") or "")
    return (c["observations"] if c else []) + v["observations"]


def name_of(local, shared, vid):
    v = local["voices"][vid]
    c = shared["voices"].get(v.get("link") or "")
    return c["name"] if c else v.get("name")


def sources_of(local, shared, vid):
    return sorted({o["source"] for o in observations_of(local, shared, vid)})


def _new_id(lib):
    while True:
        vid = f"voice_{secrets.token_hex(3)}"
        if vid not in lib["voices"]:
            return vid


def _voice(name=None, **extra):
    return {"name": name, "created": today(), "observations": [], **extra}


def _observation(voice_print, source, speaker, confirmed, sim=None, n=None):
    return {
        "emb": voice_print["emb"],
        "sec": round(voice_print["sec"], 1),
        "source": source,
        "speaker": speaker,
        "date": today(),
        "confirmed": confirmed,
        "sim": sim,  # similarity with the reference when it was recognised, and how many
        "n": n,  # observations that reference had (to calibrate the thresholds)
    }


def candidates(local, shared):
    """Voices this project compares against: {(origin, id): (reference, n)}.

    The project's own, the shared ones it has linked, and the shared ones marked `always`.
    """
    tau = setting(local, "tau")
    c, linked = {}, set()
    for vid, v in local["voices"].items():
        if v.get("link"):
            linked.add(v["link"])
        obs = observations_of(local, shared, vid)
        if (r := reference(obs, tau)) is not None:
            c[("local", vid)] = (r, sum(o["confirmed"] for o in obs))
    for cid, v in shared["voices"].items():
        if v.get("always") and cid not in linked:
            obs = v["observations"]
            if (r := reference(obs, tau)) is not None:
                c[("shared", cid)] = (r, sum(o["confirmed"] for o in obs))
    return c


def match(prints, cands, threshold):
    """One-to-one, most similar first. Returns ({speaker: key}, {speaker: {key: sim}})."""
    scores = {h: {k: cosine(x["emb"], r) for k, (r, _) in cands.items()} for h, x in prints.items()}
    pairs = sorted(
        ((s, h, k) for h, ps in scores.items() for k, s in ps.items() if s >= threshold),
        key=lambda t: -t[0],
    )
    assigned, used = {}, set()
    for _, h, k in pairs:
        if h not in assigned and k not in used:
            assigned[h] = k
            used.add(k)
    return assigned, scores


# --- when a recording is processed -----------------------------------------------------------


def recognize(local, shared, prints, source):
    """Match the speakers of a recording with the known voices.

    `prints`: {speaker: {"emb": [...], "sec": s}}. `source`: path of the recording's JSON.
    If the project library has `auto`, store the observations and create unnamed voices for
    whoever resembles nobody (mutates `local`; saving it is the caller's job).

    Returns {"names": {speaker: name}, "voices": {speaker: id}, "scores": {speaker:
    {label: similarity}}, "changed": bool}.
    """
    auto = local.get("auto", False)
    cands = candidates(local, shared)
    assigned, scores = match(prints, cands, setting(local, "threshold"))
    changed = False
    if auto:  # reprocessing a recording replaces its observations instead of duplicating them
        for v in local["voices"].values():
            before = len(v["observations"])
            v["observations"] = [o for o in v["observations"] if o["source"] != source]
            changed |= len(v["observations"]) != before

    names, ids = {}, {}
    for h, voice_print in prints.items():
        key = assigned.get(h)
        if key is None:
            if auto and voice_print["sec"] >= setting(local, "min_new_seconds"):
                vid = _new_id(local)
                local["voices"][vid] = _voice()
                local["voices"][vid]["observations"].append(
                    _observation(voice_print, source, h, confirmed=True)
                )
                ids[h] = vid
                changed = True
            continue
        origin, vid = key
        sim, n = scores[h][key], cands[key][1]
        if origin == "shared":  # an `always` shared voice this project had not linked yet
            names[h] = shared["voices"][vid]["name"]
            if not auto:
                continue
            cid, vid = vid, _new_id(local)
            local["voices"][vid] = _voice(shared["voices"][cid]["name"], link=cid)
        ids[h] = vid
        if name := name_of(local, shared, vid):
            names[h] = name
        if auto:
            counts = sim >= setting(local, "update_threshold")
            local["voices"][vid]["observations"].append(
                _observation(voice_print, source, h, counts, round(sim, 3), n)
            )
            changed = True

    if auto:  # unnamed voices left empty by the reprocessing
        for vid in [
            k
            for k, v in local["voices"].items()
            if not v["observations"] and not v.get("name") and not v.get("link")
        ]:
            del local["voices"][vid]

    def label(key):
        origin, vid = key
        if origin == "shared":
            return shared["voices"][vid]["name"] or vid
        return (name_of(local, shared, vid) if vid in local["voices"] else None) or vid

    summary = {
        h: {label(k): round(s, 3) for k, s in sorted(ps.items(), key=lambda t: -t[1])[:5]}
        for h, ps in scores.items()
    }
    return {"names": names, "voices": ids, "scores": summary, "changed": changed}


def purge(local):
    """Delete unnamed voices that have not reappeared in `expiry_days`. Returns how many."""
    limit = (
        datetime.date.today() - datetime.timedelta(days=setting(local, "expiry_days"))
    ).isoformat()
    expired = [
        vid
        for vid, v in local["voices"].items()
        if not v.get("name")
        and not v.get("link")
        and max((o["date"] for o in v["observations"]), default=v["created"]) < limit
    ]
    for vid in expired:
        del local["voices"][vid]
    return len(expired)


# --- manual operations -----------------------------------------------------------------------


def find(lib, ref):
    """Voice id from its id or its name (case-insensitive)."""
    if ref in lib["voices"]:
        return ref
    same = [
        vid
        for vid, v in lib["voices"].items()
        if (v.get("name") or "").casefold() == ref.casefold()
    ]
    if len(same) == 1:
        return same[0]
    raise VoiceError(f"there is no voice «{ref}»" if not same else f"«{ref}» is ambiguous")


def _by_name(lib, name, except_=None):
    for vid, v in lib["voices"].items():
        if vid != except_ and (v.get("name") or "").casefold() == name.casefold():
            return vid
    return None


def _check_outliers(lib, name, existing, new, force):
    """Refuse if what is about to be added looks little like what that voice already has."""
    ref = reference(existing, setting(lib, "tau"))
    if ref is None or force:
        return
    outliers = [
        (o["source"], o["speaker"], s)
        for o in new
        if (s := cosine(o["emb"], ref)) < setting(lib, "outlier_threshold")
    ]
    if outliers:
        raise OutlierObservation(name, outliers)


def enroll(local, shared, name, voice_print, source, speaker, force=False):
    """Add an observation by hand to the project voice `name` (created if missing)."""
    vid = _by_name(local, name)
    if vid is None:
        vid = _new_id(local)
        local["voices"][vid] = _voice(name)
    obs = _observation(voice_print, source, speaker, confirmed=True)
    _check_outliers(local, name, observations_of(local, shared, vid), [obs], force)
    v = local["voices"][vid]
    v["observations"] = [
        o for o in v["observations"] if (o["source"], o["speaker"]) != (source, speaker)
    ] + [obs]
    return vid


def merge(local, shared, a, b, force=False):
    """Fold voice `b` into `a` (they are the same person). `b` disappears."""
    if a == b:
        raise VoiceError("they are the same voice")
    va, vb = local["voices"][a], local["voices"][b]
    if vb.get("link"):
        raise VoiceError("the second voice is a link to a shared one: merge the other way round")
    name = name_of(local, shared, a) or vb.get("name") or a
    _check_outliers(local, name, observations_of(local, shared, a), vb["observations"], force)
    va["observations"] += vb["observations"]
    if not va.get("name") and not va.get("link"):
        va["name"] = vb.get("name")
    del local["voices"][b]
    return a


def name_voice(local, shared, vid, name, force=False):
    """Name a project voice. If the name already exists in the project, they are merged.

    Returns (final id, id of a shared voice with that same name if there is one, unlinked).
    """
    v = local["voices"][vid]
    if v.get("link"):
        raise VoiceError("it is a link to a shared voice; its name is the shared voice's")
    if (other := _by_name(local, name, except_=vid)) is not None:
        return merge(local, shared, other, vid, force), None
    v["name"] = name
    return vid, _by_name(shared, name)


def confirm(local, shared, vid, force=False):
    """Make borderline-recognised observations count. Returns (how many, outliers)."""
    v = local["voices"][vid]
    tau, done, outliers = setting(local, "tau"), 0, []
    for o in [o for o in v["observations"] if not o["confirmed"]]:
        ref = reference([x for x in observations_of(local, shared, vid) if x is not o], tau)
        s = cosine(o["emb"], ref) if ref else 1.0
        if s < setting(local, "outlier_threshold") and not force:
            outliers.append((o["source"], o["speaker"], s))
        else:
            o["confirmed"] = True
            done += 1
    return done, outliers


def link(local, shared, vid, cid, force=False):
    """The project voice is the shared voice `cid`: its counting observations move up to the
    shared voice and the project keeps the link (with those still pending confirmation)."""
    v, c = local["voices"][vid], shared["voices"][cid]
    if v.get("link") not in (None, cid):
        raise VoiceError("it is already linked to another shared voice")
    for other, vo in local["voices"].items():
        if other != vid and vo.get("link") == cid:
            raise VoiceError(f"{other} already links to that shared voice: merge them first")
    moving = [o for o in v["observations"] if o["confirmed"]]
    _check_outliers(local, c["name"] or cid, c["observations"], moving, force)
    keys = {(o["source"], o["speaker"]) for o in moving}
    c["observations"] = [
        o for o in c["observations"] if (o["source"], o["speaker"]) not in keys
    ] + moving
    v["observations"] = [o for o in v["observations"] if not o["confirmed"]]
    v["link"], v["name"] = cid, c["name"]
    return cid


def promote(local, shared, vid, force=False):
    """Move a named voice up to the shared catalogue (or update the one with that name) and
    leave the link in the project. On a link, push up whatever is pending and counts."""
    v = local["voices"][vid]
    cid = v.get("link")
    if cid is None:
        if not v.get("name"):
            raise VoiceError("name it before promoting it")
        cid = _by_name(shared, v["name"])
        if cid is None:
            cid = _new_id(shared)
            shared["voices"][cid] = _voice(v["name"], always=False)
    elif cid not in shared["voices"]:
        raise VoiceError("the shared voice it linked to no longer exists")
    return link(local, shared, vid, cid, force)


def delete(lib, vid):
    del lib["voices"][vid]


# --- queries ---------------------------------------------------------------------------------


def listing(local, shared):
    """Rows: scope, id, name, recordings, seconds, pending, last date, notes."""

    def row(scope, vid, name, obs, notes):
        return {
            "scope": scope,
            "id": vid,
            "name": name,
            "recordings": len({o["source"] for o in obs}),
            "seconds": round(sum(o["sec"] for o in obs)),
            "pending": sum(not o["confirmed"] for o in obs),
            "last": max((o["date"] for o in obs), default="—"),
            "notes": notes,
        }

    rows = []
    for vid, v in local["voices"].items():
        notes = f"→ shared:{v['link']}" if v.get("link") else ""
        rows.append(
            row(
                "project",
                vid,
                name_of(local, shared, vid),
                observations_of(local, shared, vid),
                notes,
            )
        )
    for cid, v in shared["voices"].items():
        notes = "always" if v.get("always") else ""
        rows.append(row("shared", cid, v.get("name"), v["observations"], notes))
    return rows


def suggest(local, shared):
    """Proposals, changing nothing: link, merge, promote, confirm and review."""
    tau, minimum, sure = (setting(local, k) for k in ("tau", "suggest_threshold", "threshold"))
    own = {
        vid: r
        for vid, v in local["voices"].items()
        if not v.get("link") and (r := reference(v["observations"], tau)) is not None
    }
    linked = {v["link"] for v in local["voices"].values() if v.get("link")}
    s = []
    for vid, r in own.items():
        for cid, c in shared["voices"].items():
            rc = reference(c["observations"], tau)
            if cid not in linked and rc and (sim := cosine(r, rc)) >= minimum:
                s.append({"type": "link", "voice": vid, "with": cid, "sim": sim})
    ids = sorted(own)
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            if (sim := cosine(own[a], own[b])) >= minimum:
                s.append({"type": "merge", "voice": a, "with": b, "sim": sim})
    for vid, v in local["voices"].items():
        obs = v["observations"]
        if pending := sum(not o["confirmed"] for o in obs):
            s.append({"type": "confirm", "voice": vid, "n": pending})
        if v.get("name") and not v.get("link") and len({o["source"] for o in obs}) >= 3:
            s.append({"type": "promote", "voice": vid, "n": len({o["source"] for o in obs})})
        if sum(o["confirmed"] for o in obs) >= 2:
            for o in [o for o in obs if o["confirmed"]]:
                r = reference(obs, tau, without=o)
                if r and (sim := cosine(o["emb"], r)) < setting(local, "outlier_threshold"):
                    s.append({"type": "review", "voice": vid, "source": o["source"], "sim": sim})
    for x in s:
        if "sim" in x:
            x["grade"] = "likely" if x["sim"] >= sure else "doubtful"
    order = ["link", "merge", "confirm", "review", "promote"]
    return sorted(s, key=lambda x: (order.index(x["type"]), -x.get("sim", 0)))


def similar(local, shared, vid):
    """Named voices (project and shared) ordered by similarity with `vid`:
    [(name, similarity, scope, id)]. For completion when naming or linking."""
    tau = setting(local, "tau")
    r = reference(observations_of(local, shared, vid), tau)
    if r is None:
        return []
    out = []
    for other, v in local["voices"].items():
        if other == vid or v.get("link") or not v.get("name"):
            continue
        if (ro := reference(v["observations"], tau)) is not None:
            out.append((v["name"], cosine(r, ro), "project", other))
    for cid, c in shared["voices"].items():
        if c.get("name") and (rc := reference(c["observations"], tau)) is not None:
            out.append((c["name"], cosine(r, rc), "shared", cid))
    return sorted(out, key=lambda t: -t[1])


def attendee_contrast(voice_sources, attendees):
    """Candidate names from the attendee lists: [(name, score, in, of)].

    `attendees`: {source: [names]} for every recording in the project. The score is the
    fraction of the voice's recordings that list the name minus the fraction of the others
    that list it: someone who is everywhere does not stand out for being where the voice is.
    """
    inside = [f for f in voice_sources if f in attendees]
    outside = [f for f in attendees if f not in set(voice_sources)]
    if not inside:
        return []
    out = []
    for name in sorted({n for f in inside for n in attendees[f]}):
        present = sum(name in attendees[f] for f in inside)
        elsewhere = sum(name in attendees[f] for f in outside)
        score = present / len(inside) - (elsewhere / len(outside) if outside else 0.0)
        out.append((name, score, present, len(inside)))
    return sorted(out, key=lambda t: -t[1])
