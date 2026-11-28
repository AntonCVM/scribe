"""Where the audio comes from besides a local file: a link (fetched with yt-dlp), and the
captions that come with a video (the site's, or a subtitle track in the file) to use instead
of transcribing.

Standard library only: yt-dlp, ffprobe and ffmpeg run as subprocesses, and only ever get a
link that starts with http(s):// after `--` (never an option) and yt-dlp's own config is
ignored (`--ignore-config`), so nothing on the machine can add `--exec` or cookies to it.
"""

import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

URL = re.compile(r"https?://\S+\Z")

YTDLP = ["yt-dlp", "--ignore-config", "--no-playlist", "--quiet", "--no-warnings", "--no-progress"]

# Subtitle codecs ffmpeg can turn into WebVTT (bitmap ones, PGS or DVD, cannot).
TEXT_SUBTITLES = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text", "ttml"}

# Containers tag their tracks in ISO 639-2; the rest of scribe speaks 639-1.
ISO639_2 = {
    "spa": "es",
    "eng": "en",
    "fre": "fr",
    "fra": "fr",
    "ger": "de",
    "deu": "de",
    "ita": "it",
    "por": "pt",
    "cat": "ca",
    "glg": "gl",
    "baq": "eu",
    "eus": "eu",
    "dut": "nl",
    "nld": "nl",
}


def is_url(value):
    return bool(URL.match(value))


def _need(tool, what):
    if not shutil.which(tool):
        raise SystemExit(f"{what} needs {tool} on the PATH.")


def _run(cmd):
    """Run a tool; its warnings go on to stderr, and a failure ends the command with its
    last line."""
    p = subprocess.run(cmd, check=False, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if p.returncode != 0:
        err = p.stderr.strip().splitlines()
        raise SystemExit(f"{cmd[0]} failed: {err[-1] if err else f'exit {p.returncode}'}")
    if p.stderr.strip():
        sys.stderr.write(p.stderr)
    return p.stdout


# --- links -----------------------------------------------------------------------------------


def probe(url, workdir):
    """What yt-dlp knows about one video (title, duration, language, subtitles), saved to
    `workdir/info.json` so the download does not extract it again. Returns (info, path)."""
    _need("yt-dlp", "A link")
    info = json.loads(_run([*YTDLP, "--dump-single-json", "--", url]))
    if info.get("_type") == "playlist":
        raise SystemExit(f"{url} is a list, not one video: pass the link of one of them.")
    path = workdir / "info.json"
    path.write_text(json.dumps(info))
    return info, path


def download_audio(info_path, workdir):
    """The best audio of the video (or the whole video where the site has no audio-only
    format) into `workdir`."""
    _run([*YTDLP, "--load-info-json", str(info_path), "-f", "bestaudio/best", "-o",
          str(workdir / "audio.%(ext)s")])  # fmt: skip
    found = [p for p in workdir.glob("audio.*") if p.suffix != ".part"]
    if not found:
        raise SystemExit("yt-dlp did not leave the audio where it was asked to.")
    return found[0]


def stem_of(info):
    """A file name from the video's title (or its id)."""
    title = re.sub(r"[^\w\-.,() ]+", "_", info.get("title") or "").strip(" ._")[:80]
    return title or re.sub(r"\W+", "_", str(info.get("id") or "video"))


def _base(code):
    return code.split("-")[0].lower()


def choose_track(info, language):
    """Which of the site's subtitles stand for the transcript: (key, automatic) or None.
    Human subtitles in the audio's language first; else the site's automatic captions, but
    only those in the language actually spoken (the others are machine translations).
    `language`: the audio's (`auto`: the video's own, or the only human subtitles there are)."""
    human = {k: v for k, v in (info.get("subtitles") or {}).items() if k != "live_chat" and v}
    auto = {k: v for k, v in (info.get("automatic_captions") or {}).items() if v}
    spoken = info.get("language")
    want = None if language == "auto" else language
    target = want or spoken or (next(iter(human)) if len({_base(k) for k in human}) == 1 else None)
    if not target:
        return None
    for k in sorted(human, key=len):  # "es" before "es-ES", "es-419"
        if _base(k) == _base(target):
            return k, False
    for k in auto:
        if k.endswith("-orig") and _base(k) == _base(target):
            return k, True
    if spoken and _base(spoken) == _base(target):
        for k in sorted(auto, key=len):
            if _base(k) == _base(target):
                return k, True
    return None


def site_captions(info, info_path, language, workdir):
    """The site's subtitles for the audio's language as WebVTT text: (text, language code,
    kind) or None if it has none that stand for the transcript."""
    track = choose_track(info, language)
    if not track:
        return None
    key, automatic = track
    _run([*YTDLP, "--load-info-json", str(info_path), "--skip-download",
          "--write-auto-subs" if automatic else "--write-subs", "--sub-langs", re.escape(key),
          "--sub-format", "vtt/best", "--convert-subs", "vtt",
          "-o", str(workdir / "subs.%(ext)s")])  # fmt: skip
    found = sorted(workdir.glob("subs*.vtt"))
    if not found:
        return None
    return found[0].read_text(errors="replace"), _base(key), "automatic" if automatic else "human"


# --- a subtitle track in the file ------------------------------------------------------------


def file_captions(path, language):
    """A text subtitle track of the file, in the audio's language (`auto`: the first one), as
    WebVTT text: (text, language code or "und", "embedded") or None. `path` is absolute, so
    it can never pass for an option."""
    path = Path(path).resolve()
    _need("ffprobe", "--captions on a file")
    _need("ffmpeg", "--captions on a file")
    out = _run(["ffprobe", "-v", "error", "-select_streams", "s", "-show_entries",
                "stream=index,codec_name:stream_tags=language", "-of", "json", str(path)])  # fmt: skip
    tracks = []
    for s in json.loads(out).get("streams") or []:
        if s.get("codec_name") not in TEXT_SUBTITLES:
            continue
        tag = ((s.get("tags") or {}).get("language") or "").lower()
        tracks.append((s["index"], ISO639_2.get(tag, tag if len(tag) == 2 else "und")))
    if language != "auto":
        tracks = [t for t in tracks if t[1] == _base(language)]
    if not tracks:
        return None
    index, lang = tracks[0]
    text = _run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", f"0:{index}",
                 "-f", "webvtt", "-"])  # fmt: skip
    return text, lang, "embedded"


# --- from WebVTT to turns --------------------------------------------------------------------

_TIME = re.compile(
    r"(?:(\d+):)?(\d{2}):(\d{2})[.,](\d{3})\s+-->\s+(?:(\d+):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_TAG = re.compile(r"<[^>]*>")
_NOISE = re.compile(r"^(\[[^\]]*\]|\([^)]*\)|[♪♫\s]+)$")  # [Música], (applause), ♪


def _seconds(h, m, s, ms):
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_vtt(text):
    """The lines of a WebVTT file once each: [(start, end, text)]. Rolling captions (YouTube's
    automatic ones repeat the previous line at the top of every cue) and sound tags go."""
    lines, last = [], None
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        rows = block.strip().split("\n")
        for i, row in enumerate(rows):
            if m := _TIME.search(row):
                break
        else:
            continue  # header, NOTE, STYLE
        g = m.groups()
        start, end = _seconds(*g[:4]), _seconds(*g[4:])
        for row in rows[i + 1 :]:
            t = " ".join(html.unescape(_TAG.sub("", row)).split())
            if not t or t == last or _NOISE.match(t):
                continue
            lines.append((start, end, t))
            last = t
    return lines


def to_turns(lines, gap=1.5, sentence=40, longest=80):
    """Caption lines into paragraph-sized turns of one speaker: a new one after a pause, at
    the end of a sentence once it is long enough, or when it gets too long."""
    turns, cur = [], None
    for start, end, text in lines:
        if cur and (
            start - cur["end"] > gap
            or (len(cur["text"].split()) >= sentence and cur["text"][-1] in ".?!…")
            or len(cur["text"].split()) >= longest
        ):
            turns.append(cur)
            cur = None
        if cur is None:
            cur = {"speaker": "speaker_0", "start": start, "end": end, "text": text}
        else:
            cur["end"] = max(cur["end"], end)
            cur["text"] += " " + text
    if cur:
        turns.append(cur)
    return turns


def result(vtt, language, kind, ref, profile, duration=None):
    """A transcription result, shaped like the service's, from captions."""
    turns = to_turns(parse_vtt(vtt))
    if not turns:
        return None
    return {
        "audio": ref,
        "asr": f"captions ({kind})",
        "profile": profile,
        "language": language,
        "duration": duration or turns[-1]["end"],
        "segments": [],
        "words": [],  # no per-word times: captions are timed by line
        "turns": turns,
        "prints": {},
    }
