"""Links and captions: the WebVTT parser, which subtitles stand for the transcript, and the
client end to end with fake yt-dlp, ffprobe and ffmpeg on the PATH (no network)."""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from scribe import protocol, sources
from tests.test_service import ServiceFixture

# YouTube's automatic captions: every cue repeats the previous line, with word timings.
ROLLING = """WEBVTT
Kind: captions
Language: es

00:00:00.000 --> 00:00:02.000 align:start position:0%
hola<00:00:00.500><c> qué</c><00:00:01.000><c> tal</c>

00:00:02.000 --> 00:00:02.010 align:start position:0%
hola qué tal
\x20

00:00:02.010 --> 00:00:04.000 align:start position:0%
hola qué tal
muy<00:00:02.500><c> bien</c>

00:00:04.000 --> 00:00:04.010
muy bien
[Música]

00:00:08.000 --> 00:00:09.000
y &amp; después
"""


class Parse(unittest.TestCase):
    def test_rolling_captions_come_out_once_and_pauses_split_turns(self):
        lines = sources.parse_vtt(ROLLING)
        self.assertEqual([t for _, _, t in lines], ["hola qué tal", "muy bien", "y & después"])
        turns = sources.to_turns(lines)
        self.assertEqual([t["text"] for t in turns], ["hola qué tal muy bien", "y & después"])
        self.assertEqual((turns[1]["start"], turns[1]["end"]), (8.0, 9.0))

    def test_long_speech_is_cut_at_a_sentence_end(self):
        lines = [(i, i + 1, "una frase de diez palabras que no se acaba nunca.") for i in range(6)]
        turns = sources.to_turns(lines, sentence=20)
        self.assertEqual([len(t["text"].split()) for t in turns], [20, 20, 20])

    def test_links_only_http(self):
        self.assertTrue(sources.is_url("https://youtu.be/abc"))
        for no in ("meeting.m4a", "-", "file:///etc/passwd", "--exec=x", "https://a b"):
            self.assertFalse(sources.is_url(no), no)

    def test_stem_from_the_title(self):
        self.assertEqual(sources.stem_of({"title": "../¿Qué? Charla: 2024/05", "id": "x"}),
                         "Qué_ Charla_ 2024_05")  # fmt: skip
        self.assertEqual(sources.stem_of({"title": "///", "id": "abc-1"}), "abc_1")


class Track(unittest.TestCase):
    def test_human_subtitles_first(self):
        info = {
            "language": "es",
            "subtitles": {"live_chat": [{}], "es-ES": [{}], "en": [{}]},
            "automatic_captions": {"es-orig": [{}]},
        }
        self.assertEqual(sources.choose_track(info, "auto"), ("es-ES", False))
        self.assertEqual(sources.choose_track(info, "en"), ("en", False))

    def test_automatic_ones_only_in_the_language_spoken(self):
        info = {"language": "en", "automatic_captions": {"en-orig": [{}], "en": [{}], "es": [{}]}}
        self.assertEqual(sources.choose_track(info, "auto"), ("en-orig", True))
        self.assertIsNone(sources.choose_track(info, "es"))  # a machine translation
        no_orig = {"language": "en", "automatic_captions": {"en": [{}], "es": [{}]}}
        self.assertEqual(sources.choose_track(no_orig, "auto"), ("en", True))
        self.assertIsNone(sources.choose_track({"automatic_captions": {"en": [{}]}}, "auto"))


INFO = {
    "id": "abc123",
    "title": "Una charla: prueba",
    "duration": 9.0,
    "language": "es",
    "subtitles": {},
    "automatic_captions": {"es-orig": [{"ext": "vtt"}]},
}

FAKE_YTDLP = """
args = sys.argv[1:]
log("yt-dlp", args)
url = args[-1]
if "--dump-single-json" in args:
    if url.endswith("/list"):
        print(json.dumps({"_type": "playlist", "entries": []}))
    else:
        print(os.environ["FAKE_INFO"])
    sys.exit(0)
out = args[args.index("-o") + 1]
if "--skip-download" in args:
    key = args[args.index("--sub-langs") + 1].replace("\\\\", "")
    open(out.replace("%(ext)s", key + ".vtt"), "w").write(os.environ["FAKE_VTT"])
else:
    open(out.replace("%(ext)s", "m4a"), "wb").write(b"downloaded audio")
"""

FAKE_FFPROBE = """
log("ffprobe", sys.argv[1:])
subs = "subs" in sys.argv[-1]
print(json.dumps({"streams": [{"index": 2, "codec_name": "subrip", "tags": {"language": "spa"}}]
                  if subs else []}))
"""

FAKE_FFMPEG = """
log("ffmpeg", sys.argv[1:])
print(os.environ["FAKE_VTT"])
"""


class Links(ServiceFixture):
    def setUp(self):
        super().setUp()
        base = Path(self.tmp.name)
        bin_ = base / "bin"
        bin_.mkdir()
        self.log = base / "tools.log"
        head = (
            f"#!{sys.executable}\nimport json, os, sys\n"
            "def log(tool, args):\n"
            "    with open(os.environ['FAKE_LOG'], 'a') as f:\n"
            "        f.write(json.dumps([tool, args]) + '\\n')\n"
        )
        for name, body in (("yt-dlp", FAKE_YTDLP), ("ffprobe", FAKE_FFPROBE),
                           ("ffmpeg", FAKE_FFMPEG)):  # fmt: skip
            (bin_ / name).write_text(head + body)
            (bin_ / name).chmod(0o755)
        env = {
            "PATH": f"{bin_}{os.pathsep}{os.environ.get('PATH', '')}",
            "FAKE_LOG": str(self.log),
            "FAKE_INFO": json.dumps(INFO),
            "FAKE_VTT": ROLLING,
        }
        self.enterContext(mock.patch.dict(os.environ, env))
        self.uploads = []
        upload = protocol.upload
        self.enterContext(
            mock.patch.object(
                protocol, "upload", lambda p, n: self.uploads.append(n) or upload(p, n)
            )
        )
        self.start_worker()

    def calls(self, tool):
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        return [args for t, args in map(json.loads, lines) if t == tool]

    def left_behind(self):
        return list((Path(self.tmp.name) / "run").glob("scribe-*"))

    def test_captions_of_a_link_need_no_service(self):
        out, err = self.run_cli("note", "https://example.com/v", "--captions")
        self.assertEqual(out.strip(), "hola qué tal muy bien\ny & después")
        self.assertEqual(self.uploads, [])  # nothing went to the GPU
        self.assertEqual(self.service.jobs, {})
        self.assertIn("[captions] Una charla_ prueba: automatic, es", err)
        dl = self.calls("yt-dlp")
        self.assertEqual(dl[0][-1], "https://example.com/v")
        self.assertTrue(all("--ignore-config" in a for a in dl))
        self.assertIn("--", dl[0])  # the link can never pass for an option
        self.assertIn("--write-auto-subs", dl[1])
        self.assertEqual([p.name for p in self.project.iterdir()], ["meeting.m4a"])
        self.assertEqual(self.left_behind(), [])

    def test_a_link_is_downloaded_and_named_after_its_title(self):
        out, _ = self.run_cli("note", "https://example.com/v")  # to stdout: no name
        self.assertEqual(out.strip(), "hola qué tal")
        self.assertEqual(self.uploads, ["audio.m4a"])
        self.run_cli("meeting", "https://example.com/v")  # to files: the title
        d = json.loads((self.project / "output" / "Una charla_ prueba.json").read_text())
        self.assertEqual(d["audio"], "https://example.com/v")
        self.assertEqual(d["turns"][0]["text"], "hola qué tal")
        self.assertEqual(self.left_behind(), [])

    def test_without_captions_in_that_language_it_is_transcribed(self):
        out, err = self.run_cli("note", "https://example.com/v", "--captions", "-l", "en")
        self.assertIn("[captions] Una charla_ prueba: none", err)
        self.assertEqual(out.strip(), "hola qué tal")  # from the (fake) ASR
        self.assertEqual(len(self.uploads), 1)

    def test_a_subtitle_track_in_the_file(self):
        (self.project / "subs.mkv").write_bytes(b"video")
        out, _ = self.run_cli("meeting", "subs.mkv", "meeting.m4a", "--captions", "-o", "-")
        self.assertIn("# subs\n", out)
        self.assertIn("**Speaker 1** [00:00:08]: y & después", out)
        self.assertIn("# meeting\n", out)  # no subtitles: transcribed, in its place
        self.assertEqual(self.uploads, ["audio.m4a"])
        self.assertIn("0:2", self.calls("ffmpeg")[0])  # the track ffprobe found

    def test_refused(self):
        with self.assertRaises(SystemExit) as end:
            self.run_cli("note", "https://example.com/list")
        self.assertIn("a list", str(end.exception.code))
        with self.assertRaises(SystemExit):
            self.run_cli("note", "https://example.com/v", "--captions", "--no-wait")
        self.assertEqual(self.left_behind(), [])


if __name__ == "__main__":
    unittest.main()
