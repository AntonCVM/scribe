"""Service and client end to end with a fake core (no GPU, no models).

Checks the queue, the protocol and what the client writes to disk; not the transcription.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from tests.test_voices import voice_print
from transcribe_service import cli, core, service


def fake_batch(items, tmp):
    core.print(f"[fake] {len(items)} audios")
    out = []
    for it in items:
        if "broken" in it["audio"]:
            out.append({"audio": it["audio"], "error": "ffmpeg could not read the audio"})
            continue
        is_note = it["profile"] == "note"
        out.append(
            {
                "audio": it["audio"],
                "asr": it["asr"],
                "profile": it["profile"],
                "language": it["language"],
                "duration": 12.0,
                "segments": [] if is_note else [{"start": 0.0, "end": 5.0, "speaker": "speaker_0"}],
                "words": [],
                "turns": [
                    {"speaker": "speaker_0", "start": 0.0, "end": 5.0, "text": "hola qué tal"}
                ],
                "prints": {"speaker_0": voice_print(0)} if it["prints"] else {},
            }
        )
    return out


class WithService(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.project = base / "project"
        self.project.mkdir()
        self.audio = self.project / "meeting.m4a"
        self.audio.write_bytes(b"not real audio")
        env = {
            "TRANSCRIBE_SOCKET": str(base / "run" / "service.sock"),
            "TRANSCRIBE_NO_AUTOSTART": "1",
            "TRANSCRIBE_SHARED_VOICES": str(base / "shared"),
        }
        (base / "run").mkdir()
        self.enterContext(mock.patch.dict(os.environ, env))
        self.enterContext(mock.patch.object(core, "process_batch", fake_batch))
        self.enterContext(mock.patch.object(core, "print", core.print))
        self.enterContext(mock.patch.object(service.correction, "print", print))
        self.enterContext(mock.patch.object(service, "log", lambda *a: None))
        self.enterContext(contextlib.chdir(self.project))
        self.service = service.Service(base / "run")
        self.server = service.Server(os.environ["TRANSCRIBE_SOCKET"], service.Handler)
        self.server.service = self.service
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def start_worker(self):
        threading.Thread(target=self.service.worker, daemon=True).start()

    def run_cli(self, *args):
        """Run `transcribe ARGS` and return (stdout, stderr)."""
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["transcribe", *args]),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            cli.main()
        return out.getvalue(), err.getvalue()

    def test_meeting_writes_to_output_and_returns_only_metadata(self):
        self.start_worker()
        out, err = self.run_cli("run", "meeting.m4a", "--json")
        meta = json.loads(out)
        self.assertEqual(meta["failed"], 0)
        (m,) = meta["files"]
        self.assertEqual((m["speakers"], m["turns"], m["words"]), (1, 1, 3))
        self.assertNotIn("hola", out + err)  # no trace of the content
        self.assertIn("[fake] 1 audios", err)  # the service's progress reaches the client
        d = json.loads((self.project / "output" / "meeting.json").read_text())
        self.assertEqual(d["turns"][0]["text"], "hola qué tal")
        self.assertEqual(d["language"], "es")
        self.assertIn("**Speaker 1**", (self.project / "output" / "meeting.md").read_text())
        self.assertFalse((self.project / "voices").exists())  # without auto no voice is saved
        self.assertEqual(self.service.jobs, {})  # delivered and deleted from the service

    def test_note_goes_to_stdout_and_leaves_no_files(self):
        self.start_worker()
        out, _ = self.run_cli("run", "meeting.m4a", "--profile", "note")
        self.assertEqual(out.strip(), "hola qué tal")
        self.assertEqual([p.name for p in self.project.iterdir()], ["meeting.m4a"])

    def test_no_save_leaves_no_trace(self):
        self.start_worker()
        self.run_cli("voices", "auto", "on")
        before = (self.project / "voices" / "library.json").read_text()
        seen = []
        real = core.process_batch
        with mock.patch.object(
            core, "process_batch", lambda items, tmp: seen.extend(items) or real(items, tmp)
        ):
            out, _ = self.run_cli("run", "meeting.m4a", "--no-save", "--language", "en")
        self.assertIn("**Speaker 1** [00:00:00]: hola qué tal", out)  # with speakers, to stdout
        self.assertTrue(seen[0]["ephemeral"])
        self.assertEqual(seen[0]["language"], "en")
        self.assertFalse(seen[0]["prints"])  # with no known voices, no print is computed
        self.assertFalse((self.project / "output").exists())
        self.assertEqual((self.project / "voices" / "library.json").read_text(), before)
        with self.assertRaises(SystemExit):
            self.run_cli("run", "meeting.m4a", "--no-save", "--minutes")

    def test_automatic_voices_naming_and_propagation(self):
        self.start_worker()
        self.run_cli("voices", "auto", "on")
        self.run_cli("run", "meeting.m4a", "--attendees", "Marta, Luis")
        second = self.project / "second.m4a"
        second.write_bytes(b"x")
        self.run_cli("run", "second.m4a", "--attendees", "Marta, Ana")
        j1, j2 = (self.project / "output" / f"{n}.json" for n in ("meeting", "second"))
        vid = json.loads(j1.read_text())["voices"]["speaker_0"]
        self.assertEqual(json.loads(j2.read_text())["voices"]["speaker_0"], vid)  # same voice
        self.assertIn(f"**{vid}**", j2.with_suffix(".md").read_text())
        out, _ = self.run_cli("voices", "_candidates", vid)
        self.assertEqual(out.split("\t")[0], "Marta")  # from the attendee lists
        out, _ = self.run_cli("voices", "name", vid, "Marta")
        self.assertIn("2 recordings", out)
        for j in (j1, j2):
            self.assertEqual(json.loads(j.read_text())["names"], {"speaker_0": "Marta"})
            self.assertIn("**Marta**", j.with_suffix(".md").read_text())
        self.run_cli("voices", "promote", "Marta")
        out, _ = self.run_cli("voices")
        self.assertIn("shared", out)
        self.assertIn("→ shared:", out)

    def test_a_broken_audio_does_not_sink_the_batch(self):
        self.start_worker()
        broken = self.project / "broken.m4a"
        broken.write_bytes(b"x")
        with self.assertRaises(SystemExit) as end:
            self.run_cli("run", "meeting.m4a", "broken.m4a")
        self.assertEqual(end.exception.code, 1)
        self.assertTrue((self.project / "output" / "meeting.md").exists())
        self.assertFalse((self.project / "output" / "broken.md").exists())

    def test_queue_joint_batch_cancel_and_collect(self):
        params = {"audios": [str(self.audio)], "profile": "meeting", "asr": "dicow"}
        a = cli.job("transcribe", params, wait=False)
        b = cli.job("transcribe", params, wait=False)
        c = cli.job("transcribe", params, wait=False)
        self.assertEqual([j["state"] for j in cli.ask({"op": "queue"})["jobs"]], ["queued"] * 3)
        self.assertTrue(cli.ask({"op": "cancel", "id": c})["cancelled"])
        sizes = []
        real = core.process_batch
        with mock.patch.object(
            core, "process_batch", lambda items, tmp: sizes.append(len(items)) or real(items, tmp)
        ):
            self.start_worker()
            result = cli.job("transcribe", params)  # waits behind the others
        self.assertEqual(sizes[0], 2)  # a and b, queued together, go in a single batch
        self.assertEqual(len(result["audios"]), 1)
        self.assertEqual(cli.ask({"op": "collect", "id": a})["state"], "done")
        self.assertEqual(cli.ask({"op": "collect", "id": a})["state"], "unknown")
        self.assertEqual(cli.ask({"op": "collect", "id": c})["state"], "cancelled")
        out, _ = self.run_cli("run", "--collect", b, "--json")
        self.assertEqual(len(json.loads(out)["files"]), 1)

    def test_the_service_rejects_what_is_not_a_local_file(self):
        for audio in ("https://example.invalid/a.mp3", "relative.m4a", "/does/not/exist.m4a"):
            with self.assertRaises(SystemExit):
                cli.job("transcribe", {"audios": [audio], "profile": "meeting", "asr": "dicow"})

    def test_a_core_failure_arrives_as_an_error(self):
        self.start_worker()

        def fails(items, tmp):
            raise core.CoreError("Only 1.0 GB of VRAM free")

        with mock.patch.object(core, "process_batch", fails), self.assertRaises(SystemExit) as end:
            cli.job("transcribe", {"audios": [str(self.audio)], "profile": "note", "asr": "canary"})
        self.assertIn("VRAM", str(end.exception.code))
        self.assertEqual(list((Path(self.tmp.name) / "run").glob("job-*")), [])

    def test_llm_stage_picks_prompt_language_and_writes_files(self):
        self.start_worker()
        self.run_cli("run", "meeting.m4a", "--language", "en")
        calls = {}

        def fake_correct(turns_by_file, model, seed, auto, lang):
            calls["correct"] = lang
            return {
                k: [dict(t, text="Hola, ¿qué tal?") for t in v] for k, v in turns_by_file.items()
            }, ["Term"]

        def fake_minutes(lines_by_file, model, glossary, lang):
            calls["minutes"] = lang
            return {k: "## Summary\nNothing notable" for k in lines_by_file}

        with (
            mock.patch.object(service.correction, "correct", fake_correct),
            mock.patch.object(service.correction, "write_minutes", fake_minutes),
            mock.patch.object(service.correction, "unload", lambda model: None),
        ):
            self.run_cli("correct", "output/meeting.json", "--minutes")
        self.assertEqual(calls, {"correct": "en", "minutes": "en"})  # not Spanish audio
        out = self.project / "output"
        self.assertIn("Hola, ¿qué tal?", (out / "meeting.corrected.md").read_text())
        self.assertTrue((out / "meeting.minutes.md").read_text().startswith("# Minutes: meeting"))
        self.assertEqual((out / "glossary.txt").read_text(), "Term\n")


if __name__ == "__main__":
    unittest.main()
