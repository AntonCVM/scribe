"""Service and client end to end with a fake core (no GPU, no models).

Checks the queue, the protocol and what the client writes to disk; not the transcription.
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from scribe import cli, core, protocol, service
from tests.test_voices import voice_print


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
                # `auto` stands for the detection: this fake always "hears" Spanish
                "language": "es" if it["language"] == "auto" else it["language"],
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


class ServiceFixture(unittest.TestCase):
    """A service on a Unix socket in a temporary folder, a project folder with an audio."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.project = base / "project"
        self.project.mkdir()
        self.audio = self.project / "meeting.m4a"
        self.audio.write_bytes(b"not real audio")
        env = {
            "SCRIBE_SOCKET": str(base / "run" / "service.sock"),
            "SCRIBE_NO_AUTOSTART": "1",
            "SCRIBE_SHARED_VOICES": str(base / "shared"),
            "SCRIBE_TOKEN_FILE": str(base / "no-token"),
            "XDG_RUNTIME_DIR": str(base / "run"),
        }
        (base / "run").mkdir()
        self.enterContext(mock.patch.dict(os.environ, env))
        for v in ("SCRIBE_HOST", "SCRIBE_TOKEN"):  # the caller's shell must not leak in
            os.environ.pop(v, None)
        self.enterContext(mock.patch.object(core, "process_batch", fake_batch))
        self.enterContext(mock.patch.object(core, "print", core.print))
        self.enterContext(mock.patch.object(core, "check_cancelled", core.check_cancelled))
        self.enterContext(mock.patch.object(service.correction, "check_cancelled", lambda: None))
        self.enterContext(mock.patch.object(service.correction, "print", print))
        self.enterContext(mock.patch.object(service, "log", lambda *a: None))
        self.enterContext(contextlib.chdir(self.project))
        self.service = service.Service(base / "run")
        self.server = service.UnixServer(os.environ["SCRIBE_SOCKET"], service.Handler)
        self.server.service = self.service
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def params(self, profile="meeting", asr="dicow"):
        """A transcribe job's parameters, with a fresh upload of the test audio."""
        audio = {"upload": cli.send_audio(self.audio), "ref": str(self.audio)}
        return {"audios": [audio], "profile": profile, "asr": asr}

    def start_worker(self):
        threading.Thread(target=self.service.worker, daemon=True).start()

    def run_cli(self, *args):
        """Run `scribe ARGS` and return (stdout, stderr)."""
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["scribe", *args]),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            cli.main()
        return out.getvalue(), err.getvalue()

    def wait_state(self, id_, state):
        for _ in range(500):
            if any(j["id"] == id_ and j["state"] == state for j in cli.queue()):
                return
            time.sleep(0.01)
        self.fail(f"{id_} never got to {state}")

    def wait_no_jobs(self):
        """The service deletes a job just after sending its result: the client can get here first."""
        for _ in range(500):
            if not self.service.jobs:
                return
            time.sleep(0.01)
        self.fail(f"jobs left in the service: {list(self.service.jobs)}")

    def blocking_batch(self, go):
        """A batch that keeps asking whether to go on until `go` is set (or 5 s)."""

        def batch(items, tmp):
            limit = time.time() + 5
            while not go.is_set() and time.time() < limit:
                core.check_cancelled()
                time.sleep(0.01)
            return fake_batch(items, tmp)

        return batch


class WithService(ServiceFixture):
    def test_meeting_writes_to_output_and_returns_only_metadata(self):
        self.start_worker()
        out, err = self.run_cli("meeting", "meeting.m4a", "--meta-only")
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
        self.wait_no_jobs()  # delivered and deleted from the service

    def test_note_goes_to_stdout_and_leaves_no_files(self):
        self.start_worker()
        out, _ = self.run_cli("note", "meeting.m4a")
        self.assertEqual(out.strip(), "hola qué tal")
        self.assertEqual([p.name for p in self.project.iterdir()], ["meeting.m4a"])
        out, _ = self.run_cli("note", "meeting.m4a", "-o", "notes")  # unless told where
        self.assertEqual(out, "")
        self.assertTrue((self.project / "notes" / "meeting.md").exists())

    def test_to_stdout_leaves_no_trace(self):
        self.start_worker()
        self.run_cli("voices", "auto", "on")
        before = (self.project / "voices" / "library.json").read_text()
        seen, names = [], []
        real, upload = core.process_batch, protocol.upload
        with (
            mock.patch.object(
                core, "process_batch", lambda items, tmp: seen.extend(items) or real(items, tmp)
            ),
            mock.patch.object(
                protocol, "upload", lambda path, name: names.append(name) or upload(path, name)
            ),
        ):
            out, err = self.run_cli("meeting", "meeting.m4a", "-o", "-", "-l", "en")
        self.assertIn("**Speaker 1** [00:00:00]: hola qué tal", out)  # with speakers, to stdout
        self.assertTrue(out.startswith("# meeting\n"))  # its name, kept by the client
        self.assertEqual(names, ["audio.m4a"])  # the service is not told the file's name
        self.assertNotIn("meeting.m4a", err)
        self.assertTrue(seen[0]["ephemeral"])
        self.assertEqual(seen[0]["language"], "en")
        self.assertFalse(seen[0]["prints"])  # with no known voices, no print is computed
        self.assertFalse((self.project / "output").exists())
        self.assertEqual((self.project / "voices" / "library.json").read_text(), before)
        for wrong in (["-o", "-", "--meta-only"], ["--format", "json"]):
            with self.assertRaises(SystemExit):
                self.run_cli("meeting", "meeting.m4a", *wrong)

    def test_formats_and_the_llm_stage_to_stdout(self):
        self.start_worker()
        out, _ = self.run_cli("meeting", "meeting.m4a", "-o", "-", "-f", "text")
        self.assertEqual(out.strip(), "hola qué tal")  # a single speaker: no labels
        out, _ = self.run_cli("note", "meeting.m4a", "-f", "json")
        d = json.loads(out)
        self.assertEqual((d["profile"], d["language"]), ("note", "es"))
        self.assertEqual(d["turns"][0]["text"], "hola qué tal")

        sent = []

        def fake_correct(turns_by_file, model, seed, auto, lang):
            sent.extend(turns_by_file)
            return {
                k: [dict(t, text="Hola, ¿qué tal?") for t in v] for k, v in turns_by_file.items()
            }, []

        def fake_minutes(lines_by_file, model, glossary, lang):
            return {k: "## Summary\n" + lines_by_file[k][0] for k in lines_by_file}

        with (
            mock.patch.object(service.correction, "correct", fake_correct),
            mock.patch.object(service.correction, "write_minutes", fake_minutes),
            mock.patch.object(service.correction, "unload", lambda model: None),
        ):
            out, _ = self.run_cli("note", "meeting.m4a", "-c")
            self.assertEqual(out.strip(), "Hola, ¿qué tal?")  # the correction, in memory
            out, _ = self.run_cli("meeting", "meeting.m4a", "-o", "-", "-cm")
        self.assertTrue(out.startswith("# Acta: meeting"))  # the most finished: the minutes
        self.assertEqual(sent, ["audio-1", "audio-1"])  # the service is never told the name
        self.assertIn("Hola, ¿qué tal?", out)  # written from the correction
        self.assertEqual([p.name for p in self.project.iterdir()], ["meeting.m4a"])

    def test_audio_from_standard_input(self):
        self.start_worker()
        piped = mock.Mock(buffer=io.BytesIO(b"piped audio"), isatty=lambda: False)
        with mock.patch.object(sys, "stdin", piped):
            out, _ = self.run_cli("note", "-")
        self.assertEqual(out.strip(), "hola qué tal")
        run = Path(self.tmp.name) / "run"
        self.assertEqual(list(run.glob("scribe-stdin-*")), [])  # the spooled copy is gone
        tty = mock.Mock(isatty=lambda: True)
        with mock.patch.object(sys, "stdin", tty), self.assertRaises(SystemExit):
            self.run_cli("note", "-")  # nothing piped in
        with self.assertRaises(SystemExit):
            self.run_cli("note", "-", "-")

    def test_collecting_a_job_sent_to_stdout_writes_nothing(self):
        self.start_worker()
        for command in (["meeting", "meeting.m4a", "-o", "-"], ["note", "meeting.m4a"]):
            out, _ = self.run_cli(*command, "--no-wait")
            id_ = out.strip()
            self.wait_state(id_, "done")
            out, _ = self.run_cli("collect", id_, "-o", "elsewhere")  # it was sent to stdout
            self.assertIn("hola qué tal", out)
            self.assertFalse((self.project / "output").exists())
            self.assertFalse((self.project / "elsewhere").exists())

    def test_completion_helpers_stay_out_of_the_help(self):
        out, _ = io.StringIO(), None
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            cli.build_parser().parse_args(["voices", "--help"])
        self.assertNotIn("_voices", out.getvalue())
        self.assertNotIn("_candidates", out.getvalue())

    def test_automatic_voices_naming_and_propagation(self):
        self.start_worker()
        self.run_cli("voices", "auto", "on")
        self.run_cli("meeting", "meeting.m4a", "--attendees", "Marta, Luis")
        second = self.project / "second.m4a"
        second.write_bytes(b"x")
        self.run_cli("meeting", "second.m4a", "--attendees", "Marta, Ana")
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
            self.run_cli("meeting", "meeting.m4a", "broken.m4a")
        self.assertEqual(end.exception.code, 1)
        self.assertTrue((self.project / "output" / "meeting.md").exists())
        self.assertFalse((self.project / "output" / "broken.md").exists())

    def test_queue_joint_batch_cancel_and_collect(self):
        a = cli.job("transcribe", self.params(), wait=False)
        b = cli.job("transcribe", self.params(), wait=False)
        c = cli.job("transcribe", self.params(), wait=False)
        self.assertEqual([j["state"] for j in cli.queue()], ["queued"] * 3)
        self.assertTrue(cli.cancel(c)["cancelled"])
        sizes = []
        real = core.process_batch
        with mock.patch.object(
            core, "process_batch", lambda items, tmp: sizes.append(len(items)) or real(items, tmp)
        ):
            self.start_worker()
            result = cli.job("transcribe", self.params())  # waits behind the others
        self.assertEqual(sizes[0], 2)  # a and b, queued together, go in a single batch
        self.assertEqual(len(result["audios"]), 1)
        self.assertEqual(cli.collect(a)["state"], "done")
        self.assertEqual(cli.collect(a)["state"], "unknown")
        self.assertEqual(cli.collect(c)["state"], "cancelled")
        out, _ = self.run_cli("collect", b, "--meta-only")
        self.assertEqual(len(json.loads(out)["files"]), 1)

    def test_cancel_a_running_job(self):
        go = threading.Event()
        with mock.patch.object(core, "process_batch", self.blocking_batch(go)):
            self.start_worker()
            a = cli.job("transcribe", self.params(), wait=False)
            self.wait_state(a, "running")
            out, _ = self.run_cli("cancel", a)
            self.assertIn("cancelling", out)
            self.wait_state(a, "cancelled")
        self.assertEqual(cli.collect(a)["state"], "cancelled")
        self.assertEqual(list((Path(self.tmp.name) / "run").glob("job-*")), [])
        go.set()
        result = cli.job("transcribe", self.params())  # the next job is not affected
        self.assertEqual(len(result["audios"]), 1)
        with self.assertRaises(SystemExit):
            self.run_cli("cancel", a)  # already gone

    def test_cancelling_one_job_of_a_joint_batch_lets_the_others_finish(self):
        go = threading.Event()
        a = cli.job("transcribe", self.params(), wait=False)
        b = cli.job("transcribe", self.params(), wait=False)
        with mock.patch.object(core, "process_batch", self.blocking_batch(go)):
            self.start_worker()
            self.wait_state(a, "running")
            self.assertEqual(cli.cancel(a)["was"], "running")
            self.wait_state(a, "cancelling")
            go.set()
            self.wait_state(b, "done")
        self.assertEqual(cli.collect(a)["state"], "cancelled")
        self.assertEqual(cli.collect(b)["state"], "done")

    def test_a_job_only_takes_uploads_and_each_one_once(self):
        mine = self.params()
        for audios in (
            [str(self.audio)],  # a path: the service reads nothing of the client's disk
            [{"upload": "0123abcd", "ref": "x"}],  # an upload that does not exist
            mine["audios"] * 2,  # the same upload twice
        ):
            with self.assertRaises(SystemExit):
                cli.job("transcribe", {**mine, "audios": audios}, wait=False)
        cli.job("transcribe", mine, wait=False)
        with self.assertRaises(SystemExit):
            cli.job("transcribe", mine, wait=False)  # already used by the job before

    def test_a_core_failure_arrives_as_an_error(self):
        self.start_worker()

        def fails(items, tmp):
            raise core.CoreError("Only 1.0 GB of VRAM free")

        with mock.patch.object(core, "process_batch", fails), self.assertRaises(SystemExit) as end:
            cli.job("transcribe", self.params(profile="note", asr="canary"))
        self.assertIn("VRAM", str(end.exception.code))
        self.assertEqual(list((Path(self.tmp.name) / "run").glob("job-*")), [])

    def test_llm_stage_picks_prompt_language_and_writes_files(self):
        self.start_worker()
        self.run_cli("meeting", "meeting.m4a", "-l", "en")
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
            self.run_cli("refine", "output/meeting.json", "-cm")
        self.assertEqual(calls, {"correct": "en", "minutes": "en"})  # not Spanish audio
        out = self.project / "output"
        self.assertIn("Hola, ¿qué tal?", (out / "meeting.corrected.md").read_text())
        self.assertTrue((out / "meeting.minutes.md").read_text().startswith("# Minutes: meeting"))
        self.assertEqual((out / "glossary.txt").read_text(), "Term\n")

    def test_translation_then_minutes_in_that_language(self):
        self.start_worker()
        self.run_cli("meeting", "meeting.m4a")
        calls = {}

        def fake_translate(turns_by_file, target, model, glossary):
            calls["translate"] = (target, list(glossary))
            return {k: [dict(t, text="salut ça va") for t in v] for k, v in turns_by_file.items()}

        def fake_minutes(lines_by_file, model, glossary, lang):
            calls["minutes"] = (lang, lines_by_file["meeting"])
            return {k: "## Résumé\nRien" for k in lines_by_file}

        j = self.project / "output" / "meeting.json"
        d = json.loads(j.read_text())
        d["glossary"] = ["Vega"]  # from an earlier correction
        cli.save_json(j, d)
        with (
            mock.patch.object(service.correction, "translate", fake_translate),
            mock.patch.object(service.correction, "write_minutes", fake_minutes),
            mock.patch.object(service.correction, "unload", lambda model: None),
        ):
            self.run_cli("refine", "output/meeting.json", "--translate", "fr", "--minutes")
        self.assertEqual(calls["translate"], ("fr", ["Vega"]))
        self.assertEqual(calls["minutes"][0], "fr")
        self.assertIn("salut ça va", calls["minutes"][1][0])  # minutes from the translation
        out = self.project / "output"
        self.assertIn("**Speaker 1** [00:00:00]: salut ça va", (out / "meeting.fr.md").read_text())
        self.assertFalse((out / "meeting.corrected.md").exists())
        self.assertTrue((out / "meeting.minutes.md").read_text().startswith("# Compte rendu:"))
        d = json.loads(j.read_text())
        self.assertEqual(d["translations"]["fr"][0]["text"], "salut ça va")
        self.assertEqual(d["turns"][0]["text"], "hola qué tal")  # the original stays
        with self.assertRaises(SystemExit):
            self.run_cli("refine", "output/meeting.json", "-t", "French")
        with self.assertRaises(SystemExit):
            self.run_cli("refine", "output/meeting.json")  # nothing to do

    def test_summary_to_stdout_and_to_files(self):
        self.start_worker()
        calls = []

        def fake_summary(lines_by_file, model, glossary, lang):
            calls.append((list(lines_by_file), lang))
            return {k: "Saludan." for k in lines_by_file}

        def fake_minutes(lines_by_file, model, glossary, lang):
            return {k: "## Resumen\nNada destacable" for k in lines_by_file}

        with (
            mock.patch.object(service.correction, "write_summary", fake_summary),
            mock.patch.object(service.correction, "write_minutes", fake_minutes),
            mock.patch.object(service.correction, "unload", lambda model: None),
        ):
            out, _ = self.run_cli("note", "meeting.m4a", "-s")
            self.assertEqual(out.strip(), "Saludan.")  # plain text: no title
            out, _ = self.run_cli("meeting", "meeting.m4a", "-o", "-", "-sm")
            self.assertTrue(out.startswith("# Resumen: meeting\n\nSaludan."))  # summary first
            self.assertIn("# Acta: meeting", out)
            out, _ = self.run_cli("note", "meeting.m4a", "-s", "-f", "json")
            self.assertEqual(json.loads(out)["summary"], "Saludan.")
            self.assertEqual([p.name for p in self.project.iterdir()], ["meeting.m4a"])
            self.run_cli("meeting", "meeting.m4a")
            self.run_cli("refine", "output/meeting.json", "-s")
        self.assertEqual(calls[0], (["audio-1"], "es"))  # no name to the service
        summary = self.project / "output" / "meeting.summary.md"
        self.assertEqual(summary.read_text(), "# Resumen: meeting\n\nSaludan.\n")
        self.assertFalse((self.project / "output" / "meeting.minutes.md").exists())


class OverTheNetwork(ServiceFixture):
    """The same service, also on TCP with tokens: what another machine (or VM) would use."""

    LAPTOP, VM = "a" * 40, "b" * 40

    def setUp(self):
        super().setUp()
        self.tcp = service.bind_tcp(("127.0.0.1", 0), {self.LAPTOP: "laptop", self.VM: "vm"})
        self.tcp.service = self.service
        threading.Thread(target=self.tcp.serve_forever, daemon=True).start()
        self.addCleanup(self.tcp.server_close)
        self.addCleanup(self.tcp.shutdown)
        self.address = f"127.0.0.1:{self.tcp.server_address[1]}"

    def as_client(self, token):
        """From here on the client talks TCP, with this token (None: without one)."""
        os.environ["SCRIBE_HOST"] = self.address
        os.environ.pop("SCRIBE_TOKEN", None)
        if token:
            os.environ["SCRIBE_TOKEN"] = token

    def as_local(self):
        os.environ.pop("SCRIBE_HOST", None)
        os.environ.pop("SCRIBE_TOKEN", None)

    def test_without_a_valid_token_nothing_is_accepted(self):
        for token in (None, "c" * 40):
            self.as_client(token)
            with self.assertRaises(SystemExit) as end:
                self.run_cli("meeting", "meeting.m4a")
            self.assertIn("token", str(end.exception.code))
            self.assertEqual(protocol.call("GET", "/v1/health")[0], 200)  # health is public
            self.assertEqual(protocol.call("GET", "/v1/jobs")[0], 401)
        self.assertEqual(self.service.uploads, {})

    def test_a_remote_run_writes_on_the_client_and_the_service_never_sees_its_paths(self):
        self.start_worker()
        seen = []
        real = core.process_batch
        self.as_client(self.LAPTOP)
        with mock.patch.object(
            core, "process_batch", lambda items, tmp: seen.extend(items) or real(items, tmp)
        ):
            out, _ = self.run_cli("meeting", "meeting.m4a", "--meta-only")
        self.assertEqual(json.loads(out)["failed"], 0)
        d = json.loads((self.project / "output" / "meeting.json").read_text())
        self.assertEqual(d["audio"], str(self.audio))  # the client remembers its own path
        self.assertFalse(seen[0]["audio"].startswith(str(self.project)))  # a copy it was sent
        self.assertEqual(list((Path(self.tmp.name) / "run").glob("job-*")), [])  # and deleted

    def test_each_token_sees_only_its_own_jobs(self):
        self.as_client(self.LAPTOP)
        id_ = cli.job("transcribe", self.params(), wait=False)
        theirs = cli.send_audio(self.audio)
        self.as_client(self.VM)
        self.assertEqual(cli.queue(), [])
        self.assertFalse(cli.cancel(id_)["cancelled"])
        self.assertEqual(cli.collect(id_)["state"], "unknown")
        self.assertEqual(protocol.call("POST", "/v1/stop")[0], 403)  # only the owner stops it
        with self.assertRaises(SystemExit):  # nor can it use another client's upload
            cli.job("transcribe", {**self.params(), "audios": [{"upload": theirs}]}, wait=False)
        self.as_local()  # the machine's owner sees everything, and whose it is
        (job,) = [j for j in cli.queue() if j["id"] == id_]
        self.assertEqual(job["owner"], "laptop")

    def test_requests_from_web_pages_are_refused(self):
        for client in (lambda: self.as_client(self.LAPTOP), self.as_local):
            client()
            for path in ("/v1/health", "/v1/jobs"):
                status, _ = protocol.call("GET", path, headers={"Origin": "https://evil.example"})
                self.assertEqual(status, 403)

    def test_an_unused_upload_expires(self):
        upload = cli.send_audio(self.audio)
        run = Path(self.tmp.name) / "run"
        self.assertEqual(len(list(run.glob("job-up-*"))), 1)
        self.service.uploads[upload].created -= service.UPLOAD_EXPIRY_S + 1
        with self.service.cond:
            self.service._housekeeping()
        self.assertEqual(self.service.uploads, {})
        self.assertEqual(list(run.glob("job-*")), [])


class Addresses(unittest.TestCase):
    def test_addresses(self):
        parse = protocol.parse_address
        self.assertEqual(parse("unix:/run/s.sock"), ("unix", Path("/run/s.sock")))
        self.assertEqual(parse("/run/s.sock"), ("unix", Path("/run/s.sock")))
        self.assertEqual(parse("http://100.64.0.1:8765/"), ("tcp", ("100.64.0.1", 8765)))
        self.assertEqual(parse("[::1]:8765"), ("tcp", ("::1", 8765)))
        self.assertEqual(parse(":8765"), ("tcp", ("127.0.0.1", 8765)))
        with self.assertRaises(ValueError):
            parse("somehost")

    def test_a_tokens_file_others_can_read_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "tokens"
            f.write_text(f"# clients\nlaptop {'x' * 40}\n")
            f.chmod(0o644)
            with self.assertRaises(SystemExit):
                protocol.read_tokens(f)
            f.chmod(0o600)
            self.assertEqual(protocol.read_tokens(f), {"x" * 40: "laptop"})
            f.write_text("laptop short\n")
            with self.assertRaises(SystemExit):
                protocol.read_tokens(f)


class Translation(unittest.TestCase):
    def test_prompts_for_another_language(self):
        p = service.correction.prompts_for("fr")
        self.assertIn("into\nFrench.", p["translate"])
        self.assertIn("Write in French", p["minutes"])
        self.assertFalse(any("{language}" in v for v in p.values()))
        self.assertIs(service.correction.prompts_for("es"), service.correction.PROMPTS["es"])

    def test_turns_keep_speaker_and_time_and_failures_keep_the_original(self):
        turns = [
            {"speaker": "speaker_0", "start": 0.0, "end": 1.0, "text": "hola"},
            {"speaker": "speaker_1", "start": 1.0, "end": 2.0, "text": "adiós"},
        ]

        def fake_chat(host, model, system, user, schema, field):
            if "adiós" in user and "hola" in user:
                raise ValueError("bad block")  # the block is split and retried turn by turn
            if "adiós" in user:
                raise ValueError("bad turn")
            return ["1. [speaker_0] hello"]

        with (
            mock.patch.object(service.correction, "_chat", fake_chat),
            mock.patch.object(service.correction, "print", lambda *a: None),
        ):
            out = service.correction.translate({"m": turns}, "en")["m"]
        self.assertEqual([t["text"] for t in out], ["hello", "adiós"])
        self.assertEqual([t["speaker"] for t in out], ["speaker_0", "speaker_1"])
        self.assertEqual(turns[0]["text"], "hola")  # the input is not modified


class Summary(unittest.TestCase):
    def test_short_goes_straight_to_the_summary_and_long_through_notes(self):
        c = service.correction
        seen = []

        def fake_chat(host, model, system, user):
            seen.append("summary" if system.startswith(c.PROMPTS["es"]["summary"]) else "notes")
            return "ok"

        with mock.patch.object(c, "_chat_text", fake_chat):
            self.assertEqual(c.write_summary({"a": ["[00:00:00] Speaker 1: hola"]}), {"a": "ok"})
            self.assertEqual(seen, ["summary"])
            seen.clear()
            long_ = [f"[00:00:{i:02d}] Speaker 1: " + "palabra " * 50 for i in range(4)]
            c.write_summary({"a": long_}, max_words=100)
        self.assertEqual(seen, ["notes", "notes", "summary"])

    def test_prompts_in_another_language(self):
        self.assertIn("Write in French", service.correction.prompts_for("fr")["summary"])


class StopChildren(unittest.TestCase):
    def test_the_whole_process_group_is_stopped(self):
        # like `uv run python …`: a parent whose child would survive a plain terminate()
        process = subprocess.Popen(["bash", "-c", "sleep 30 & wait"], start_new_session=True)
        core._children.add(process)
        core.stop_children()
        self.assertIsNotNone(process.returncode)
        self.assertEqual(core._children, set())
        with self.assertRaises(ProcessLookupError):
            os.killpg(process.pid, 0)  # nobody left in the group


if __name__ == "__main__":
    unittest.main()


class LanguageChunks(unittest.TestCase):
    def test_the_longest_speech_first_in_short_pieces(self):
        segments = [
            {"start": 0.0, "end": 3.0, "speaker": "speaker_0"},
            {"start": 5.0, "end": 30.0, "speaker": "speaker_1"},
            {"start": 31.0, "end": 31.4, "speaker": "speaker_0"},
        ]
        self.assertEqual(
            core.speech_chunks(segments, 40.0),
            [(5.0, 15.0), (15.0, 25.0), (25.0, 30.0), (0.0, 3.0)],
        )
        self.assertEqual(core.speech_chunks([], 4.0), [(0.0, 4.0)])  # nobody: the start
