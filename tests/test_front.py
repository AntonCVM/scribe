"""Behind a front (a sandbox's filter), and with the LLM stage in the client."""

import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
import types
import unittest
from unittest import mock

from scribe import cli, core, correction, service
from tests.test_service import ServiceFixture


class BehindAFront(ServiceFixture):
    def setUp(self):
        super().setUp()
        self.tcp = service.bind_tcp(("127.0.0.1", 0), None)
        self.tcp.front, self.tcp.service = True, self.service
        threading.Thread(target=self.tcp.serve_forever, daemon=True).start()
        self.addCleanup(self.tcp.server_close)
        self.addCleanup(self.tcp.shutdown)

    def ask(self, who, method, path, body=b"{}"):
        c = http.client.HTTPConnection(*self.tcp.server_address, timeout=5)
        self.addCleanup(c.close)
        c.request(method, path, body, {"X-Scribe-Client": who} if who else {})
        r = c.getresponse()
        return r.status, json.loads(r.read())

    def test_each_client_sees_only_its_own(self):
        _, up = self.ask("one", "PUT", "/v1/uploads?name=a.m4a", b"audio")
        job = {
            "type": "transcribe",
            "params": {"audios": [up], "profile": "note", "asr": "canary"},
        }
        body = json.dumps(job).encode()
        self.assertEqual(self.ask("two", "POST", "/v1/jobs", body)[0], 400)  # not its upload
        status, sent = self.ask("one", "POST", "/v1/jobs", body)
        self.assertEqual(status, 200)
        # `local` is the Unix socket's: a front cannot make anyone the owner
        for who in ("two", "local", None):
            self.assertEqual(self.ask(who, "GET", "/v1/jobs")[1], {"jobs": []})
            self.assertEqual(self.ask(who, "DELETE", f"/v1/jobs/{sent['id']}")[0], 404)
            self.assertEqual(self.ask(who, "POST", "/v1/stop")[0], 403)
        self.assertEqual(len(self.ask("one", "GET", "/v1/jobs")[1]["jobs"]), 1)

    def test_only_on_loopback(self):
        for bad in ("0.0.0.0:9", "192.0.2.1:9", "/run/x.sock"):
            with mock.patch.dict(os.environ, {"SCRIBE_FRONT": bad}), self.assertRaises(SystemExit):
                service.main()


class Unload(ServiceFixture):
    def test_frees_the_gpu_only_between_jobs(self):
        with mock.patch.object(service.core, "release_models") as release:
            self.assertEqual(cli.call("POST", "/v1/unload", {})[0], 200)
            release.assert_called_once()
            cli.job("transcribe", self.params(), wait=False)  # queued: no worker
            self.assertEqual(cli.call("POST", "/v1/unload", {})[0], 409)
            release.assert_called_once()


class Afresh(ServiceFixture):
    """The process holds part of the GPU for as long as it lives: it is replaced when idle."""

    def test_only_when_nobody_waits_for_anything(self):
        with (
            mock.patch.object(core, "holds_gpu", lambda: True),
            mock.patch.object(core, "has_resident", lambda: False),
        ):
            self.assertFalse(self.service.spent())  # its last job was just now
            self.service.last -= service.AFRESH_S + 1
            self.assertTrue(self.service.spent())
            cli.job("transcribe", self.params(), wait=False)
            self.assertFalse(self.service.spent())
            self.service.jobs.clear(), self.service.queue.clear(), self.service.uploads.clear()
            with mock.patch.object(core, "has_resident", lambda: True):
                self.assertFalse(self.service.spent())  # a loaded model stays
        self.assertFalse(self.service.spent())  # nothing of the GPU to give back

    def test_a_half_imported_torch_holds_nothing(self):
        torch = types.ModuleType("torch")
        with mock.patch.dict(sys.modules, torch=torch):
            self.assertFalse(core.holds_gpu())
            torch.cuda = types.ModuleType("torch.cuda")
            self.assertFalse(core.holds_gpu())
            torch.cuda.is_initialized = lambda: True
            self.assertTrue(core.holds_gpu())

    def test_the_new_process_keeps_the_socket(self):
        code = (
            "import sys, types; from scribe import core, service\n"
            "import os; again = 'AGAIN' in os.environ; os.environ['AGAIN'] = '1'\n"
            "core.holds_gpu = lambda: not again\n"
            "service.main()\n"
        )
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        env = os.environ | {
            "SCRIBE_FRONT": f"127.0.0.1:{port}",
            "SCRIBE_SOCKET": str(self.project / "other" / "s.sock"),
            "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
        }
        p = subprocess.Popen(
            [sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)

        def ask(method, path):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                c.request(method, path, b"{}")
                return json.loads(c.getresponse().read())
            finally:
                c.close()

        limit = time.time() + 10
        while True:
            try:
                self.assertTrue(ask("GET", "/v1/health")["gpu"])
                break
            except ConnectionRefusedError:
                self.assertLess(time.time(), limit)
                time.sleep(0.05)
        self.assertTrue(ask("POST", "/v1/unload")["ok"])
        while ask("GET", "/v1/health")["gpu"]:  # never refused meanwhile
            self.assertLess(time.time(), limit)
        self.assertIsNone(p.poll())  # the same process, for whoever started it
        for _ in range(200):  # asked to stop more than once at a time, it still stops
            p.terminate()
        self.assertEqual(p.wait(10), 0)


class LlmInTheClient(ServiceFixture):
    def test_the_client_runs_it_when_the_service_cannot(self):
        ran = []

        def fake(p):
            ran.append(p)
            return {
                "glossary": [],
                "corrected": {k: f["turns"] for k, f in p["files"].items()},
                "translated": {},
                "minutes": {},
                "summary": {},
                "minutes_lang": "es",
            }

        self.start_worker()
        with (
            mock.patch.object(service, "NO_LLM", True),
            mock.patch.object(correction, "run", fake),
            mock.patch.object(correction, "print", correction.print),
        ):
            with self.assertRaises(ValueError):
                service.validate("llm", {"files": {"a": {}}, "correct": True})
            self.run_cli("meeting", "meeting.m4a", "-c")
        self.assertEqual(len(ran), 1)
        self.assertTrue((self.project / "output" / "meeting.corrected.md").is_file())
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
