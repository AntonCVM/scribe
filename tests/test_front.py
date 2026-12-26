"""Behind a front (a sandbox's filter), and with the LLM stage in the client."""

import http.client
import json
import os
import sys
import threading
import unittest
from unittest import mock

from scribe import cli, correction, service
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
