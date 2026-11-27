"""Voice library with synthetic prints (no GPU, no audio): python -m unittest."""

import math
import os
import stat
import tempfile
import unittest
from pathlib import Path

from transcribe_service import voices

DIM = 16


def vec(person, drift=0.0, towards=None):
    """Print of `person` (own axis), rotated `drift` towards another axis."""
    v = [0.0] * DIM
    v[person] = 1.0
    v[towards if towards is not None else (person + 8) % DIM] = drift
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def voice_print(person, drift=0.0, sec=60.0):
    return {"emb": vec(person, drift), "sec": sec}


class Weights(unittest.TestCase):
    def test_formula_limits(self):
        tau = 30.0
        # short: proportional to time; long: they all weigh about the same
        self.assertAlmostEqual(voices.weight(2, tau) / voices.weight(1, tau), 2, delta=0.07)
        self.assertAlmostEqual(voices.weight(3000, tau) / voices.weight(1500, tau), 1, delta=0.02)
        self.assertAlmostEqual(voices.weight(30, tau), 0.5)

    def test_reference_weights_by_duration(self):
        obs = [
            {"emb": vec(0), "sec": 300.0, "confirmed": True},
            {"emb": vec(1), "sec": 3.0, "confirmed": True},
        ]
        r = voices.reference(obs, 30.0)
        self.assertGreater(r[0], 0.99)  # the 3 s sample barely moves the reference
        self.assertAlmostEqual(sum(x * x for x in r), 1.0)

    def test_unconfirmed_do_not_count_when_some_are_confirmed(self):
        obs = [
            {"emb": vec(0), "sec": 60.0, "confirmed": True},
            {"emb": vec(1), "sec": 60.0, "confirmed": False},
        ]
        self.assertAlmostEqual(voices.reference(obs, 30.0)[1], 0.0)


class Recognize(unittest.TestCase):
    def setUp(self):
        self.local, self.shared = voices.new_library(), voices.new_library()

    def test_without_auto_nothing_is_stored(self):
        r = voices.recognize(self.local, self.shared, {"speaker_0": voice_print(0)}, "/p/r1.json")
        self.assertEqual(self.local["voices"], {})
        self.assertEqual((r["names"], r["voices"], r["changed"]), ({}, {}, False))

    def test_auto_creates_recognises_and_keeps_two_thresholds(self):
        self.local["auto"] = True
        r1 = voices.recognize(
            self.local,
            self.shared,
            {"speaker_0": voice_print(0), "speaker_1": voice_print(1)},
            "/p/r1.json",
        )
        self.assertEqual(len(self.local["voices"]), 2)
        a = r1["voices"]["speaker_0"]
        # another recording: the same person under another diarization label, very similar
        r2 = voices.recognize(
            self.local, self.shared, {"speaker_3": voice_print(0, 0.3)}, "/p/r2.json"
        )
        self.assertEqual(r2["voices"]["speaker_3"], a)
        self.assertTrue(self.local["voices"][a]["observations"][1]["confirmed"])
        # borderline (between 0.6 and 0.7): gets the voice, but does not count for the print
        borderline = {"emb": vec(0, 1.2, towards=9), "sec": 60.0}
        ref = voices.reference(self.local["voices"][a]["observations"], 30.0)
        sim = voices.cosine(borderline["emb"], ref)
        self.assertTrue(0.6 <= sim < 0.7, sim)
        r3 = voices.recognize(self.local, self.shared, {"speaker_0": borderline}, "/p/r3.json")
        self.assertEqual(r3["voices"]["speaker_0"], a)
        latest = self.local["voices"][a]["observations"][-1]
        self.assertFalse(latest["confirmed"])
        self.assertEqual(latest["n"], 2)
        self.assertEqual(len(self.local["voices"]), 2)

    def test_reprocessing_does_not_duplicate(self):
        self.local["auto"] = True
        for _ in range(3):
            r = voices.recognize(
                self.local, self.shared, {"speaker_0": voice_print(0)}, "/p/r1.json"
            )
        (v,) = self.local["voices"].values()
        self.assertEqual(len(v["observations"]), 1)
        self.assertEqual(list(self.local["voices"]), [r["voices"]["speaker_0"]])

    def test_too_little_audio_creates_no_voice(self):
        self.local["auto"] = True
        voices.recognize(
            self.local, self.shared, {"speaker_0": voice_print(0, sec=1.5)}, "/p/r1.json"
        )
        self.assertEqual(self.local["voices"], {})

    def test_one_to_one(self):
        self.local["auto"] = True
        voices.recognize(self.local, self.shared, {"speaker_0": voice_print(0)}, "/p/r1.json")
        r = voices.recognize(
            self.local,
            self.shared,
            {"speaker_0": voice_print(0, 0.2), "speaker_1": voice_print(0, 0.5)},
            "/p/r2.json",
        )
        self.assertNotEqual(r["voices"]["speaker_0"], r["voices"]["speaker_1"])


class Manual(unittest.TestCase):
    def setUp(self):
        self.local, self.shared = voices.new_library(), voices.new_library()
        self.local["auto"] = True
        r = voices.recognize(
            self.local,
            self.shared,
            {"speaker_0": voice_print(0), "speaker_1": voice_print(1)},
            "/p/r1.json",
        )
        self.a, self.b = r["voices"]["speaker_0"], r["voices"]["speaker_1"]

    def test_name_and_merge_by_name(self):
        voices.name_voice(self.local, self.shared, self.a, "Marta")
        # diarization split Marta into another voice in another recording; same name again
        dup = voices.enroll(
            self.local, self.shared, "Provisional", voice_print(0, 0.4), "/p/r2.json", "s"
        )
        final, _ = voices.name_voice(self.local, self.shared, dup, "marta")
        self.assertEqual(final, self.a)
        self.assertNotIn(dup, self.local["voices"])
        self.assertEqual(len(self.local["voices"][self.a]["observations"]), 2)

    def test_warning_when_it_looks_little_alike(self):
        voices.name_voice(self.local, self.shared, self.a, "Marta")
        with self.assertRaises(voices.OutlierObservation):
            voices.name_voice(self.local, self.shared, self.b, "Marta")
        self.assertIn(self.b, self.local["voices"])  # nothing changed
        final, _ = voices.name_voice(self.local, self.shared, self.b, "Marta", force=True)
        self.assertEqual(final, self.a)

    def test_promote_links_and_another_project_recognises_it(self):
        voices.name_voice(self.local, self.shared, self.a, "Anton")
        cid = voices.promote(self.local, self.shared, self.a)
        self.assertEqual(self.local["voices"][self.a]["link"], cid)
        self.assertEqual(self.local["voices"][self.a]["observations"], [])
        self.assertEqual(len(self.shared["voices"][cid]["observations"]), 1)
        # this project still recognises it, through the link
        r = voices.recognize(
            self.local, self.shared, {"speaker_5": voice_print(0, 0.2)}, "/p/r2.json"
        )
        self.assertEqual(r["names"], {"speaker_5": "Anton"})
        # a new project does not: links are per project…
        fresh = voices.new_library()
        r = voices.recognize(fresh, self.shared, {"speaker_0": voice_print(0, 0.2)}, "/q/r1.json")
        self.assertEqual(r["names"], {})
        # …unless the shared voice is marked `always`
        self.shared["voices"][cid]["always"] = True
        r = voices.recognize(fresh, self.shared, {"speaker_0": voice_print(0, 0.2)}, "/q/r1.json")
        self.assertEqual(r["names"], {"speaker_0": "Anton"})
        self.assertEqual(fresh["voices"], {})  # without auto, it writes nothing
        fresh["auto"] = True
        r = voices.recognize(fresh, self.shared, {"speaker_0": voice_print(0, 0.2)}, "/q/r1.json")
        self.assertEqual(fresh["voices"][r["voices"]["speaker_0"]]["link"], cid)

    def test_promoting_again_pushes_up_what_is_pending(self):
        voices.name_voice(self.local, self.shared, self.a, "Anton")
        cid = voices.promote(self.local, self.shared, self.a)
        voices.recognize(self.local, self.shared, {"speaker_0": voice_print(0, 0.2)}, "/p/r2.json")
        self.assertEqual(len(self.local["voices"][self.a]["observations"]), 1)
        voices.promote(self.local, self.shared, self.a)
        self.assertEqual(len(self.shared["voices"][cid]["observations"]), 2)
        self.assertEqual(self.local["voices"][self.a]["observations"], [])

    def test_confirm(self):
        voices.recognize(self.local, self.shared, {"speaker_0": voice_print(0, 1.2)}, "/p/r2.json")
        self.assertEqual(voices.confirm(self.local, self.shared, self.a), (1, []))
        self.assertTrue(all(o["confirmed"] for o in self.local["voices"][self.a]["observations"]))

    def test_suggestions_and_candidates(self):
        voices.name_voice(self.local, self.shared, self.a, "Anton")
        cid = voices.promote(self.local, self.shared, self.a)
        other = voices.new_library()
        other["auto"] = True
        r = voices.recognize(other, self.shared, {"speaker_0": voice_print(0, 0.3)}, "/q/r1.json")
        vid = r["voices"]["speaker_0"]
        (s,) = voices.suggest(other, self.shared)
        self.assertEqual(
            (s["type"], s["voice"], s["with"], s["grade"]), ("link", vid, cid, "likely")
        )
        (c,) = voices.similar(other, self.shared, vid)
        self.assertEqual((c[0], c[2]), ("Anton", "shared"))

    def test_attendee_contrast(self):
        attendees = {
            "/p/r1.json": ["Ana", "Luis"],
            "/p/r2.json": ["Ana", "Marta"],
            "/p/r3.json": ["Ana", "Luis"],
        }
        order = voices.attendee_contrast(["/p/r1.json", "/p/r3.json"], attendees)
        # Luis is exactly where the voice is; Ana is everywhere, she does not discriminate
        self.assertEqual(order[0][0], "Luis")
        self.assertAlmostEqual({n: p for n, p, *_ in order}["Ana"], 0.0)


class Disk(unittest.TestCase):
    def test_save_load_and_permissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "voices" / "library.json"
            lib = voices.new_library()
            lib["auto"] = True
            voices.recognize(lib, voices.new_library(), {"speaker_0": voice_print(0)}, "/p/r1.json")
            voices.save(path, lib)
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(os.stat(path.parent).st_mode), 0o700)
            self.assertEqual(voices.load(path), lib)
            self.assertEqual([p.name for p in path.parent.iterdir()], ["library.json"])

    def test_prints_from_another_model_are_not_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "library.json"
            voices.save(path, {**voices.new_library(), "model": "other/model"})
            with self.assertRaises(voices.VoiceError):
                voices.load(path)

    def test_unnamed_voices_expire(self):
        lib = voices.new_library()
        lib["auto"] = True
        r = voices.recognize(
            lib,
            voices.new_library(),
            {"speaker_0": voice_print(0), "speaker_1": voice_print(1)},
            "/p/r1.json",
        )
        for v in lib["voices"].values():
            v["observations"][0]["date"] = v["created"] = "2020-01-01"
        voices.name_voice(lib, voices.new_library(), r["voices"]["speaker_0"], "Marta")
        self.assertEqual(voices.purge(lib), 1)
        self.assertEqual(list(lib["voices"]), [r["voices"]["speaker_0"]])


if __name__ == "__main__":
    unittest.main()
