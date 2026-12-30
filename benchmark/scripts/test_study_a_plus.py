"""Offline Study A+ rehearsal. Temporary ledgers and deterministic tool replies only."""
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import study_a_plus as plus
from a_plus_analysis import analyze
from harness_loop import run
from study import database, latest, preflight, spent
from validate_harness import choice


class StudyAPlus(unittest.TestCase):
    def setUp(self):
        self.task = preflight()
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = database(Path(temp.name) / "test.sqlite3")
        self.addCleanup(self.db.close)
        self.routes = {model: spec[3] for model, spec in plus.BY_MODEL.items()}
        self.calls = 0
        for obj in (
            patch.dict(plus.pilot.ROUTES),
            patch.dict(plus.pilot.PRICES),
            patch.object(plus, "OUTPUT", Path(temp.name) / "output"),
            patch.object(plus, "endpoint", self.routes.__getitem__),
            patch.object(plus.study_a, "episode", self.episode),
            patch("builtins.print"),
        ):
            obj.start()
            self.addCleanup(obj.stop)
        plus.configure()

    def episode(self, row, choose, log):
        try:
            stop = run(
                self.task,
                row["model"],
                row["arm"],
                choose,
                lambda *_: {"success": True},
                lambda *_: ("BGP state = Established", "", 0),
                lambda: 600,
                log,
            )
        finally:
            log(clean=True)
        log(stop=stop, score=0, stability="matched")

    def serve(self, raw):
        self.calls += 1
        body = json.loads(raw)
        model = body["model"]
        _, _, _, tag, provider, quant, *_ = plus.BY_MODEL[model]
        self.assertEqual(body["provider"]["only"], [tag])
        self.assertFalse(body["provider"]["allow_fallbacks"])
        self.assertTrue(body["provider"]["require_parameters"])
        self.assertEqual(body["reasoning"], {"effort": "low"})
        self.assertEqual(body["max_tokens"], 16384)
        return {
            "model": model,
            "provider": provider,
            "quantization": quant,
            "service_tier": "flex" if tag.endswith("/flex") else None,
            "choices": [choice(0, {})],
            "usage": {"cost": 0.00001},
        }

    def test_schedule(self):
        rows = plus.schedule("main")
        self.assertEqual(rows, plus.schedule("main"))
        self.assertEqual(len({r["id"] for r in rows}), 240)
        self.assertEqual(
            Counter(r["group"] for r in rows), {"lower": 80, "middle": 80, "upper": 80}
        )
        blocks = defaultdict(list)
        for r in rows:
            blocks[r["block"]].append(r["arm"])
        self.assertEqual(len(blocks), 120)
        self.assertTrue(all(sorted(arms) == ["H0", "HF"] for arms in blocks.values()))
        for r in plus.schedule("smoke"):
            self.assertEqual(r["arm"], "H0")
            self.assertNotIn(r["block"], blocks)

    def test_collection_and_resume(self):
        with self.assertRaises(SystemExit):
            plus.campaign(self.db, "main", self.routes, self.serve)
        for phase, count in (("smoke", 6), ("main", 240)):
            plus.campaign(self.db, phase, self.routes, self.serve)
            calls = self.calls
            plus.campaign(self.db, phase, self.routes, self.serve)
            self.assertEqual(calls, self.calls)
            folder = plus.OUTPUT / phase
            info = json.loads((folder / "session_info.json").read_text())
            self.assertEqual(info["completed_runs"], count)
            self.assertEqual(info["remaining_runs"], 0)
            self.assertEqual(len(list(folder.glob("runs/*/*.json"))), count)
            with self.assertRaises(SystemExit):
                plus.campaign(self.db, phase, {}, self.serve)
        self.assertEqual(self.calls, 246)
        self.assertAlmostEqual(spent(self.db), self.calls * 0.00001)

        result = analyze(self.db)
        self.assertEqual(result["decision"], "inconclusive")
        self.assertTrue(all(t["interval"] is None for t in result["contrasts"].values()))
        for row in plus.schedule("main"):
            if row["arm"] == "HF":
                score = (18 if row["group"] == "middle" else 0) + row["order"] % 3
                self.db.execute("UPDATE attempts SET score=? WHERE job=?", (score, row["id"]))
        result = analyze(self.db)
        self.assertEqual(result["decision"], "supported for this panel")
        self.assertTrue(0.39 < result["contrasts"]["M-U"]["estimate"] < 0.41)
        self.db.execute("UPDATE attempts SET status='review' WHERE id=246")
        self.assertEqual(analyze(self.db)["decision"], "incomplete")

    def test_transient_and_replacement(self):
        def transient(raw):
            result = self.serve(raw)
            if self.calls == 1:
                result["choices"] = [{"finish_reason": "error"}]
            return result

        with self.assertRaises(SystemExit):
            plus.campaign(self.db, "smoke", self.routes, transient)
        plus.campaign(self.db, "smoke", self.routes, self.serve)
        self.assertEqual(self.calls, 7)
        job = plus.schedule("smoke")[0]["id"]
        last = latest(self.db, job)
        self.assertEqual(plus.study_a.trace(self.db, last["id"])[0]["replaces"], 1)

    def test_budget_and_pending(self):
        rows = plus.schedule("smoke")
        with self.assertRaises(SystemExit):
            plus.execute(self.db, rows, rows[0], 0, self.serve)
        self.assertEqual(self.calls, 0)

        def timeout(_):
            raise TimeoutError()

        with self.assertRaises(plus.ProviderFailure):
            plus.campaign(self.db, "smoke", self.routes, timeout)
        self.assertGreater(spent(self.db), 0)
        with self.assertRaises(SystemExit):
            plus.campaign(self.db, "smoke", self.routes, self.serve)
        self.assertEqual(self.calls, 0)

    def test_interrupted_attempt(self):
        row = plus.schedule("smoke")[0]
        self.db.execute(
            "INSERT INTO attempts(job,version,started) VALUES (?,?,0)", (row["id"], row["version"])
        )
        plus.campaign(self.db, "smoke", self.routes, self.serve)
        self.assertEqual(self.calls, 6)
        self.assertTrue(plus.done(self.db, row))

    def test_wrong_provider(self):
        def mismatch(raw):
            return {**self.serve(raw), "provider": "wrong"}

        with self.assertRaisesRegex(RuntimeError, "Unexpected served"):
            plus.campaign(self.db, "smoke", self.routes, mismatch)
        with self.assertRaises(SystemExit):
            plus.campaign(self.db, "smoke", self.routes, self.serve)
        self.assertEqual(self.calls, 1)


if __name__ == "__main__":
    unittest.main()
