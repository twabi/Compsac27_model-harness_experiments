"""Offline recovery tests. No credentials, Docker or network required."""
import json
import multiprocessing
import os
import signal
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import study


def interrupt(path, scored):
    db = study.database(path)

    def crash(task, job, key, available, log):
        log(request={"test": True}, reserve=0.01)
        log(response={"usage": {"cost": 0.002}})
        if scored:
            log(stop="submitted")
            log(checks=[], score=0, status="complete")
        else:
            log(request={"test": True}, reserve=0.01)
        os.kill(os.getpid(), signal.SIGKILL)

    with patch.object(study, "episode", crash):
        study.run(db, None, ["qwen"], "dummy", 1)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "study.sqlite3"

    def interrupted(self, scored):
        child = multiprocessing.get_context("spawn").Process(target=interrupt, args=(self.path, scored))
        child.start()
        child.join(20)
        self.assertEqual(child.exitcode, -signal.SIGKILL)
        db = study.database(self.path)
        self.addCleanup(db.close)
        self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
        return db

    def test_no_duplicate_after_scoring(self):
        db = self.interrupted(True)
        with patch.object(study, "episode") as worker:
            study.run(db, None, ["qwen"], "dummy", 1)
            worker.assert_not_called()
        self.assertAlmostEqual(study.spent(db), 0.002)
        self.assertTrue(study.latest(db, "qwen")["clean"])

    def test_unknown_charge_requires_specific_retry(self):
        db = self.interrupted(False)
        self.assertAlmostEqual(study.spent(db), 0.012)
        with patch.object(study, "episode") as worker:
            for retry in (None, 7):
                with self.assertRaisesRegex(SystemExit, "--retry 1"):
                    study.run(db, None, ["qwen"], "dummy", 1, retry)
            with self.assertRaisesRegex(SystemExit, "budget"):
                study.run(db, None, ["qwen"], "dummy", 0.01, 1)
            worker.assert_not_called()

            def success(task, job, key, available, log):
                self.assertAlmostEqual(available, 0.988)
                log(status="complete", score=45, clean=True)

            worker.side_effect = success
            study.run(db, None, ["qwen"], "dummy", 1, 1)
            study.run(db, None, ["qwen"], "dummy", 1)
            worker.assert_called_once()
        self.assertEqual(study.latest(db, "qwen")["id"], 2)
        self.assertAlmostEqual(study.spent(db), 0.012)

    def test_protocol_drift(self):
        db = study.database(self.path)
        self.addCleanup(db.close)
        db.execute("INSERT INTO attempts(job,version) VALUES('reference','old')")
        with self.assertRaisesRegex(SystemExit, "changed"):
            study.run(db, None, ["reference"])

    def test_panel_change_keeps_historical_charges_and_runs_only_granite(self):
        db = study.database(self.path)
        self.addCleanup(db.close)
        change = json.loads((study.ROOT / "scripts/granite_transition.json").read_text())
        for job in change["previous_jobs"]:
            db.execute("INSERT INTO attempts(job,version,status,clean,billed) VALUES(?,?,'complete',1,?)",
                       (job, change["from"], 0.01 if job == "meta-llama" else 0))

        def success(task, job, key, available, log):
            self.assertEqual(job, "ibm-granite")
            self.assertAlmostEqual(available, 2.99)
            log(status="complete", score=45, clean=True)

        with patch.object(study, "episode", side_effect=success) as worker:
            study.run(db, None, study.PANEL, "dummy", 3)
            study.run(db, None, study.PANEL, "dummy", 3)
            worker.assert_called_once()
        self.assertEqual(study.latest(db, "meta-llama")["version"], change["from"])
        with patch.object(study, "fingerprint", return_value="unexpected"):
            with self.assertRaisesRegex(SystemExit, "changed"):
                study.run(db, None, study.PANEL, "dummy", 3)

    def test_scored_provider_error_requires_review(self):
        db = study.database(self.path)
        self.addCleanup(db.close)
        change = json.loads((study.ROOT / "scripts/granite_transition.json").read_text())
        db.execute("""INSERT INTO attempts(job,version,status,clean,stop,score,billed)
                      VALUES('ibm-granite',?,'complete',1,'error',1,0.001)""",
                   (change["before_error_fix"],))
        with patch.object(study, "episode") as worker:
            for _ in range(2):
                with self.assertRaisesRegex(SystemExit, "--retry 1"):
                    study.run(db, None, ["ibm-granite"], "dummy", 3)
            worker.assert_not_called()
        row = study.latest(db, "ibm-granite")
        self.assertEqual((row["status"], row["score"], row["billed"]), ("review", 1, 0.001))
        self.assertEqual(db.execute("SELECT count(*) FROM events").fetchone()[0], 1)

    def test_templates(self):
        task = study.preflight()
        for name, model in study.PANEL.items():
            body = study.request_body(task, model)
            self.assertFalse(body["provider"]["allow_fallbacks"])
            self.assertTrue(body["provider"]["require_parameters"])
            self.assertEqual(body["max_tokens"], 16384)
            self.assertEqual(body.get("reasoning"), {"effort": "low"})


if __name__ == "__main__":
    unittest.main()
