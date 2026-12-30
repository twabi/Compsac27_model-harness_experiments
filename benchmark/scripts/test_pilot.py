"""Pilot accounting and recovery tests without network or Docker."""
import json
import unittest
from unittest.mock import patch

import pilot
from smoke_bgp import request_body
from study import PANEL, database, preflight, spent


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.db = database(":memory:")
        self.addCleanup(self.db.close)
        self.rows = pilot.assignments(pilot.SEED)[:2]
        self.model = self.rows[0]["model"]
        self.raw = json.dumps(request_body(preflight(), self.model)).encode()
        self.calls = []
        pilot.freeze(self.db, self.rows, {})

    def send(self, raw):
        self.calls.append(raw)
        self.assertGreater(spent(self.db), 0)
        return {
            "usage": {"cost": 0.001},
            "model": self.model,
            "provider": pilot.PRICES[self.model][0],
            "choices": [{"message": {"content": "done"}}],
        }

    def episode(self, row, choose, log):
        log(clean=True)
        choose(self.raw)
        log(stop="time limit", score=0)

    def run_fake(self, send=None, budget=1, retry=None):
        with patch.object(pilot, "episode", self.episode):
            pilot.campaign(self.db, self.rows, budget, send or self.send, retry)

    def test_skip_and_drift(self):
        self.run_fake()
        self.run_fake()
        self.assertEqual(len(self.calls), 2)
        self.assertAlmostEqual(spent(self.db), 0.002)
        self.assertEqual(pilot.latest(self.db, self.rows[0]["id"])["score"], 0)
        with self.assertRaises(SystemExit):
            pilot.freeze(self.db, self.rows[::-1], {})
        with self.assertRaises(SystemExit):
            pilot.freeze(self.db, self.rows, {"changed": True})

    def test_cap(self):
        with self.assertRaises(RuntimeError):
            self.run_fake(budget=0.00001)
        self.assertFalse(self.calls)
        self.assertEqual(spent(self.db), 0)
        with self.assertRaises(SystemExit):
            self.run_fake()
        self.run_fake(retry=1)
        self.assertAlmostEqual(spent(self.db), 0.002)

    def test_uncertain_charge(self):
        def interrupt(raw):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.run_fake(interrupt)
        self.assertGreater(spent(self.db), 0)
        with self.assertRaises(SystemExit):
            self.run_fake(retry=1)
        self.assertFalse(self.calls)

    def test_wrong_route(self):
        with self.assertRaises(RuntimeError):
            self.run_fake(lambda raw: {**self.send(raw), "provider": "other"})
        self.assertAlmostEqual(spent(self.db), 0.001)
        self.run_fake(retry=1)
        self.assertAlmostEqual(spent(self.db), 0.003)

    def test_full_manifest(self):
        rows = pilot.assignments(pilot.SEED)

        def fake(row, choose, log):
            self.model = row["model"]
            self.raw = json.dumps(request_body(preflight(), self.model)).encode()
            self.episode(row, choose, log)

        with patch.object(pilot, "episode", fake):

            def serve(raw):
                data = self.send(raw)
                if self.model == PANEL["qwen"]:
                    data["service_tier"] = "flex"
                return data

            with patch("builtins.print"):
                pilot.campaign(self.db, rows, 1, serve)
                pilot.campaign(self.db, rows, 1, serve)
        self.assertEqual(len(self.calls), 38)
        self.assertAlmostEqual(spent(self.db), 0.038)


if __name__ == "__main__":
    unittest.main()
