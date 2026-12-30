"""Offline tests for the resilient Study A+ runner."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

import study_a_plus as plus
import study_a_plus_runner as runner
from harness_loop import run
from study import database, latest, preflight, spent
from validate_harness import choice


class ResilientRunnerTest(unittest.TestCase):
    def setUp(self):
        self.task = preflight()
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = database(Path(temp.name) / "test.sqlite3")
        self.addCleanup(self.db.close)
        self.routes = {model: spec[3] for model, spec in plus.BY_MODEL.items()}
        self.calls = 0
        self.now = 0.0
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
        # Complete the 6 smoke episodes first so main can run.
        plus.campaign(self.db, "smoke", self.routes, self.serve)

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
        return {
            "model": model,
            "provider": provider,
            "quantization": quant,
            "service_tier": "flex" if tag.endswith("/flex") else None,
            "choices": [choice(0, {})],
            "usage": {"cost": 0.00001},
        }

    def advance(self, seconds):
        self.now += seconds

    def test_skips_429_reconciles_pending_and_retries_later(self):
        rows = plus.schedule("main")
        target_model = rows[0]["model"]
        failed_once = {"done": False}
        order = []

        def flaky(raw):
            body = json.loads(raw)
            order.append(body["model"])
            if body["model"] == target_model and not failed_once["done"]:
                failed_once["done"] = True
                raise HTTPError("https://example.test", 429, "Too Many Requests", {}, None)
            return self.serve(raw)

        ok = runner.run_resilient_campaign(
            self.db,
            self.routes,
            flaky,
            cooldowns=(10, 20),
            sleep=self.advance,
            clock=lambda: self.now,
        )
        self.assertTrue(ok)
        self.assertTrue(all(plus.done(self.db, r) for r in rows))
        # Immediately after the 429, the next call must be a different model (skipped target_model).
        self.assertEqual(order[0], target_model)
        self.assertNotEqual(order[1], target_model)
        # Pending reservation was reconciled to 0.
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM attempts WHERE pending<>0").fetchone()[0], 0
        )
        # First job has a replacement attempt linking back to the failed attempt.
        first_last = latest(self.db, rows[0]["id"])
        self.assertIsNotNone(plus.study_a.trace(self.db, first_last["id"])[0]["replaces"])

    def test_reconciles_existing_startup_pending_429(self):
        rows = plus.schedule("main")
        # Simulate the exact state left by a prior HTTP 429 crash in study_a_plus.py.
        def fail_429(_):
            raise HTTPError("https://example.test", 429, "Too Many Requests", {}, None)

        plus.freeze(self.db, "main", rows, self.routes)
        with self.assertRaises(plus.ProviderFailure):
            plus.execute(self.db, rows, rows[0], plus.CAP, fail_429)
        self.assertGreater(latest(self.db, rows[0]["id"])["pending"], 0)

        ok = runner.run_resilient_campaign(
            self.db,
            self.routes,
            self.serve,
            cooldowns=(10,),
            sleep=self.advance,
            clock=lambda: self.now,
        )
        self.assertTrue(ok)
        self.assertTrue(all(plus.done(self.db, r) for r in rows))
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM attempts WHERE pending<>0").fetchone()[0], 0
        )

    def test_skips_wrong_provider_model_and_completes_other_models(self):
        rows = plus.schedule("main")
        bad_model = rows[0]["model"]

        def mismatch_one(raw):
            body = json.loads(raw)
            res = self.serve(raw)
            if body["model"] == bad_model:
                res["provider"] = "wrong-provider"
            return res

        ok = runner.run_resilient_campaign(
            self.db,
            self.routes,
            mismatch_one,
            cooldowns=(10,),
            sleep=self.advance,
            clock=lambda: self.now,
        )
        self.assertFalse(ok)
        # All 5 other models (200 jobs) finished cleanly; bad_model was blocked after 1 review attempt.
        completed = [r for r in rows if plus.done(self.db, r)]
        self.assertEqual(len(completed), 200)
        self.assertTrue(all(r["model"] != bad_model for r in completed))
        bad_attempts = self.db.execute(
            "SELECT count(*) FROM attempts WHERE job LIKE 'plus-main-%' AND status='review'"
        ).fetchone()[0]
        self.assertEqual(bad_attempts, 1)

    def test_stops_on_budget_guard(self):
        with patch.object(plus, "CAP", 0.0):
            with self.assertRaises(SystemExit):
                runner.run_resilient_campaign(
                    self.db,
                    self.routes,
                    self.serve,
                    sleep=self.advance,
                    clock=lambda: self.now,
                )

    def test_price_amendment_allows_price_only_change_and_rejects_metadata_change(self):
        model = "thinkingmachines/inkling-2-small"
        frozen = {
            "model_id": model,
            "tag": "primeintellect/flex",
            "name": "PrimeIntellect | thinkingmachines/inkling-2-small-20261107",
            "provider_name": "PrimeIntellect",
            "service_tier": "flex",
            "quantization": "fp4",
            "context_length": 1048576,
            "max_completion_tokens": 943718,
            "max_prompt_tokens": None,
            "pricing": {"prompt": "0.000000075", "completion": "0.00000025"},
        }
        new_price = {**frozen, "pricing": {"prompt": "0.00000015", "completion": "0.0000005"}}
        new_ckpt = {**new_price, "name": "PrimeIntellect | thinkingmachines/inkling-2-small-20261230"}
        self.assertTrue(runner.route_matches(model, new_price, frozen))
        self.assertFalse(runner.route_matches(model, new_ckpt, frozen))
        self.assertFalse(runner.route_matches("openai/gpt-6-luna", new_price, frozen))


if __name__ == "__main__":
    unittest.main()
