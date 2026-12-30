"""Offline checks of the estimands, data integrity and sensitivity calculations."""
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import analyze as a
import numpy as np


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = patch.object(a, "OUT", Path(temp.name))
        root.start()
        cls.addClassCleanup(root.stop)
        cls.main, cls.original, cls.attempts, cls.smoke, cls.review = a.load()
        cls.primary, cls.rows, cls.blocks, cls.draws = a.profiles(cls.main, cls.original)

    def test_attempts(self):
        self.assertEqual(
            (
                len(self.main),
                len(self.original),
                len(self.attempts),
                len(self.smoke),
                len(self.review),
            ),
            (240, 200, 251, 6, 5),
        )
        self.assertEqual(sum(x["replacement"] for x in self.blocks), 4)
        self.assertEqual({r["metrics"]["pending_usd"] for r in self.main}, {0.0})
        self.assertEqual(sum(r["scoring"]["stability"] == "matched" for r in self.main), 240)

    def test_corruption(self):
        bad = deepcopy(self.main[0])
        p = bad["property_results"][0]
        p["satisfied"] = not p["satisfied"]
        with self.assertRaisesRegex(ValueError, "disagrees"):
            a.validate(bad)
        with self.assertRaisesRegex(ValueError, "Duplicate arm"):
            a.paired([bad, bad])
        with self.assertRaisesRegex(ValueError, "Broken block"):
            a.paired([bad])

    def test_registered_results(self):
        self.assertEqual(self.primary["decision"], "review required")
        self.assertFalse(self.primary["all_lower_bounds_pass"])
        self.assertEqual(list(self.primary["review"]), ["thinkingmachines/inkling-2-small"])
        expected = {
            "M": (-206 / 1800, -0.21926388888888892, -0.001111111111111115),
            "M-L": (-394 / 1800, -0.4666666666666667, 0.031666666666666655),
            "M-U": (-157 / 1800, -0.20777777777777776, 0.04222222222222222),
        }
        for key, values in expected.items():
            test = self.primary["contrasts"][key]
            np.testing.assert_allclose([test["estimate"], *test["interval"]], values, atol=1e-12)
        self.assertIsNone(self.rows[4]["ci_low"])

    def test_effects_by_direct_survival(self):
        for row in self.rows:
            b = [p for p in self.blocks if p["name"] == row["name"]]
            delta = [
                sum(int(p["HF"] >= k) - int(p["H0"] >= k) for p in b) / 20 for k in range(1, 46)
            ]
            self.assertAlmostEqual(np.mean(delta), row["d_mu"])
            self.assertAlmostEqual(np.mean(np.abs(delta)), row["w1"])
            self.assertAlmostEqual(delta[-1], row["d_p100"])
            self.assertEqual(min(delta) < 0 < max(delta), row["effect_type"] == "mixed")

    def test_bounds_and_fit(self):
        bounds = a.sensitivity(self.rows, self.blocks)
        np.testing.assert_allclose(bounds["mixed_only_M_bounds"], [-0.4, -0.075])
        self.assertLess(bounds["all_small_HF_perfect_M"], 0)
        x = np.arange(1, 8)
        np.testing.assert_allclose(a.fit(x, 3 + 4 * x - x * x, 2), [3, 4, -1], atol=1e-12)
        a.explore(self.rows, self.draws)
        a.diagnostics(self.main)
        a.readback(self.main)
        self.assertEqual(len((a.OUT / "runs.csv").read_text().splitlines()), 241)
        json.dumps(self.primary, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
