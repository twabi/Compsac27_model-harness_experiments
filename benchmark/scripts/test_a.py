"""Unpaid matched proposals, attribution, observation and Study A recovery tests."""
import json
import sys
import unittest
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import study_a
from a_analysis import analyze, distribution, primary, wilson
from a_measure import measure
from interventions import ARMS, topology
from study import PANEL, database, latest, spent
from test_harness import INVALID, TASK_DEF, VALID, batch, choice, replay
from validate_harness import reference


def measured(arm, choices, **kwargs):
    stop, events = replay(arm, choices, **kwargs)
    events.append({"stop": stop})
    report = measure(events, arm)
    if report["violations"]:
        raise AssertionError(report["violations"])
    return report


class Instruments(unittest.TestCase):
    def test_matched_declarations(self):
        pairs, _, _ = topology(TASK_DEF.description)
        trials = 0
        for node, neighbors in pairs.items():
            for ip, asn in neighbors.items():
                other = next((x for x in neighbors if x != ip), None)
                valid = [f"neighbor {other} remote-as {neighbors[other]}"] if other else []
                wrong = f"neighbor {ip} remote-as {neighbors.get(other,64510)}"
                fixed = f"neighbor {ip} remote-as {asn}"
                for arm in ("H0", "I1", "G1", "I1+G1"):
                    guard = "G1" in ARMS[arm]
                    choices = [
                        choice(0, batch(*valid, wrong, node=node)),
                        choice(1, batch(*valid, fixed, node=node), {}),
                    ]
                    obs = measured(arm, choices)["counts"]
                    self.assertEqual(obs["R1"]["invalid"], 1)
                    self.assertEqual(obs["dispatched"]["invalid"], int(not guard))
                    self.assertEqual(obs["mediation"]["invalid_eligible"], 1)
                    self.assertEqual(obs["mediation"]["blocked_valid"], len(valid) * int(guard))
                    self.assertEqual(
                        obs["responses"]["G1_valid_retry_preserving_pairs"], int(guard)
                    )
                    trials += 1
        self.assertEqual(trials, 72)

    def test_masked_and_dropped_work(self):
        obs = measured("HF", [choice(0, batch("unsupported", INVALID), {})])["counts"]
        self.assertEqual(obs["mediation"]["invalid_base"], 1)
        self.assertEqual(obs["mediation"]["invalid_eligible"], 0)
        self.assertEqual(obs["mediation"]["calls_G1"], 0)
        other = "neighbor 10.0.2.2 remote-as 64530"
        obs = measured("G1", [choice(0, batch(other, INVALID)), choice(1, batch(VALID), {})])[
            "counts"
        ]
        self.assertEqual(obs["responses"]["G1_no_matching_retry"], 1)
        obs = measured("G1", [choice(0, batch(INVALID)), choice(1, batch(other), {})])["counts"]
        self.assertEqual(obs["responses"]["G1_no_matching_retry"], 1)

    def test_suffix(self):
        obs = measured("HF", [choice(0, {}, batch(INVALID))])["counts"]
        self.assertEqual(obs["R1"]["invalid"], 1)
        self.assertEqual(obs["mediation"]["calls_unprocessed"], 1)
        self.assertEqual(obs["mediation"]["calls_G1"], 0)
        self.assertEqual(obs["dispatched"]["invalid"], 0)

    def test_clipping_and_checks(self):
        def large(*_):
            return {"success": True, "exit_code": 0, "stdout": "x" * 60000}

        result = measured(
            "I1", [choice(0, batch(VALID)), choice(1, batch(VALID)), choice(2, {})], ack=large
        )
        last = result["context"][-1]
        self.assertEqual(last["dropped_turns"], [0])
        self.assertEqual(last["dropped_call_ids"], ["call_0_0"])
        _, events = replay("I1", [choice(0, {})])
        events[0]["serialized"] = events[0]["serialized"].replace("Neighbor address", "MISSING")
        self.assertTrue(measure(events, "I1")["violations"])

    def test_gate_tamper_and_false_refusal(self):
        _, events = replay("G2", [choice(0, {})])
        next(e for e in events if "stop_evidence" in e)["stop_evidence"]["T1-T2"] = False
        self.assertTrue(measure(events, "G2")["violations"])
        _, events = replay("G1", [choice(0, batch(INVALID), {})])
        self.assertTrue(measure(events, "H0")["violations"])

    def test_terminal_evidence(self):
        _, events = replay("I4", [choice(0, batch(VALID)), choice(1)])
        events.append(
            {"checks": [{"property_id": "session_T1_T2", "observation_raw": "BGP state = Idle"}]}
        )
        r = measure(events, "I4")
        self.assertEqual(r["counts"]["C2"], {"lost": 1, "unknown": 8})
        self.assertEqual(r["counts"]["responses"]["I4_unobserved"], 1)
        events[-1]["checks"][0]["error_message"] = "timeout"
        self.assertEqual(measure(events, "I4")["counts"]["C2"], {"unknown": 9})
        r = measured("HF", reference("HF"))
        self.assertIsNone(r["final_comparison"])
        self.assertEqual(r["counts"]["C2"]["retained"], 9)

    def test_workflow_refusal(self):
        for arm in ("all", "router"):
            calls = [choice(99, {}, batch("show ip bgp", kind="read")), *list(reference(arm))]
            obs = measured(arm, calls)["counts"]
            self.assertEqual(obs["mediation"]["calls_workflow"], 2)


class Analysis(unittest.TestCase):
    def test_repeat_cannot_replace_primary(self):
        # Two observations can have equal totals and disagree on individual checks.
        for second, expected in [
            ({"a": False, "b": True}, "changed"),
            ({"a": True, "b": True}, "changed"),
            ({"a": True, "b": False}, "matched"),
            (None, "unavailable"),
        ]:
            events = []
            observations = iter([{"a": True, "b": False}, second])

            def verify(bits):
                if bits is None:
                    raise ValueError("Missing observation")
                return bits

            with patch.object(study_a, "verify_snapshot", verify):
                study_a.evaluate_twice(
                    lambda it=observations: next(it), lambda out=events, **e: out.append(e)
                )
            self.assertEqual([e["score"] for e in events if "score" in e], [1])
            self.assertEqual(events[-1]["stability"], expected)

    def test_primary_disagreement_stops(self):
        events = []
        with self.assertRaises(ValueError):
            study_a.evaluate_twice(lambda: [], lambda **e: events.append(e))
        self.assertFalse(any("score" in e for e in events))

    def test_cdf_ties(self):
        for a, b, c, d in product((0, 1, 44, 45), repeat=4):
            shifts = distribution([a, b], [c, d])
            self.assertAlmostEqual(shifts["mean_change"], (c + d - a - b) / 90)
            self.assertGreaterEqual(shifts["wasserstein"] + 1e-12, abs(shifts["mean_change"]))
        self.assertLess(wilson(19, 20)[0], 0.8)
        self.assertGreater(wilson(20, 20)[0], 0.8)

    def test_sparse_and_paired(self):
        blocks = [
            {
                "H0": {"opportunities": i, "invalid": 0, "quality": i / 4},
                "I1": {"opportunities": i, "invalid": i, "quality": i / 4},
                "HF": {"quality": i / 4 + 0.25},
            }
            for i in (0, 1, 1)
        ]

        def estimate():
            return primary(
                blocks,
                [("I1", "proposal"), ("HF", "quality")],
                {"bootstrap_seed": 1, "replicates": 500},
            )

        result = estimate()
        self.assertEqual(result, estimate())
        self.assertGreater(result["I1"]["undefined_draws"], 0)
        self.assertIsNone(result["I1"]["adjusted_percentile_interval"])
        self.assertEqual(result["HF"]["difference"], 0.25)
        self.assertIsNone(result["HF"]["adjusted_percentile_interval"])


class Launcher(unittest.TestCase):
    def setUp(self):
        self.db = database(":memory:")
        self.addCleanup(self.db.close)
        self.rows = study_a.schedule(1)
        self.routes = {"mock": True}
        study_a.freeze(self.db, self.rows, self.routes, 0.8, 0.05)
        self.calls = 0
        self.mock = patch("study_a.episode", self.episode)
        self.mock.start()
        self.addCleanup(self.mock.stop)
        quiet = patch("builtins.print")
        quiet.start()
        self.addCleanup(quiet.stop)

    def episode(self, row, choose, log):
        # Exercise the real byte payload and the pilot cost path without a remote model.
        from harness_loop import run

        self.script = reference(row["arm"])
        now = [0]
        stop = run(
            TASK_DEF,
            row["model"],
            row["arm"],
            choose,
            lambda *_: {"success": True, "exit_code": 0},
            lambda *_: ("BGP state = Established", "", 0),
            lambda: 600,
            log,
            lambda: now[0],
            lambda t: now.__setitem__(0, now[0] + t),
        )
        log(stop=stop, clean=True, score=0)

    def serve(self, raw):
        self.calls += 1
        model = json.loads(raw)["model"]
        return {
            "model": model,
            "provider": study_a.pilot.PRICES[model][0],
            "choices": [next(self.script)],
            "service_tier": "flex" if model == PANEL["qwen"] else None,
            "usage": {"cost": 0.00001},
        }

    def test_manifest(self):
        rows = study_a.schedule(20)
        self.assertEqual(len(rows), 1040)
        self.assertEqual(rows, study_a.schedule(20))
        blocks = defaultdict(list)
        for row in rows:
            blocks[row["block"]].append(row["arm"])
        self.assertEqual(Counter(map(len, blocks.values())), {16: 60, 2: 40})
        for arms in blocks.values():
            self.assertEqual(set(arms), set(ARMS) if len(arms) == 16 else {"H0", "HF"})
        for candidate, routes, p, d in [
            (rows, self.routes, 0.8, 0.05),
            (self.rows, {}, 0.8, 0.05),
            (self.rows, self.routes, 0.9, 0.05),
            (self.rows, self.routes, 0.8, 0.01),
        ]:
            with self.assertRaises(SystemExit):
                study_a.freeze(self.db, candidate, routes, p, d)

    def test_complete_grid_restart(self):
        study_a.campaign(self.db, self.rows, 1, self.serve)
        count = self.calls
        study_a.campaign(self.db, self.rows, 1, self.serve)
        self.assertEqual(count, self.calls)
        self.assertEqual(study_a.resume_index(self.db, self.rows, None), 52)
        self.assertAlmostEqual(spent(self.db), count * 0.00001)
        for row in self.rows:
            result = latest(self.db, row["id"])
            self.assertEqual(result["score"], 0)
            self.assertTrue(result["clean"])

    def test_block_checks_and_missingness(self):
        group = analyze(self.db)[PANEL["qwen"]]
        self.assertNotIn("primary", group)
        self.assertEqual(group["arms"]["HF"]["mean_bounds"], [0, 1])
        visited = []
        study_a.campaign(self.db, self.rows, 1, self.serve, verify_block=visited.append)
        self.assertEqual(set(visited), set(PANEL.values()))
        self.assertEqual(len(visited), 5)
        report = analyze(self.db)
        self.assertEqual(report[PANEL["qwen"]]["quality_interactions"]["I1_G1"], 0)
        self.assertEqual(report[PANEL["z-ai"]]["material_effect"], "inconclusive")

    def test_interrupted_charge(self):
        def interrupted(raw):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            study_a.campaign(self.db, self.rows, 1, interrupted)
        self.assertGreater(spent(self.db), 0)
        with self.assertRaises(SystemExit):
            study_a.campaign(self.db, self.rows, 1, self.serve, retry=1)
        self.assertEqual(self.calls, 0)

    def test_skip_and_retry(self):
        fail_first = [True]

        def flaky(raw):
            if fail_first[0]:
                fail_first[0] = False
                return {**self.serve(raw), "provider": "wrong"}
            return self.serve(raw)

        with TemporaryDirectory() as out_dir:
            study_a.campaign(self.db, self.rows, 1, flaky, export_dir=out_dir)
            # First assignment was skipped as review; the remaining 51 completed.
            self.assertEqual(latest(self.db, self.rows[0]["id"])["status"], "review")
            self.assertEqual(
                self.db.execute("SELECT count(*) FROM attempts WHERE status='complete'").fetchone()[
                    0
                ],
                51,
            )
            self.assertEqual(study_a.resume_index(self.db, self.rows, None), 52)
            # JSON export wrote session_info.json and per-run files.
            info = json.loads((Path(out_dir) / "session_info.json").read_text())
            self.assertEqual(info["completed_runs"], 51)
            self.assertEqual(info["skipped_runs"], 1)
            run_file = Path(out_dir) / "runs" / "bgp_gao_rexford" / f"{self.rows[0]['id']}_attempt1.json"
            self.assertTrue(run_file.is_file())
            self.assertEqual(json.loads(run_file.read_text())["status"], "review")
            # Explicit --retry 1 replaces the skipped attempt without re-running completed ones.
            study_a.campaign(self.db, self.rows, 1, self.serve, retry=1, export_dir=out_dir)
            self.assertEqual(latest(self.db, self.rows[0]["id"])["status"], "complete")
            self.assertEqual(study_a.trace(self.db, 53)[0]["replaces"], 1)
            self.assertAlmostEqual(spent(self.db), self.calls * 0.00001)

    def test_budget(self):
        with self.assertRaises(SystemExit):
            study_a.campaign(self.db, self.rows, 0.00001, self.serve)
        self.assertFalse(self.calls)


def rehearse():
    """Run the entire illustrative grid with fake responses, then restart from disk."""
    fixture = Launcher()
    fixture.calls = 0
    rows = study_a.schedule(20)
    visited = []
    with TemporaryDirectory() as folder:
        path = Path(folder) / "synthetic.sqlite3"
        with patch.object(study_a, "episode", fixture.episode), patch("builtins.print"):
            for _ in range(2):
                db = database(path)
                try:
                    study_a.freeze(db, rows, {}, 0.8, 0.05)
                    study_a.campaign(db, rows, 35, fixture.serve, verify_block=visited.append)
                    if (
                        study_a.resume_index(db, rows, None) != 1040
                        or db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
                    ):
                        raise RuntimeError("Restart or integrity failure")
                finally:
                    db.close()
        result = study_a.read_report(path)
        if (
            len(visited) != 100
            or fixture.calls != 9160
            or sum(len(r.get("primary", {})) for r in result.values()) != 10
        ):
            raise RuntimeError("Unexpected simulation totals")
        print(
            "Synthetic run verified 1,040 assignments, 100 blocks, 9,160 fake calls, restart and ten contrasts."
        )
        print("Version", rows[0]["version"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--rehearse"]:
        rehearse()
    else:
        unittest.main()
