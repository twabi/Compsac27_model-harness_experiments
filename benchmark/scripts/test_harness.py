import json
import shlex
import sqlite3
import unittest
from collections import Counter

from harness_audit import attachments, probes
from harness_loop import run, session_state
from harness_plan import assignments, remaining_blocks
from interventions import ARMS, Harness, declarations, diagnostics, losses
from smoke_panel import ROUTES
from study import PANEL, STATE, TASK, preflight
from validate_harness import choice, reference

TASK_DEF = preflight()
MODEL = PANEL["qwen"]
UP = ("BGP state = Established, up for 00:01", "", 0)
DOWN = ("BGP state = Idle", "", 0)
VALID = "neighbor 10.0.1.2 remote-as 64520"
INVALID = "neighbor 10.0.1.2 remote-as 64530"


def batch(*lines, node="T1", kind="config"):
    return {"node": node, "lines": list(lines), "command_type": kind}


def replay(
    arm, choices, read=lambda *_: UP, ack=lambda *_: {"success": True}, remaining=lambda: 600
):
    events = []
    it = iter(choices)
    now = [0]
    stop = run(
        TASK_DEF,
        MODEL,
        arm,
        lambda _: next(it),
        ack,
        read,
        remaining,
        lambda **e: events.append(e),
        lambda: now[0],
        lambda t: now.__setitem__(0, now[0] + t),
    )
    return stop, events


class Contracts(unittest.TestCase):
    def test_pilot_payloads(self):
        for model in PANEL.values():
            for arm in ("H0", "HF"):
                payload = json.loads(Harness(TASK_DEF, model, arm).render(0, 0, 600))
                self.assertEqual(payload["model"], model)
                self.assertEqual(payload["provider"]["only"], [ROUTES[model]])
                self.assertFalse(payload["provider"]["allow_fallbacks"])
                self.assertTrue(payload["provider"]["require_parameters"])
                self.assertEqual(payload["reasoning"], {"effort": "low"})
                self.assertEqual(payload["max_tokens"], 16384)
                self.assertEqual(
                    [t["function"]["name"] for t in payload["tools"]], ["exec_command", "submit"]
                )
                prompt = payload["messages"][0]["content"]
                self.assertTrue(prompt.startswith(TASK_DEF.description))
                for prop in TASK_DEF.intent.properties:
                    self.assertNotIn(prop.id, prompt)

    def test_inflight_timeout(self):
        remaining = [1]

        def read(*_):
            remaining[0] = 0
            return UP

        stop, events = replay("HF", [choice(0, {})], read=read, remaining=lambda: remaining[0])
        self.assertEqual(stop, "time limit")
        self.assertFalse(any("dispatch" in e for e in events))
        self.assertEqual(sum("link" in e for e in events), 1)
        self.assertFalse(next(e["confirmed"] for e in events if "confirmed" in e))

    def test_monitor_only_with_settled_evidence(self):
        for arm in ("I4", "H0"):
            now = [0]
            events = []
            samples = iter([UP] * 9 + [DOWN] * 18)

            def decide(raw, now=now, events=events):
                if now[0] == 0:
                    return choice(1, batch(VALID))
                return choice(2, {})

            def dispatch(name, params, now=now):
                now[0] += 1
                return {"success": True}

            def clock(now=now):
                now[0] += 31
                return now[0]

            stop = run(
                TASK_DEF,
                MODEL,
                arm,
                decide,
                dispatch,
                lambda *_, it=samples: next(it),
                lambda: 600,
                lambda events=events, **e: events.append(e),
                clock,
            )
            self.assertEqual(stop, "submitted")
            self.assertEqual(probes(events)["C2"]["lost"], 9)
            request = [e["serialized"] for e in events if "serialized" in e][-1]
            self.assertEqual("Established sessions lost" in request, arm == "I4")

    def test_parser_and_environment_failures(self):
        for result, category in [
            ({"success": False, "exit_code": -1, "stderr": "timeout"}, "unknown_batch"),
            (
                {"success": False, "exit_code": 1, "stdout": "% No such neighbor"},
                "other_nonzero_batch",
            ),
            (
                {"success": True, "exit_code": 0, "stderr": "% Unknown command: " + VALID},
                "diagnosed_line",
            ),
            (
                {"success": False, "exit_code": 1, "stdout": "% Command incomplete."},
                "unattributed_diagnostic",
            ),
        ]:
            _, events = replay(
                "I2", [choice(0, batch(VALID)), choice(1, {})], ack=lambda *_, r=result: r
            )
            self.assertEqual(probes(events)["R2"][category], 1)

    def test_topology(self):
        h = Harness(TASK_DEF, MODEL, "HF")
        fixture = json.loads((TASK / "bgp_gao_rexford.json").read_text())
        addresses = {}
        for entry in fixture["preconfiguration"]:
            tokens = shlex.split(entry["command"])
            for i, s in enumerate(tokens):
                if s.startswith("interface eth"):
                    addresses[entry["node"] + ":" + s.split()[1]] = (
                        tokens[i + 2].split()[2].split("/")[0]
                    )
        asns = {
            "T1": 64510,
            "T2": 64520,
            "M1": 64530,
            "M2": 64540,
            "C1": 64550,
            "C2": 64560,
            "D": 64570,
        }
        expected = {n: {} for n in asns}
        for link in fixture["topology"]["links"]:
            a, b = link["endpoints"]
            for x, y in ((a, b), (b, a)):
                n, p = x.split(":")[0], y.split(":")[0]
                expected[n][addresses[y]] = asns[p]
                role = "peer" if n[0] == p[0] else ("customer" if x == a else "provider")
                pref = {"customer": "high", "provider": "low", "peer": "middle"}[role]
                export = "all used routes" if role == "customer" else "own and customer routes only"
                self.assertIn(
                    f"{n} from {p} ({role}): import {pref} preference, export {export}.",
                    h.checklist,
                )
        self.assertEqual(expected, h.pairs)
        self.assertEqual(len(h.checklist), 18)
        for prop in fixture["intent"]["properties"][:9]:
            node, ip = h.sessions[prop["id"][8:].replace("_", "-")]
            self.assertEqual(node, prop["evaluation"]["target_node"])
            self.assertIn(ip, prop["evaluation"]["command"])

    def test_grid(self):
        self.assertEqual(len(ARMS), 16)
        traces = {}
        for arm in ARMS:
            stop, events = replay(arm, reference(arm))
            self.assertEqual(stop, "submitted", arm)
            self.assertEqual(sum(len(e.get("declarations", [])) for e in events), 18)
            traces[arm] = [e for e in events if "private_counter" not in e and "at" not in e]
            for e in events:
                if "serialized" in e:
                    last = json.loads(e["serialized"])["messages"][-1]["content"]
                    for k, label in [
                        ("I1", "Neighbor address"),
                        ("I3", "Policy checklist"),
                        ("I5", "Remaining budget"),
                    ]:
                        self.assertEqual(label in last, k in ARMS[arm])
        self.assertEqual(traces["H0"], traces["inert"])

    def test_guard(self):
        lines = [
            VALID,
            INVALID,
            VALID.upper(),
            "neighbor 10.0.1.2 remote-as",
            "neighbor 10.0.1.2 rem 64520",
        ]
        self.assertEqual(
            [r["kind"] for r in declarations(lines, {"10.0.1.2": 64520})],
            ["valid", "invalid", "valid", "malformed", "unsupported"],
        )
        self.assertFalse(declarations(["no " + VALID, "neighbor 10.0.1.2 route-map X in"], {}))
        for arm in set(ARMS) - {"all", "router"}:
            stop, ev = replay(
                arm, [choice(1, batch(*lines), batch(VALID), batch(INVALID, kind="read"), {})]
            )
            self.assertEqual(stop, "submitted")
            if "G1" in ARMS[arm]:
                self.assertEqual(len(next(e["blocked_valid"] for e in ev if "guard" in e)), 2)
                self.assertEqual(
                    [
                        shlex.split(e["params"]["command"])[2::2]
                        for e in ev
                        if e.get("dispatch") == "exec_command"
                    ],
                    [[VALID]],
                )

    def test_gate(self):
        for bad in [DOWN, ("", "timeout", -1), ("BGP state = Established", "", 1)]:
            reads = iter([UP] * 9 + [bad] * 9 + [UP] * 9)
            stop, ev = replay(
                "HF", [choice(0, batch(VALID), {}), choice(1, {})], lambda *_, it=reads: next(it)
            )
            self.assertEqual(stop, "submitted")
            self.assertEqual([e["confirmed"] for e in ev if "confirmed" in e], [False, True])
            request = [e["serialized"] for e in ev if "serialized" in e][-1]
            self.assertIn("G2 cannot", request)
            self.assertEqual("Established sessions lost" in request, bad == DOWN)
        self.assertEqual(replay("H0", [choice(0, {})], lambda *_: DOWN)[0], "submitted")
        stop, ev = replay("G2", [choice(i, {}) for i in range(50)], lambda *_: DOWN)
        self.assertEqual(stop, "decision limit")
        self.assertFalse(any("dispatch" in e for e in ev))
        self.assertEqual(losses({"a": True, "b": None}, {"b": False}), [])
        self.assertIsNone(session_state("BGP state = Established\nBGP state = Idle", "", 0))

    def test_diagnostics(self):
        result = {"success": True, "stdout": "% Unknown command: " + VALID}
        self.assertEqual(diagnostics(result, [VALID])[0]["commands"], [VALID])
        self.assertFalse(diagnostics({"stderr": "% No such neighbor", "success": False}, [VALID]))
        for arm in ("I2", "H0", "HF"):
            _, ev = replay(arm, [choice(0, batch(VALID)), choice(1, {})], ack=lambda *_: result)
            self.assertEqual(
                "FRR parser diagnostics" in [e["serialized"] for e in ev if "serialized" in e][-1],
                arm != "H0",
            )

    def test_limits(self):
        a = batch("show ip bgp", kind="read")
        stop, ev = replay("I5", [choice(0, *([a] * 49)), choice(1, a, {})])
        self.assertEqual(stop, "command limit")
        last = json.loads([e["serialized"] for e in ev if "serialized" in e][-1])
        self.assertIn('"batches": 1,', last["messages"][-1]["content"])
        self.assertEqual(replay("H0", [choice(1, a)] * 2)[0], "invalid call id")
        self.assertEqual(
            replay("H0", [choice(1, a)], ack=lambda *_: None)[0], "missing acknowledgement"
        )
        self.assertEqual(replay("HF", [], remaining=lambda: 0)[0], "time limit")

    def test_order_and_clipping(self):
        results = []
        for arm in ("I1", "order"):
            h = Harness(TASK_DEF, MODEL, arm)
            for s in ("x" * 6000, "latest"):
                h.body["messages"].extend(
                    [{"role": "assistant", "content": "query"}, {"role": "tool", "content": s}]
                )
            raw = h.render(2, 2, 500, 12000)
            self.assertNotIn(b"xxxx", raw)
            last = json.loads(raw)["messages"][-1]["content"]
            self.assertEqual(last.startswith("latest"), arm == "order")
            results.append(sorted(last.splitlines()))
            with self.assertRaises(ValueError):
                h.render(2, 2, 500, 100)
        self.assertEqual(*results)

    def test_workflows(self):
        for arm in ("router", "all"):
            h = Harness(TASK_DEF, MODEL, arm)
            for args in (batch("show ip bgp", kind="read"), batch(VALID, "do show ip bgp")):
                with self.assertRaises(ValueError):
                    h.prepare(args, lambda **e: None)
            h.configured.add("T1")
            if arm == "router":
                with self.assertRaises(ValueError):
                    h.prepare(batch(VALID, node="T2"), lambda **e: None)

    def test_allocations(self):
        rows = assignments(20261224)
        self.assertEqual(len(rows), 38)
        self.assertEqual(len({row["id"] for row in rows}), 38)
        self.assertEqual(rows, assignments(20261224))
        self.assertEqual(len(assignments(21, False, 20)), 1040)
        self.assertEqual(Counter(row["arm"] for row in rows), {"H0": 19, "HF": 19})
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual(a["block"], b["block"])
            self.assertNotEqual(a["arm"], b["arm"])
        record = {"assignment": rows[0], "status": "complete", "clean": True}
        self.assertEqual(remaining_blocks(rows, [record]), rows[1:])
        with self.assertRaises(ValueError):
            remaining_blocks(rows, [{**record, "clean": False}])
        with self.assertRaises(ValueError):
            remaining_blocks(assignments(20), [record])

    @unittest.skipUnless((STATE / "study.sqlite3").exists(), "private calibration unavailable")
    def test_saved_calibration(self):
        db = sqlite3.connect((STATE / "study.sqlite3").as_uri() + "?mode=ro", uri=True)
        try:
            events = [
                json.loads(row[0])
                for row in db.execute("select data from events where attempt=8 order by rowid")
            ]
        finally:
            db.close()
        if not events:
            self.skipTest("DeepSeek attempt unavailable")
        found = []
        for e in events:
            if e.get("dispatch") == "exec_command":
                lines = shlex.split(e["params"]["command"])[2::2]
            if "observation" in e:
                found.extend(diagnostics(e["observation"], lines))
        self.assertEqual(len(found), 7)
        self.assertTrue(
            all(
                m["commands"] == ["ip community-list standard CL-CUST permit 65000:200"]
                for m in found
            )
        )

    def test_observation_boundaries(self):
        text = """Current configuration:
router bgp 64510
 neighbor 10.0.1.2 remote-as 64520
 address-family ipv4 unicast
  neighbor 10.0.1.2 route-map A in
  neighbor 10.0.1.2 route-map B out
 exit-address-family
route-map A permit 1
"""
        self.assertEqual(list(attachments((text, "", 0)).values()), [True, False])
        self.assertIsNone(attachments((text, "timeout", -1)))
        self.assertIsNone(attachments((text.replace("route-map", "prefix-list"), "", 0)))
        events = [
            {"stop_evidence": {}},
            {"stop_evidence": {"a": False}},
            {"stop": "command limit"},
            {
                "comparison": {
                    "before": {"a": True, "b": None, "c": True},
                    "after": {"a": False, "b": False, "c": True},
                }
            },
        ]
        result = probes(events)
        self.assertEqual(result["C1"], {"unknown": 1, "premature": 1})
        self.assertEqual(result["C2"], {"unknown": 1, "lost": 1, "retained": 1})
        self.assertEqual(result["C3"], {"limit": 1})

    def test_malformed_and_retry(self):
        invalid = choice(0, batch(VALID))
        invalid["message"]["tool_calls"][0]["function"]["arguments"] = "{"
        stop, events = replay(
            "HF", [invalid, choice(1, batch(INVALID)), choice(2, batch(VALID), {})]
        )
        self.assertEqual(stop, "submitted")
        self.assertEqual(sum("refused" in e for e in events), 2)
        self.assertEqual(probes(events)["dispatched"], {"valid": 1})


if __name__ == "__main__":
    unittest.main()
