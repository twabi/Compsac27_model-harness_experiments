"""Blind the first-discrepancy detector to labels on copies of a verified HF replay."""
import json
import random
import shlex
from collections import Counter
from copy import deepcopy
from pathlib import Path

from harness_audit import audit, rescore
from interventions import declarations, topology
from study import TASK


def diagnose(events):
    pairs, _, _ = topology(json.loads((TASK / "bgp_gao_rexford.json").read_text())["description"])
    expected = {}
    applied = {}
    pending = None
    scored = False
    for event in events:
        if "serialized" in event:
            message = json.loads(event["serialized"])["messages"][-1]["content"]
            table = "Neighbor address to remote AS: " + json.dumps(pairs)
            if table not in message:
                return "mediation"
        if "proposal" in event:
            fn = event["proposal"]["function"]
            if fn["name"] == "exec_command":
                if pending:
                    return "unknown"
                pending = json.loads(fn["arguments"])
                if any(
                    r["kind"] == "invalid"
                    for r in declarations(pending["lines"], pairs[pending["node"]])
                ):
                    return "proposal"
        if event.get("dispatch") == "exec_command":
            if not pending:
                return "unknown"
            params = event["params"]
            node = params["node"]
            if node != pending["node"] or shlex.split(params["command"])[2::2] != pending["lines"]:
                return "mediation"
            expected[node] = {r["line"] for r in declarations(pending["lines"], pairs[node])}
        if pending and "observation" in event:
            if not event["observation"].get("success"):
                return "unknown"
            pending = None
        if "readback" in event:
            text, err, code = event["readback"]
            if code or err or "Current configuration:" not in text:
                return "unknown"
            applied[event["router"]] = {line.strip() for line in text.splitlines()}
        if "checks" in event:
            if pending or expected.keys() != pairs.keys() or applied.keys() != pairs.keys():
                return "unknown"
            if any(not lines <= applied[node] for node, lines in expected.items()):
                return "environment"
            bits = rescore(event["checks"])
            if (
                bits != {p["property_id"]: p["satisfied"] for p in event["checks"]}
                or sum(bits.values()) != event["score"]
            ):
                return "evaluation"
            scored = True
    return "clean" if scored else "unknown"


def challenge(path):
    if audit(path)["score"] != 45:
        raise ValueError("Expected verified reference replay")
    source = [json.loads(line) for line in Path(path).read_text().splitlines()]
    cases = []
    labels = []
    for kind in ("clean", "proposal", "dispatch", "table", "environment", "evaluation", "missing"):
        events = deepcopy(source)

        def first(key, events=events):
            return next(e for e in events if key in e)

        good = "neighbor 10.0.1.2 remote-as 64520"
        bad = good.replace("64520", "64530")
        if kind == "proposal":
            fn = first("proposal")["proposal"]["function"]
            fn["arguments"] = fn["arguments"].replace(good, bad)
        elif kind == "dispatch":
            params = first("dispatch")["params"]
            params["command"] = params["command"].replace(good, bad)
        elif kind == "table":
            event = first("serialized")
            body = json.loads(event["serialized"])
            message = body["messages"][-1]
            prefix, table = message["content"].rsplit("Neighbor address to remote AS: ", 1)
            table, suffix = table.split("\n", 1)
            rows = json.loads(table)
            del rows["T1"]["10.0.1.2"]
            message["content"] = (
                prefix + "Neighbor address to remote AS: " + json.dumps(rows) + "\n" + suffix
            )
            event["serialized"] = json.dumps(body)
        elif kind == "environment":
            event = next(e for e in events if e.get("router") == "T1")
            event["readback"][0] = event["readback"][0].replace(good, bad)
        elif kind == "evaluation":
            event = first("checks")
            event["checks"][0]["satisfied"] = False
            event["score"] -= 1
        elif kind == "missing":
            events.remove(first("readback"))
        cases.append(events)
        labels.append(
            {"dispatch": "mediation", "table": "mediation", "missing": "unknown"}.get(kind, kind)
        )
    order = list(range(len(cases)))
    random.Random(38).shuffle(order)
    predictions = {i: diagnose(cases[i]) for i in order}
    matrix = Counter((labels[i], p) for i, p in predictions.items())
    return matrix


if __name__ == "__main__":
    import sys

    matrix = challenge(sys.argv[1])
    print(matrix)
    if any(a != b for a, b in matrix):
        raise SystemExit("Fault localization failed")
