"""Offline probes and independent scoring for recorded BGP validation events."""
import json
import re
import shlex
from collections import Counter
from pathlib import Path

from interventions import declarations, diagnostics, topology
from study import TASK


def rescore(checks):
    specs = json.loads((TASK / "bgp_gao_rexford.json").read_text())["intent"]["properties"]
    raw = {p["property_id"]: p["observation_raw"] for p in checks}
    if len(checks) != 45 or len(raw) != 45 or any(p.get("error_message") for p in checks):
        raise ValueError("Incomplete evaluation")
    bits = {}
    for p in specs:
        cond = p["evaluation"]["success_condition"]
        output = raw[p["id"]]
        if "contains_text" in cond:
            passed = cond["contains_text"] in output
        elif "contains_all" in cond:
            passed = all(t in output for t in cond["contains_all"])
        else:
            passed = bool(re.search(cond["pattern"], output, re.S | re.M)) == cond["must_match"]
        bits[p["id"]] = passed
    return bits


def attachments(raw):
    """Only direct, default IPv4 unicast route maps are identifiable here."""
    text, err, code = raw
    if err or code or "Current configuration:" not in text:
        return None
    neighbors = re.findall(r"^ neighbor ([\d.]+) remote-as \d+\s*$", text, re.M)
    maps = set(re.findall(r"^route-map (\S+) (?:permit|deny) ", text, re.M))
    af = re.findall(r"^ address-family ipv4 unicast\n(.*?)^ exit-address-family", text, re.S | re.M)
    if len(af) != 1 or "peer-group" in text or text.count("router bgp ") != 1:
        return None
    bound = {
        (ip, d): m
        for ip, m, d in re.findall(r"^  neighbor ([\d.]+) route-map (\S+) (in|out)$", af[0], re.M)
    }
    if not bound:
        return None
    return {(ip, d): bound.get((ip, d)) in maps for ip in neighbors for d in ("in", "out")}


def probes(events):
    pairs, _, _ = topology(json.loads((TASK / "bgp_gao_rexford.json").read_text())["description"])
    counts = {key: Counter() for key in ("R1", "dispatched", "R2", "R3", "C1", "C2", "C3")}
    routers = set()
    pending = None
    for e in events:
        if "declarations" in e:
            counts["R1"].update(r["kind"] for r in e["declarations"])
            if not e["declarations"]:
                counts["R1"]["absent"] += 1
        if e.get("dispatch") == "exec_command":
            p = e["params"]
            lines = shlex.split(p["command"])[2::2]
            counts["dispatched"].update(r["kind"] for r in declarations(lines, pairs[p["node"]]))
            pending = lines
        if "observation" in e and pending:
            ack = e["observation"]
            code = ack.get("exit_code") if isinstance(ack, dict) else None
            if not isinstance(code, int) or code < 0:
                counts["R2"]["unknown_batch"] += 1
            else:
                issues = diagnostics(ack, pending)
                # A vtysh error can abort the suffix. Only assign an exact command
                # when FRR quotes one unique proposed line.
                counts["R2"]["proposed_lines"] += len(pending)
                if issues:
                    counts["R2"]["diagnosed_batch"] += 1
                    for issue in issues:
                        command = issue["message"].partition(":")[2].strip()
                        if sum(line.strip() == command for line in pending) == 1:
                            counts["R2"]["diagnosed_line"] += 1
                        else:
                            counts["R2"]["unattributed_diagnostic"] += 1
                elif code:
                    counts["R2"]["other_nonzero_batch"] += 1
                else:
                    counts["R2"]["no_diagnostic_batch"] += 1
                    counts["R2"]["undetected_lines"] += len(pending)
            pending = None
        if "readback" in e:
            routers.add(e["router"])
            result = attachments(e["readback"])
            if result is None:
                counts["R3"]["unclassified_router"] += 1
            else:
                counts["R3"].update("attached" if v else "missing" for v in result.values())
        if "stop_evidence" in e:
            states = e["stop_evidence"]
            key = (
                "ready"
                if len(states) == 9 and all(states.values())
                else "premature"
                if False in states.values()
                else "unknown"
            )
            counts["C1"][key] += 1
        if "comparison" in e:
            c = e["comparison"]
            for k, after in c["after"].items():
                before = c["before"].get(k)
                if before is None or after is None:
                    counts["C2"]["unknown"] += 1
                elif before:
                    counts["C2"]["retained" if after else "lost"] += 1
        if "stop" in e:
            key = {
                "submitted": "submitted",
                "command limit": "limit",
                "decision limit": "limit",
                "time limit": "limit",
            }.get(e["stop"], "unknown")
            counts["C3"][key] += 1
    counts["R3"]["unobserved_router"] = 7 - len(routers)
    if pending:
        counts["R2"]["unknown_batch"] += 1
    return counts


def audit(path):
    events = [json.loads(line) for line in Path(path).read_text().splitlines()]
    vectors = []
    for event in events:
        if "checks" in event:
            bits = rescore(event["checks"])
            if (
                bits != {p["property_id"]: p["satisfied"] for p in event["checks"]}
                or sum(bits.values()) != event["score"]
            ):
                raise ValueError("Evaluation disagreement")
            vectors.append(bits)
    if len(vectors) != 2 or vectors[0] != vectors[1] or not events[-1].get("clean"):
        raise ValueError("Missing repeat, unstable vector or incomplete teardown")
    return dict(score=sum(vectors[0].values()), **probes(events))


if __name__ == "__main__":
    import sys

    for path in sys.argv[1:]:
        print(path, json.dumps(audit(path)))
