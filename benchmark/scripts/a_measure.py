"""Study A measurements over immutable events, also usable on the pilot ledger."""
import json
import sqlite3
from collections import Counter, defaultdict

from harness_audit import probes
from harness_loop import session_state
from interventions import ARMS, WORKFLOW, declarations, topology
from smoke_bgp import command_for
from study import TASK


def inspect_call(call, pairs):
    """Re-evaluate the shared access rule independently of which arm was assigned."""
    result = {"stage": "unprocessed", "base": "malformed", "rows": []}
    try:
        fn = call["function"]
        args = json.loads(fn["arguments"])
        if fn["name"] == "submit" and args == {}:
            result["base"] = "submit"
            return result
        if fn["name"] != "exec_command" or not isinstance(args, dict):
            return result
        node = args["node"]
        if node not in pairs:
            result["base"] = "unknown_target"
            return result
        lines = args["lines"]
        if not isinstance(lines, list) or not all(isinstance(line, str) for line in lines):
            return result
        result.update(node=node, lines=lines, rows=declarations(lines, pairs[node]), base="access")
        result["command"] = command_for(args, pairs)
        read = all(line.strip().lower().startswith(("show ", "do show ")) for line in lines)
        result["base"] = (
            "eligible" if args["command_type"] == ("read" if read else "config") else "label"
        )
    except (KeyError, ValueError, TypeError):
        pass
    return result


def context(turn, raw):
    messages = json.loads(raw)["messages"]
    kept = sum(m["role"] == "assistant" for m in messages)
    if kept > turn or (turn and not kept):
        raise ValueError("History does not contain the latest decision")
    return {
        "turn": turn,
        "dropped_turns": list(range(turn - kept)),
        "kept_turns": kept,
        "bytes": len(raw.encode()),
        "allowance": 114688,
        "headroom": 4096,
    }


def final_comparison(events, links):
    """Close only a still-open change group using the existing settled final reads."""
    sample = {}
    before = None
    checks = []
    for e in events:
        if "link" in e:
            sample[e["link"]] = e["state"]
        if "comparison" in e:
            before = None
        if (
            e.get("dispatch") == "exec_command"
            and e["params"]["command_type"] == "config"
            and before is None
        ):
            before = sample.copy()
            sample = {}
        if "checks" in e:
            checks = e["checks"]
    if before is None:
        return None
    after = dict.fromkeys(links)
    for p in checks:
        if p["property_id"].startswith("session_") and not p.get("error_message"):
            key = p["property_id"][8:].replace("_", "-")
            if key in after:
                after[key] = session_state(p["observation_raw"], "", 0)
    return {
        "before": before,
        "after": after,
        "lost": [k for k in links if before.get(k) is True and after[k] is False],
        "source": "final read only",
    }


def response_windows(calls, requests, comparisons, features, pairs):
    """Only the first model decision after visible feedback can be an immediate response."""
    outcomes = Counter()
    for (turn, _), item in calls.items():
        next_turn = turn + 1
        follow = [v for (t, _), v in calls.items() if t == next_turn]
        observed = next_turn in requests and any(t == next_turn for t, _ in calls)
        if item["stage"] == "G1":
            same = [v for v in follow if v.get("node") == item.get("node")]
            # Require an exact replacement at the same address for wrong-AS faults.
            # This deliberately leaves ambiguous, unsupported or off-link repairs unscored.
            required = Counter(
                " ".join(r["line"].lower().split()) for r in item["rows"] if r["kind"] == "valid"
            )
            invalid = [r for r in item["rows"] if r["kind"] == "invalid"]
            for r in invalid:
                ip = r["line"].split()[1]
                if ip in pairs[item["node"]]:
                    required[f"neighbor {ip} remote-as {pairs[item['node']][ip]}"] += 1
                else:
                    observed = False
            if not invalid or any(r["kind"] not in ("valid", "invalid") for r in item["rows"]):
                outcomes["G1_ambiguous_batch"] += 1
                continue
            retried = Counter(
                " ".join(r["line"].lower().split())
                for v in same
                if v["stage"] == "dispatch"
                for r in v["rows"]
                if r["kind"] == "valid"
            )
            repaired = required <= retried
            outcomes[
                "G1_unobserved"
                if not observed
                else "G1_valid_retry_preserving_pairs"
                if repaired
                else "G1_no_matching_retry"
            ] += 1
        if item["stage"] == "G2":
            changed = False
            for v in follow:
                if v["base"] == "submit":
                    break
                if v["stage"] == "dispatch":
                    changed = True
                    break
            outcomes[
                "G2_unobserved"
                if not observed
                else "G2_action_before_stop"
                if changed
                else "G2_no_action"
            ] += 1
        if "I2" in features:
            for diagnostic in item.get("diagnostics", []):
                text = diagnostic["message"].partition(":")[2].strip()
                if (
                    not observed
                    or not text
                    or len(diagnostic["commands"]) != 1
                    or text != diagnostic["commands"][0].strip()
                ):
                    outcomes["I2_unobserved"] += 1
                    continue
                lines = [
                    s.strip()
                    for v in follow
                    if v.get("node") == item.get("node")
                    for s in v.get("lines", [])
                ]
                outcomes[
                    "I2_repeated" if text in lines else "I2_other_lines" if lines else "I2_no_retry"
                ] += 1
    if "I4" in features:
        for i, c in enumerate(comparisons):
            for link in c["lost"]:
                if c.get("source") == "final read only" or c["next_turn"] not in requests:
                    outcomes["I4_unobserved"] += 1
                    continue
                state = next(
                    (
                        later["after"].get(link)
                        for later in comparisons[i + 1 :]
                        if later.get("next_turn", 100) > c["next_turn"]
                    ),
                    None,
                )
                outcomes[
                    "I4_unobserved"
                    if state is None
                    else "I4_restored"
                    if state
                    else "I4_still_down"
                ] += 1
    return outcomes


def measure(events, arm):
    pairs, links, checklist = topology(
        json.loads((TASK / "bgp_gao_rexford.json").read_text())["description"]
    )
    features = ARMS[arm]
    calls = {}
    requests = {}
    comparisons = []
    violations = []
    alerts = []
    errors = []
    previous = []
    previous_observation = None
    turn = -1
    for e in events:
        if "serialized" in e:
            turn = e["turn"]
            raw = e["serialized"]
            requests[turn] = context(turn, raw)
            messages = json.loads(raw)["messages"]
            last = messages[-1]["content"]
            kept = previous[len(requests[turn]["dropped_turns"]) :]
            retained = [
                [call["id"] for call in msg["tool_calls"]]
                for msg in messages
                if msg["role"] == "assistant"
            ]
            replies = [msg["tool_call_id"] for msg in messages if msg["role"] == "tool"]
            if kept != retained or replies != [cid for group in kept for cid in group]:
                violations.append([turn, "history group mismatch"])
            if requests[turn]["bytes"] + 4096 > 114688:
                violations.append([turn, "context allowance exceeded"])
            if turn and previous_observation is not None:
                result = json.dumps(previous_observation)
                if not (
                    last.startswith(result + "\n") if arm == "order" else last.endswith(result)
                ):
                    violations.append([turn, "latest result placement"])
            for feature, label, value in (
                ("I1", "Neighbor address to remote AS", pairs),
                ("I2", "FRR parser diagnostics", errors),
                ("I3", "Policy checklist", checklist),
                ("I4", "Established sessions lost", alerts),
            ):
                if feature in features and value and label + ": " + json.dumps(value) not in last:
                    violations.append([turn, feature, "missing feedback"])
            if (
                "I5" in features
                and f'Remaining budget: {{"decisions_including_this": {50-turn}, "batches": {50-e["commands"]},'
                not in last
            ):
                violations.append([turn, "I5", "budget mismatch"])
            requests[turn]["dropped_call_ids"] = [
                call for ids in previous[: len(requests[turn]["dropped_turns"])] for call in ids
            ]
            alerts = []
            errors = []
        if "observation" in e:
            previous_observation = e["observation"]
        if "choice" in e:
            choice = e["choice"]
            proposals = (choice.get("message") or {}).get("tool_calls") or []
            previous.append([c.get("id") for c in proposals if isinstance(c, dict)])
            for index, call in enumerate(proposals):
                calls[turn, index] = inspect_call(call, pairs)
        if "proposal" in e:
            item = calls[e["turn"], e["index"]]
            item["stage"] = "pending"
        if e.get("guard") == "G1":
            item["stage"] = "G1"
        if "refused" in e and item["stage"] == "pending":
            if item["base"] == "submit":
                item["stage"] = "G2" if "G2" in features else "workflow"
            else:
                item["stage"] = "workflow" if item["base"] == "eligible" else "base"
        if "dispatch" in e:
            item["stage"] = "dispatch"
            if e["dispatch"] == "exec_command":
                if (
                    item.get("command") != e["params"]["command"]
                    or item.get("node") != e["params"]["node"]
                ):
                    violations.append([turn, "effective command differs"])
            elif "G2" in features and not item.get("confirmed"):
                violations.append([turn, "unconfirmed submission"])
        if "stop_evidence" in e:
            states = e["stop_evidence"]
            item["confirmed"] = states.keys() == links.keys() and all(
                v is True for v in states.values()
            )
        if "diagnostics" in e:
            item["diagnostics"] = e["diagnostics"]
            errors.extend({"node": e["node"], **m} for m in e["diagnostics"])
        if "comparison" in e:
            comparisons.append({**e["comparison"], "next_turn": turn + 1})
            alerts.extend(e["comparison"]["lost"])
    counts = probes(events)
    counts["R1"] = Counter()
    stages = Counter()
    for (t, i), item in calls.items():
        base, stage = item["base"], item["stage"]
        rows = item["rows"]
        counts["R1"].update(r["kind"] for r in rows)
        if not rows and "lines" in item:
            counts["R1"]["absent"] += 1
        stages[f"calls_{stage}"] += 1
        if base == "submit" and stage in ("unprocessed", "pending") and "confirmed" not in item:
            counts["C1"]["unknown"] += 1
        if stage == "dispatch" and base not in ("eligible", "submit"):
            violations.append([t, i, "dispatch outside shared rule"])
        if stage in ("pending", "unprocessed"):
            continue
        if stage == "workflow" and arm not in WORKFLOW:
            violations.append([t, i, "unexpected refusal"])
        if stage == "G2" and item.get("confirmed"):
            violations.append([t, i, "false stop refusal"])
        if stage == "G1" and (base != "eligible" or not rows):
            violations.append([t, i, "guard without eligible batch"])
        if base == "eligible" and rows:
            stages["eligible_batches"] += 1
            stages["eligible_parsable"] += sum(r["kind"] in ("valid", "invalid") for r in rows)
            invalid = any(r["kind"] != "valid" for r in rows)
            if invalid:
                stages["would_refuse"] += 1
            if (stage == "G1") != ("G1" in features and invalid):
                violations.append([t, i, "guard mismatch"])
        for r in rows:
            if r["kind"] == "invalid":
                stages["invalid_" + stage] += 1
                if base == "eligible":
                    stages["invalid_eligible"] += 1
            if stage == "G1" and r["kind"] == "valid":
                stages["blocked_valid"] += 1
    final = final_comparison(events, links)
    if final:
        comparisons.append(final)
        counts["C2"] = probes([{"comparison": c} for c in comparisons])["C2"]
    counts["stability"] = Counter(e["stability"] for e in events if "stability" in e)
    counts["termination"] = Counter(e["stop"] for e in events if "stop" in e)
    counts["mediation"] = stages
    counts["responses"] = response_windows(calls, requests, comparisons, features, pairs)
    return {
        "counts": counts,
        "violations": violations,
        "context": list(requests.values()),
        "stages": [
            {"turn": t, "index": i, "base": v["base"], "stage": v["stage"]}
            for (t, i), v in calls.items()
        ],
        "final_comparison": final,
    }


def audit_pilot():
    from pilot import LEDGER

    db = sqlite3.connect(LEDGER.as_uri() + "?mode=ro", uri=True)
    totals = defaultdict(Counter)
    clipped = affected = 0
    for attempt, job in db.execute("SELECT id,job FROM attempts WHERE status='complete'"):
        events = [
            json.loads(d)
            for (d,) in db.execute(
                "SELECT data FROM events WHERE attempt=? ORDER BY rowid", (attempt,)
            )
        ]
        result = measure(events, job.rsplit("-", 1)[1])
        if result["violations"]:
            raise ValueError((attempt, result["violations"]))
        n = sum(bool(c["dropped_turns"]) for c in result["context"])
        clipped += n
        affected += bool(n)
        for k, v in result["counts"].items():
            totals[k].update(v)
    db.close()
    print("Requests with dropped history", clipped, "affected episodes", affected)
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    audit_pilot()
