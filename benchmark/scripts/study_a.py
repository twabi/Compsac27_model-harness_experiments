"""Study A only. Preview schedules offline, collect only with an explicit live budget."""
import argparse
import fcntl
import hashlib
import json
import math
import sqlite3
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import docker
import pilot
from a_analysis import read_report
from a_measure import measure
from harness_plan import assignments
from interventions import ARMS
from study import STATE, database, latest, preflight, record, recover, spent

LEDGER = STATE / "study_a.sqlite3"
RESULTS_DIR = pilot.ROOT.parent / "results" / "study_a"
SEED = 20261225


def schedule(n):
    rows = assignments(SEED, pilot=False, repeats=n)
    h = hashlib.sha256(rows[0]["version"].encode())
    for filename in ("pilot.py", "study_a.py", "a_measure.py", "a_analysis.py"):
        h.update(Path(__file__).with_name(filename).read_bytes())
    for row in rows:
        row["version"] = h.hexdigest()
    if len(rows) != 52 * n or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Allocation mismatch")
    return rows


def freeze(db, rows, routes, p_star, margin):
    if not (0 < p_star <= 1 and 0 < margin <= 1):
        raise ValueError("Expected probabilities and quality margins in (0, 1]")
    policy = {
        "p_star": p_star,
        "margin": margin,
        "confidence": 0.95,
        "bootstrap_seed": SEED,
        "replicates": 10000,
        "primary_family": "Bonferroni 10",
        "arms": ARMS,
    }
    db.execute("CREATE TABLE IF NOT EXISTS manifest(id INTEGER PRIMARY KEY CHECK(id=1), data TEXT)")
    db.execute("CREATE INDEX IF NOT EXISTS episode_events ON events(attempt)")
    db.execute("CREATE INDEX IF NOT EXISTS assignment_attempts ON attempts(job)")
    payload = json.dumps({"rows": rows, "routes": routes, "policy": policy}, sort_keys=True)
    db.execute("INSERT OR IGNORE INTO manifest VALUES(1,?)", (payload,))
    if db.execute("SELECT data FROM manifest").fetchone()[0] != payload:
        raise SystemExit(
            "Study A manifest, endpoints, thresholds or code changed. Review before resuming."
        )


def pending_rows(db, rows, retry=None):
    by_id = {row["id"]: row for row in rows}
    attempts = db.execute("SELECT * FROM attempts ORDER BY id").fetchall()
    latest_by_job = {}
    for attempt in attempts:
        row = by_id.get(attempt["job"])
        if row is None or attempt["version"] != row["version"]:
            raise SystemExit("Study A history does not match manifest order")
        if attempt["pending"]:
            raise SystemExit("Reconcile pending charges before resuming")
        if attempt["status"] == "complete":
            if (
                not attempt["clean"]
                or attempt["score"] is None
                or not 0 <= attempt["score"] <= 45
                or attempt["stop"] not in pilot.ELIGIBLE
            ):
                raise SystemExit("Invalid completed assignment")
        latest_by_job[attempt["job"]] = attempt
    retry_job = None
    if retry is not None:
        target = next((a for a in attempts if a["id"] == retry), None)
        if (
            target is None
            or latest_by_job.get(target["job"])["id"] != retry
            or target["status"] == "complete"
        ):
            raise SystemExit(f"Attempt #{retry} is not an interrupted assignment to replace")
        retry_job = target["job"]
    queue = []
    if retry_job is not None:
        queue.append(by_id[retry_job])
    for row in rows:
        if row["id"] not in latest_by_job and row["id"] != retry_job:
            queue.append(row)
    return queue


def resume_index(db, rows, retry):
    return len(rows) - len(pending_rows(db, rows, retry))


def export_run(export_dir, db, rows, row, attempt, elapsed, errors=None, audit=None):
    export_dir = Path(export_dir)
    runs_dir = export_dir / "runs" / row["instance"]
    runs_dir.mkdir(parents=True, exist_ok=True)
    saved = db.execute("SELECT * FROM attempts WHERE id=?", (attempt,)).fetchone()
    events = trace(db, attempt)

    checks = next((e["checks"] for e in events if "checks" in e), [])
    repeat_checks = next((e["repeat_checks"] for e in events if "repeat_checks" in e), None)
    repeat_score = next((e["repeat_score"] for e in events if "repeat_score" in e), None)
    stability = next((e["stability"] for e in events if "stability" in e), None)
    final_state = {
        e["router"]: e["readback"][0]
        for e in events
        if "router" in e and isinstance(e.get("readback"), list) and e["readback"]
    }

    execution_log = []
    reasoning_trace = []
    token_usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "cached_tokens": 0,
        "total_tokens": 0,
    }
    fingerprints = set()
    dispatched = 0
    failed_cmds = 0
    turns = 0
    for e in events:
        if "response" in e and isinstance(e["response"], dict):
            turns += 1
            resp = e["response"]
            fingerprints.add(resp.get("system_fingerprint") or "unreported")
            u = resp.get("usage") or {}
            token_usage["prompt_tokens"] += u.get("prompt_tokens") or 0
            token_usage["completion_tokens"] += u.get("completion_tokens") or 0
            token_usage["total_tokens"] += u.get("total_tokens") or 0
            token_usage["reasoning_tokens"] += (u.get("completion_tokens_details") or {}).get(
                "reasoning_tokens"
            ) or 0
            token_usage["cached_tokens"] += (u.get("prompt_tokens_details") or {}).get(
                "cached_tokens"
            ) or 0
        if "choice" in e and isinstance(e["choice"], dict):
            msg = e["choice"].get("message") or {}
            reasoning_trace.append(
                {
                    "step": len(reasoning_trace) + 1,
                    "finish_reason": e["choice"].get("finish_reason"),
                    "reasoning": msg.get("reasoning"),
                    "content": msg.get("content"),
                    "tool_calls": msg.get("tool_calls") or [],
                }
            )
        if "dispatch" in e:
            dispatched += 1
            p = e.get("params") or {}
            execution_log.append(
                f"DISPATCH {e['dispatch']} node={p.get('node')} type={p.get('command_type')} cmd={p.get('command')}"
            )
        elif "refused" in e:
            failed_cmds += 1
            obs = e.get("observation") or {}
            execution_log.append(f"REFUSED {obs.get('error')}")
        elif "observation" in e and isinstance(e["observation"], dict):
            if not e["observation"].get("success", True):
                failed_cmds += 1

    score = saved["score"]
    status = saved["status"]
    now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    run_payload = {
        "run_id": f"{row['id']}_attempt{attempt}",
        "timestamp": now_iso,
        "task_id": row["instance"],
        "testee_id": f"{row['model'].replace('/', '_')}_{row['arm']}",
        "testee_type": "harness_study_a",
        "evaluation_mode": "multi_turn",
        "model_version": row["model"],
        "arm": row["arm"],
        "block": row["block"],
        "attempt": attempt,
        "status": status,
        "success": bool(status == "complete" and score == 45),
        "property_results": checks,
        "repeat_property_results": repeat_checks,
        "scoring": {
            "completeness": (score / 45) if score is not None else None,
            "score": score,
            "max_score": 45,
            "repeat_score": repeat_score,
            "stability": stability,
        },
        "metrics": {
            "total_time": round(elapsed, 2),
            "turns_to_complete": turns,
            "total_commands": dispatched,
            "failed_commands": failed_cmds,
            "termination_reason": saved["stop"],
            "clean_teardown": bool(saved["clean"]),
            "cost_usd": saved["billed"],
            "pending_usd": saved["pending"],
            "token_usage": token_usage,
            "served_fingerprints": sorted(fingerprints),
        },
        "execution_log": execution_log,
        "errors": list(errors or []),
        "final_state": final_state or None,
        "reasoning_trace": reasoning_trace,
        "audit": audit,
        "assignment": row,
    }
    run_file = runs_dir / f"{row['id']}_attempt{attempt}.json"
    tmp_file = run_file.with_suffix(".json.tmp")
    tmp_file.write_text(json.dumps(run_payload, indent=2, default=str))
    tmp_file.replace(run_file)

    latest_rows = db.execute(
        """SELECT a.job, a.status FROM attempts a
        INNER JOIN (SELECT job, MAX(id) AS max_id FROM attempts GROUP BY job) m
        ON a.id = m.max_id"""
    ).fetchall()
    completed = sum(1 for r in latest_rows if r["status"] == "complete")
    skipped = sum(1 for r in latest_rows if r["status"] != "complete")
    info_file = export_dir / "session_info.json"
    started_at = now_iso
    if info_file.exists():
        try:
            started_at = json.loads(info_file.read_text()).get("started_at", now_iso)
        except Exception:
            pass
    info_payload = {
        "session_name": "study_a",
        "study_type": "harness_ablation_multi_turn",
        "started_at": started_at,
        "updated_at": now_iso,
        "tasks": sorted({r["instance"] for r in rows}),
        "models": sorted({r["model"] for r in rows}),
        "arms": list(ARMS),
        "total_planned_runs": len(rows),
        "completed_runs": completed,
        "skipped_runs": skipped,
        "remaining_runs": len(rows) - completed - skipped,
        "cumulative_cost_usd": round(spent(db), 7),
        "ledger": str(LEDGER),
    }
    info_tmp = info_file.with_suffix(".json.tmp")
    info_tmp.write_text(json.dumps(info_payload, indent=2))
    info_tmp.replace(info_file)


def trace(db, attempt):
    return [
        json.loads(r[0])
        for r in db.execute("SELECT data FROM events WHERE attempt=? ORDER BY rowid", (attempt,))
    ]


def verify_snapshot(checks):
    bits = pilot.rescore(checks)
    if bits != {p["property_id"]: p["satisfied"] for p in checks}:
        raise ValueError("Evaluation disagreement")
    return bits


def evaluate_twice(read_checks, log):
    """The first vector is immutable. The repeat is a stability diagnostic only."""
    checks = read_checks()
    log(checks=checks)
    first = verify_snapshot(checks)
    log(score=sum(first.values()))
    try:
        repeat = read_checks()
    except Exception as exc:
        log(stability="unavailable", repeat_error=type(exc).__name__)
        return
    log(repeat_checks=repeat)
    try:
        second = verify_snapshot(repeat)
    except (ValueError, TypeError, KeyError) as exc:
        log(stability="unavailable", repeat_error=type(exc).__name__)
        return
    changed = [k for k in first if first[k] != second[k]]
    log(
        stability="changed" if changed else "matched",
        changed=changed,
        repeat_score=sum(second.values()),
    )


def episode(row, choose, log):
    task = preflight()
    for node in task.topology.nodes:
        node.image = pilot.IMAGE
    lab = pilot.TrackedLab(log)
    session = pilot.InteractiveSession(
        task,
        infrastructure=lab,
        turn_limit=50,
        time_limit=600,
        convergence_timeout=task.convergence.timeout_seconds,
    )
    try:
        ctx = session.start()
        read = partial(pilot.read_router, session, ctx)
        stop = pilot.run(
            task,
            row["model"],
            row["arm"],
            choose,
            pilot.dispatch_for(session),
            read,
            lambda: session.get_session_status().time_remaining,
            log,
        )
        log(stop=stop)
        time.sleep(task.convergence.timeout_seconds)
        for node in ctx.nodes:
            log(router=node, readback=read(node, "vtysh -c 'show running-config'"))

        def read_checks():
            return [
                p.model_dump(mode="json")
                for p in pilot.PropertyEvaluator().evaluate_all_properties(
                    lab, ctx.topology_id, task.intent.properties
                )
            ]

        evaluate_twice(read_checks, log)
        if stop not in pilot.ELIGIBLE:
            raise RuntimeError(f"Review termination: {stop}")
    finally:
        if not session.teardown():
            raise RuntimeError("Verify Study A cleanup")
        if getattr(session, "_topology_id", None):
            log(clean=True)


def campaign(db, rows, budget, send, retry=None, verify_block=None, export_dir=None):
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("Invalid budget")
    manifest = json.loads(db.execute("SELECT data FROM manifest").fetchone()[0])
    if rows != manifest["rows"]:
        raise SystemExit("Run order differs from frozen assignments")
    recover(db)
    queue = pending_rows(db, rows, retry)
    checked = None
    for row in queue:
        if verify_block and checked != row["block"]:
            verify_block(row["model"])
            checked = row["block"]
        model = row["model"]
        _, p, o = pilot.PRICES[model]
        if spent(db) + (114688 * p + 16384 * o) / 1e6 > budget:
            raise SystemExit(
                "Insufficient budget for a full-size call. Paused between assignments."
            )
        previous = latest(db, row["id"])
        attempt = db.execute(
            "INSERT INTO attempts(job,version,started) VALUES(?,?,?)",
            (row["id"], row["version"], time.time()),
        ).lastrowid
        log = partial(record, db, attempt)
        log(assignment=row, replaces=previous["id"] if previous else None, budget=budget)
        print(f"{row['order']}/{len(rows)} {row['id']} attempt {attempt}", flush=True)
        t0 = time.monotonic()
        try:
            episode(row, partial(pilot.decide, db, log, model, budget, send), log)
            saved = latest(db, row["id"])
            if (
                not saved["clean"]
                or saved["pending"]
                or saved["score"] is None
                or saved["stop"] not in pilot.ELIGIBLE
            ):
                raise RuntimeError("Incomplete episode")
            events = trace(db, attempt)
            audit = measure(events, row["arm"])
            versions = sorted(
                {
                    e["response"].get("system_fingerprint") or "unreported"
                    for e in events
                    if "response" in e
                }
            )
            log(audit=audit, served_fingerprints=versions)
            if len(versions) > 1:
                print("Mixed serving fingerprints in", row["block"], versions, flush=True)
            if audit["violations"]:
                raise RuntimeError("Mandatory mediation contract failed")
            log(status="complete")
            if export_dir is not None:
                export_run(export_dir, db, rows, row, attempt, time.monotonic() - t0, audit=audit)
        except KeyboardInterrupt:
            log(status="review", failure="KeyboardInterrupt", http_status=None)
            raise
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            log(
                status="review",
                failure=type(exc).__name__,
                error=str(exc),
                http_status=getattr(exc, "code", None),
            )
            if export_dir is not None:
                export_run(
                    export_dir, db, rows, row, attempt, time.monotonic() - t0, errors=[err_msg]
                )
            saved = latest(db, row["id"])
            if saved["pending"] or str(exc) == "Verify Study A cleanup":
                raise
            print(
                f"SKIPPED {row['id']} attempt {attempt} ({err_msg}), cumulative USD {spent(db):.6f}",
                flush=True,
            )
            continue
        print(f"{saved['stop']} {saved['score']}/45, cumulative USD {spent(db):.6f}", flush=True)


def report(path):
    if not path.exists():
        print("Study A has not started.")
        return
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    db.execute("BEGIN")
    rows = json.loads(db.execute("SELECT data FROM manifest").fetchone()[0])["rows"]
    done = db.execute("SELECT count(*) FROM attempts WHERE status='complete'").fetchone()[0]
    skipped = db.execute(
        """SELECT count(*) FROM attempts a
        INNER JOIN (SELECT job, MAX(id) AS max_id FROM attempts GROUP BY job) m
        ON a.id = m.max_id WHERE a.status <> 'complete'"""
    ).fetchone()[0]
    print(f"{done}/{len(rows)} complete ({skipped} skipped), USD {spent(db):.7f} including reservations")
    for r in db.execute(
        "SELECT id,job,status,stop,score,clean,billed,pending FROM attempts ORDER BY id DESC LIMIT 5"
    ):
        print(*r)
    for model, n in db.execute(
        """SELECT json_extract(data,'$.response.model'),count(distinct json_extract(data,'$.response.system_fingerprint'))
        FROM events WHERE json_type(data,'$.response')='object' GROUP BY 1"""
    ):
        print(model, n, "distinct reported fingerprints")
    db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--analysis", action="store_true", help="Read-only primary analysis of the main ledger"
    )
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--n", type=int, help="Complete randomized blocks per model")
    parser.add_argument("--budget", type=float, help="Cumulative Study A inference USD")
    parser.add_argument("--p-star", type=float, help="Minimum acceptable exact-success probability")
    parser.add_argument(
        "--margin", type=float, help="Smallest material difference on the 0 to 1 quality scale"
    )
    parser.add_argument("--retry", type=int)
    args = parser.parse_args()
    if not args.live and any(
        x is not None for x in (args.retry, args.budget, args.p_star, args.margin)
    ):
        parser.error("Paid-run parameters require --live")
    if args.analysis:
        print(json.dumps(read_report(LEDGER), indent=2))
        return
    if not (args.plan or args.live or args.check):
        return report(LEDGER)
    if not args.n or args.n < 1:
        parser.error("Provide --n BLOCKS")
    if args.live and not (
        args.budget
        and 0 < args.budget <= 55
        and args.p_star
        and 0 < args.p_star <= 1
        and args.margin
        and 0 < args.margin <= 1
    ):
        parser.error("Specify --budget USD, --p-star and --margin for live collection")
    rows = schedule(args.n)
    if args.plan:
        for row in rows:
            print(json.dumps(row))
        return
    preflight()
    routes = pilot.endpoints()
    if pilot.IMAGE not in docker.from_env().images.get(pilot.IMAGE).attrs["RepoDigests"]:
        raise SystemExit("Missing pinned image")
    print(f"Verified {len(rows)} assignments, {len(routes)} routes and pinned image")
    if args.check:
        return
    key = pilot.load_key(pilot.ROOT.parent / ".env")
    if not key:
        raise SystemExit("Missing OpenRouter key")
    STATE.mkdir(mode=0o700, exist_ok=True)
    with (STATE / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = database(LEDGER)
        freeze(db, rows, routes, args.p_star, args.margin)

        def verify_block(model):
            if pilot.endpoints()[model] != routes[model]:
                raise SystemExit("Endpoint metadata changed before block. Review before resuming.")

        campaign(
            db,
            rows,
            args.budget,
            partial(pilot.complete, key),
            args.retry,
            verify_block,
            export_dir=RESULTS_DIR,
        )
        report(LEDGER)


if __name__ == "__main__":
    main()
