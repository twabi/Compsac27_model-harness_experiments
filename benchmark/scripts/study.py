"""Durable, serial A0 checks and panel calibration. No main-study assignments."""
import argparse
import fcntl
import hashlib
import json
import math
import re
import sqlite3
import time
from pathlib import Path

import docker

from benchmark.evaluator.property import PropertyEvaluator
from benchmark.infrastructure.containerlab import ContainerlabProvider
from benchmark.models.task import TaskDefinition
from benchmark.session.session import InteractiveSession
from smoke_bgp import ROOT, PRICES, load_key, request_body, solve

TASK = ROOT / "tasks/bgp_gao_rexford"
STATE = ROOT.parent / ".study"
FIXTURES = ("reference", "empty", "naive", "no_policy_trap", "lp_only", "export_only")
PANEL = {model.split("/")[0]: model for model in PRICES}
JOBS = (*FIXTURES, *PANEL)


def expected(job):
    text = (TASK / "validation" / f"{job}.log").read_text()
    return {name: flag == "PASS" for flag, name in re.findall(r"^(PASS|fail) +([\w.-]+)", text, re.M)}


def preflight():
    task = TaskDefinition(**json.loads((TASK / "bgp_gao_rexford.json").read_text()))
    ids = {p.id for p in task.intent.properties}
    if len(ids) != 45 or any(expected(j).keys() != ids for j in FIXTURES):
        raise SystemExit("Validation logs and task disagree")
    for model in PANEL.values():
        request_body(task, model)
    return task


def fingerprint():
    h = hashlib.sha256()
    files = [TASK / "bgp_gao_rexford.json", ROOT / "poetry.lock", Path(__file__)]
    files += list((ROOT / "src/benchmark").rglob("*.py"))
    files += list((ROOT / "scripts").glob("smoke*.py"))
    files += list((TASK / "solutions").glob("*.json")) + list((TASK / "validation").glob("*.log"))
    for file in sorted(files):
        h.update(file.name.encode())
        h.update(file.read_bytes())
    return h.hexdigest()


def database(path):
    db = sqlite3.connect(path, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.executescript("""
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS attempts(
            id INTEGER PRIMARY KEY, job TEXT, version TEXT, status TEXT DEFAULT 'started',
            topology TEXT, clean INTEGER DEFAULT 0, billed REAL DEFAULT 0,
            pending REAL DEFAULT 0, stop TEXT, score INTEGER, started REAL);
        CREATE TABLE IF NOT EXISTS events(attempt INTEGER, at REAL, data TEXT);
    """)
    return db


def record(db, attempt, **event):
    # Commit a request and its provisional charge before the network call.
    db.execute("BEGIN IMMEDIATE")
    try:
        db.execute("INSERT INTO events VALUES(?,?,?)", (attempt, time.time(), json.dumps(event)))
        if "request" in event:
            db.execute("UPDATE attempts SET pending=? WHERE id=?", (event["reserve"], attempt))
        if "response" in event:
            cost = event["response"]["usage"]["cost"]
            if not math.isfinite(cost) or cost < 0:
                raise ValueError("Invalid usage cost")
            db.execute("UPDATE attempts SET pending=0,billed=billed+? WHERE id=?", (cost, attempt))
        for field in ("topology", "stop", "clean", "score", "status"):
            if field in event:
                db.execute(f"UPDATE attempts SET {field}=? WHERE id=?", (event[field], attempt))
        db.commit()
    except BaseException:
        db.rollback()
        raise


def spent(db):
    return db.execute("SELECT coalesce(sum(billed+pending),0) FROM attempts").fetchone()[0]


def latest(db, job):
    return db.execute("SELECT * FROM attempts WHERE job=? ORDER BY id DESC LIMIT 1", (job,)).fetchone()


def status(db):
    for job in JOBS:
        row = latest(db, job)
        if row is None:
            print(job, "pending")
        else:
            print(job, f"#{row['id']}", row["status"], row["stop"] or "",
                  f"{row['score']}/45" if row["score"] is not None else "",
                  "cleanup pending" if not row["clean"] else "")
    billed, pending = db.execute("SELECT coalesce(sum(billed),0),coalesce(sum(pending),0) FROM attempts").fetchone()
    print(f"All attempts USD {billed:.8f} reported, {pending:.8f} reserved for unresolved calls")
    print("Pilot and main studies unavailable until the full harness and contracts are implemented.")


class TrackedLab(ContainerlabProvider):
    def __init__(self, log):
        super().__init__(cleanup_stale_networks=False)
        self.log = log

    def _generate_topology_id(self):
        name = super()._generate_topology_id()
        self.log(topology=name)
        return name


def recover(db):
    for row in db.execute("SELECT * FROM attempts WHERE clean=0").fetchall():
        name = row["topology"]
        if name:
            if not re.fullmatch(r"bench_\d+_[a-f0-9]{8}", name):
                raise SystemExit("Unexpected topology identifier")
            client = docker.from_env()

            def present():
                return (any(c.name.startswith(f"clab-{name}-") for c in client.containers.list(all=True))
                        or any(n.name == name for n in client.networks.list()))

            if present():
                print("Cleaning interrupted lab", name)
                ContainerlabProvider(cleanup_stale_networks=False).teardown(name)
                if present():
                    raise SystemExit(f"Could not clean {name}")
        record(db, row["id"], clean=True, recovered=True)


def episode(task, job, key, available, log):
    lab = TrackedLab(log)
    session = InteractiveSession(task, infrastructure=lab, turn_limit=50, time_limit=600,
                                 convergence_timeout=task.convergence.timeout_seconds)
    try:
        ctx = session.start()
        if job in FIXTURES:
            for node, cmd in json.loads((TASK / "solutions" / f"{job}.json").read_text()):
                result = session.exec_command(node, cmd)
                log(node=node, command=cmd, success=result.success, output=result.stdout, error=result.stderr)
                if not result.success:
                    raise RuntimeError(f"Scripted command failed on {node}")
            session.submit()
            stop = "scripted"
        else:
            stop = solve(task, ctx, session, key, log, model=PANEL[job], limit=available)
        log(stop=stop)
        time.sleep(task.convergence.timeout_seconds)
        checks = PropertyEvaluator().evaluate_all_properties(lab, ctx.topology_id, task.intent.properties)
        vector = {p.property_id: p.satisfied for p in checks}
        valid = len(checks) == 45 and set(vector) == {p.id for p in task.intent.properties}
        valid &= not any(p.error_message for p in checks)
        if job in FIXTURES:
            valid &= vector == expected(job)
        elif stop in ("unexpected route", "cost guard", "error"):
            valid = False
        log(checks=[p.model_dump(mode="json") for p in checks], score=sum(vector.values()),
            status="complete" if valid else "review")
    finally:
        if not session.teardown():
            raise RuntimeError("Verify lab cleanup before continuing")
        if getattr(session, "_topology_id", None):
            log(clean=True)


def run(db, task, jobs, key=None, budget=0, retry=None):
    version = fingerprint()
    transition = json.loads((ROOT / "scripts/granite_transition.json").read_text())
    previous = db.execute("SELECT * FROM attempts WHERE version<>?", (version,)).fetchall()
    corrections = []
    for row in previous:
        original = (row["version"] == transition["from"] and row["status"] == "complete"
                    and row["job"] in transition["previous_jobs"])
        interrupted = (row["version"] == transition["before_error_fix"]
                       and row["job"] == "ibm-granite" and row["stop"] == "error"
                       and row["status"] in ("complete", "review"))
        if version != transition["to"] or not row["clean"] or not (original or interrupted):
            raise SystemExit("Study files changed. Review the existing campaign before starting another.")
        if interrupted and row["status"] == "complete":
            corrections.append(row["id"])
    for attempt in corrections:
        record(db, attempt, status="review", correction="Provider finish_reason error after partial dispatch")
    recover(db)
    for job in jobs:
        row = latest(db, job)
        if row and row["status"] == "complete":
            continue
        if row and retry != row["id"] and (job in PANEL or row["status"] == "review"):
            raise SystemExit(f"Review {job} attempt #{row['id']} before rerunning with --retry {row['id']}")
        if job in PANEL and (not key or budget <= spent(db)):
            raise SystemExit("Missing key or calibration budget exhausted")
        attempt = db.execute("INSERT INTO attempts(job,version,started) VALUES(?,?,?)",
                             (job, version, time.time())).lastrowid
        print(f"Starting {job} attempt #{attempt}")
        try:
            episode(task, job, key, budget - spent(db), lambda **e: record(db, attempt, **e))
        except (Exception, KeyboardInterrupt) as exc:
            record(db, attempt, failure=type(exc).__name__, http_status=getattr(exc, "code", None))
            raise
        result = latest(db, job)
        print(job, result["stop"], result["score"], "/45", result["status"])
        if result["status"] != "complete" or not result["clean"]:
            raise SystemExit(f"Inspect attempt #{attempt} before proceeding")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["status", "check", "fixtures", "calibrate", "report"], nargs="?", default="status")
    parser.add_argument("--trace", type=int, help="With report, print one attempt as JSON lines")
    parser.add_argument("--retry", type=int, help="Explicitly replace one interrupted or flagged attempt by ID")
    parser.add_argument("--budget", type=float, help="Cumulative USD allowance across all calibration attempts")
    parser.add_argument("--live", action="store_true", help="Enable paid calibration only")
    args = parser.parse_args()
    if args.phase == "check":
        preflight()
        print("Offline validation passed for 45 properties, six controls and five request templates.")
        return
    STATE.mkdir(mode=0o700, exist_ok=True)
    with (STATE / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if args.phase not in ("status", "report"):
                raise SystemExit("A study process is already running")
        db = database(STATE / "study.sqlite3")
        if args.phase == "status":
            return status(db)
        if args.phase == "report":
            if args.trace is not None:
                for at, data in db.execute("SELECT at,data FROM events WHERE attempt=? ORDER BY rowid", (args.trace,)):
                    print(json.dumps({"at": at, **json.loads(data)}))
                return
            return report(db)
        task = preflight()
        if args.phase == "fixtures":
            return run(db, task, FIXTURES, retry=args.retry)
        if not args.live or args.budget is None or not 0 < args.budget <= 55:
            parser.error("Calibration requires --live --budget USD within the programme inference target")
        if any(not latest(db, j) or latest(db, j)["status"] != "complete" for j in FIXTURES):
            raise SystemExit("Complete ./study.sh fixtures first")
        run(db, task, PANEL, load_key(ROOT.parent / ".env"), args.budget, args.retry)


def report(db):
    status(db)
    for r in db.execute("SELECT * FROM attempts ORDER BY id"):
        prompt = cached = output = 0
        missing = False
        for (raw,) in db.execute("SELECT data FROM events WHERE attempt=? ORDER BY rowid", (r["id"],)):
            event = json.loads(raw)
            if "response" in event:
                usage = event["response"]["usage"]
                prompt += usage["prompt_tokens"]
                output += usage["completion_tokens"]
                hits = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                missing |= hits is None
                cached += hits or 0
        fraction = f"{cached/prompt:.1%}" if prompt and not missing else "n/a"
        label = r["job"] if r["job"] in JOBS else r["job"] + " (historical)"
        print(r["id"], label, r["status"], r["stop"], r["score"],
              f"input={prompt} cached={fraction} output={output} USD={r['billed']:.8f} pending={r['pending']:.8f}")


if __name__ == "__main__":
    main()
