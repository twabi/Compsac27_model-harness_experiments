"""Serial 38-episode pilot. Separate manifest, costs and attempts from calibration."""
import argparse
import fcntl
import hashlib
import json
import math
import time
from functools import partial
from pathlib import Path
from urllib.request import Request, urlopen

import docker
from harness_audit import probes, rescore
from harness_loop import dispatch_for, read_router, run
from harness_plan import assignments
from smoke_bgp import PRICES, ROOT, load_key
from smoke_panel import ROUTES
from study import (
    STATE,
    InteractiveSession,
    PropertyEvaluator,
    TrackedLab,
    database,
    latest,
    preflight,
    record,
    recover,
    spent,
)
from validate_harness import IMAGE

SEED = 20261224
LEDGER = STATE / "pilot.sqlite3"
API = "https://openrouter.ai/api/v1"
EXPECTED_QUANT = ("fp8", "fp4", "fp4", "bf16", "unknown")
ELIGIBLE = {"submitted", "decision limit", "time limit", "command limit", "no tool", "length"}


def endpoints():
    result = {}
    for (model, tag), quant in zip(ROUTES.items(), EXPECTED_QUANT, strict=True):
        with urlopen(f"{API}/models/{model}/endpoints", timeout=30) as response:
            options = json.load(response)["data"]["endpoints"]
        matches = [e for e in options if e.get("tag") == tag]
        if len(matches) != 1:
            raise RuntimeError(f"Missing or ambiguous endpoint {tag}")
        e = matches[0]
        provider, prompt, output = PRICES[model]
        fields = (
            "tag",
            "model_id",
            "provider_name",
            "name",
            "service_tier",
            "quantization",
            "context_length",
            "max_completion_tokens",
            "max_prompt_tokens",
            "pricing",
        )
        if not (
            e["model_id"] == model
            and e["provider_name"] == provider
            and e["status"] == 0
            and e.get("quantization") == quant
            and e.get("service_tier") == ("flex" if tag.endswith("/flex") else None)
            and e["context_length"] >= 131072
            and e["max_completion_tokens"] >= 16384
            and (e.get("max_prompt_tokens") or 114688) >= 114688
            and {"tools", "tool_choice", "reasoning", "max_tokens"}
            <= set(e["supported_parameters"])
            and 0 <= float(e["pricing"]["prompt"]) <= prompt / 1e6
            and 0 <= float(e["pricing"]["completion"]) <= output / 1e6
        ):
            raise RuntimeError(f"Review endpoint capability or price for {model}")
        result[model] = {k: e.get(k) for k in fields}
    return result


def freeze(db, rows, routes):
    db.execute("CREATE TABLE IF NOT EXISTS manifest(id INTEGER PRIMARY KEY CHECK(id=1), data TEXT)")
    payload = json.dumps(
        {
            "rows": rows,
            "routes": routes,
            "launcher": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        sort_keys=True,
    )
    db.execute("INSERT OR IGNORE INTO manifest VALUES(1,?)", (payload,))
    if db.execute("SELECT data FROM manifest").fetchone()[0] != payload:
        raise SystemExit("Pilot version, assignment or route changed. Review the frozen manifest.")


def complete(key, raw):
    request = Request(
        f"{API}/chat/completions",
        data=raw,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def decide(db, log, model, budget, send, raw):
    body = json.loads(raw)
    provider, prompt, output = PRICES[model]
    reserve = ((len(raw) + 4096) * prompt + body["max_tokens"] * output) / 1e6
    if spent(db) + reserve > budget:
        raise RuntimeError("Pilot cap reached before dispatch")
    log(request=body, reserve=reserve)
    response = send(raw)
    log(response=response)
    if response["usage"]["cost"] > reserve or spent(db) > budget:
        raise RuntimeError("Review billed charge")
    tier = response.get("service_tier")
    if (
        response.get("model") != model
        or response.get("provider") != provider
        or (tier != "flex" if ROUTES[model].endswith("/flex") else tier not in (None, "default"))
        or response.get("quantization")
        not in (None, dict(zip(ROUTES, EXPECTED_QUANT, strict=True))[model])
    ):
        raise RuntimeError("Unexpected served route")
    return response["choices"][0]


def episode(row, choose, log):
    task = preflight()
    for node in task.topology.nodes:
        node.image = IMAGE
    lab = TrackedLab(log)
    session = InteractiveSession(
        task, infrastructure=lab, turn_limit=50, time_limit=600, convergence_timeout=30
    )
    try:
        ctx = session.start()
        read = partial(read_router, session, ctx)
        stop = run(
            task,
            row["model"],
            row["arm"],
            choose,
            dispatch_for(session),
            read,
            lambda: session.get_session_status().time_remaining,
            log,
        )
        log(stop=stop)
        time.sleep(30)
        for node in ctx.nodes:
            log(router=node, readback=read(node, "vtysh -c 'show running-config'"))
        checks = [
            p.model_dump(mode="json")
            for p in PropertyEvaluator().evaluate_all_properties(
                lab, ctx.topology_id, task.intent.properties
            )
        ]
        log(checks=checks)
        bits = rescore(checks)
        if bits != {p["property_id"]: p["satisfied"] for p in checks}:
            raise RuntimeError("Evaluation disagreement")
        log(score=sum(bits.values()))
        if stop not in ELIGIBLE:
            raise RuntimeError(f"Review termination: {stop}")
    finally:
        if not session.teardown():
            raise RuntimeError("Verify pilot lab cleanup")
        if getattr(session, "_topology_id", None):
            log(clean=True)


def campaign(db, rows, budget, send, retry=None):
    recover(db)
    if db.execute("SELECT count(*) FROM attempts WHERE pending<>0").fetchone()[0]:
        raise SystemExit("Reconcile unresolved requests before resuming")
    for row in rows:
        previous = latest(db, row["id"])
        if previous and previous["status"] == "complete":
            continue
        if previous and previous["id"] != retry:
            raise SystemExit(f"Review attempt {previous['id']} before retrying with --retry ID")
        if spent(db) >= budget:
            raise SystemExit("Pilot budget exhausted")
        attempt = db.execute(
            "INSERT INTO attempts(job,version,started) VALUES(?,?,?)",
            (row["id"], row["version"], time.time()),
        ).lastrowid
        log = partial(record, db, attempt)
        log(assignment=row, replaces=previous["id"] if previous else None, budget=budget)
        print(f"{row['order']}/{len(rows)} {row['id']} attempt {attempt}", flush=True)
        try:
            episode(row, partial(decide, db, log, row["model"], budget, send), log)
            saved = latest(db, row["id"])
            if not saved["clean"] or saved["pending"] or saved["score"] is None:
                raise RuntimeError("Incomplete pilot record")
            events = [
                json.loads(e[0])
                for e in db.execute(
                    "SELECT data FROM events WHERE attempt=? ORDER BY rowid", (attempt,)
                )
            ]
            log(status="complete", probes=probes(events))
        except (Exception, KeyboardInterrupt) as exc:
            log(status="review", failure=type(exc).__name__, http_status=getattr(exc, "code", None))
            raise
        print(f"{saved['stop']} {saved['score']}/45, cumulative USD {spent(db):.6f}", flush=True)


def report(db):
    done = 0
    for row in db.execute("SELECT * FROM attempts ORDER BY id"):
        done += row["status"] == "complete"
        print(
            row["id"],
            row["job"],
            row["status"],
            row["stop"],
            row["score"],
            f"USD {row['billed']:.7f}",
            f"pending {row['pending']:.7f}",
        )
    print(f"{done}/38 complete, USD {spent(db):.7f} including reservations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument(
        "--check", action="store_true", help="Verify public endpoints and local image only"
    )
    parser.add_argument(
        "--budget", type=float, help="Cumulative pilot-only USD cap including prior attempts"
    )
    parser.add_argument("--retry", type=int)
    args = parser.parse_args()
    if args.live and (
        not args.budget or not math.isfinite(args.budget) or not 0 < args.budget <= 55
    ):
        parser.error("Specify --live --budget USD")
    if not args.live and (args.retry is not None or args.budget is not None):
        parser.error("Only --live accepts a budget or retry")
    if not args.live and not args.check:
        if LEDGER.exists():
            report(database(LEDGER))
        else:
            print("0/38 complete. Pilot has not started.")
        return
    STATE.mkdir(mode=0o700, exist_ok=True)
    with (STATE / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight()
        rows = assignments(SEED)
        routes = endpoints()
        if IMAGE not in docker.from_env().images.get(IMAGE).attrs["RepoDigests"]:
            raise SystemExit("Pinned FRR image missing")
        print("Verified five routes and pinned FRR image.")
        if args.check:
            return
        key = load_key(ROOT.parent / ".env")
        if not key:
            raise SystemExit("Missing OpenRouter key")
        db = database(LEDGER)
        freeze(db, rows, routes)
        campaign(db, rows, args.budget, partial(complete, key), args.retry)
        report(db)


if __name__ == "__main__":
    main()
