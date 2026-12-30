"""Resilient Study A+ runner that skips failed runs instead of halting the campaign.

Kept separate from study_a_plus.py so the frozen Study A+ manifest hash and
a_plus_analysis.py remain completely unchanged.
"""
import fcntl
import json
import time
from collections import defaultdict
from functools import partial
from urllib.error import URLError

import docker
import pilot
import study_a_plus as plus
from interventions import Harness
from study import STATE, database, latest, preflight, record, recover, spent

MAX_PASSES = 6
MAX_ATTEMPTS_PER_JOB = 4
COOLDOWNS = (300, 900, 1800, 3600)
HARD_STOP_MARKERS = (
    "Budget reached before dispatch",
    "Budget guard paused",
    "Review billed charge",
    "Request differs from frozen policy",
)
MODEL_BLOCK_MARKERS = (
    "Unexpected served route",
    "Mandatory mediation contract failed",
)
# Approved price-only amendments: model_id -> (prompt_usd_per_m, completion_usd_per_m, cache_write_usd_per_m).
# Non-pricing endpoint metadata (checkpoint name, provider, tier, quantization, limits) must still match frozen manifest.
PRICE_AMENDMENTS = {
    "thinkingmachines/inkling-2-small": (0.15, 0.50, 0.0),
}


def apply_price_amendments():
    for model, (prompt, output, cache_write) in PRICE_AMENDMENTS.items():
        spec = plus.BY_MODEL[model]
        plus.BY_MODEL[model] = (*spec[:6], prompt, output, cache_write)
        plus.pilot.PRICES[model] = (spec[4], prompt, output)


def route_matches(model, current_route, frozen_route):
    if model in PRICE_AMENDMENTS and isinstance(current_route, dict) and isinstance(frozen_route, dict):
        cur_meta = {k: v for k, v in current_route.items() if k != "pricing"}
        frozen_meta = {k: v for k, v in frozen_route.items() if k != "pricing"}
        return cur_meta == frozen_meta
    return current_route == frozen_route


def reconcile_pending(db, attempt_id, amount, reason):
    """Clear an unbilled provisional reservation with an explicit audit event."""
    db.execute("BEGIN IMMEDIATE")
    try:
        db.execute(
            "INSERT INTO events VALUES(?,?,?)",
            (
                attempt_id,
                time.time(),
                json.dumps({"reconciled_pending": amount, "reason": reason}),
            ),
        )
        db.execute("UPDATE attempts SET pending=0.0 WHERE id=?", (attempt_id,))
        db.commit()
    except BaseException:
        db.rollback()
        raise


def attempt_count(db, job_id):
    return db.execute("SELECT count(*) FROM attempts WHERE job=?", (job_id,)).fetchone()[0]


def last_failure_info(db, attempt_id):
    events = plus.study_a.trace(db, attempt_id)
    retryable = any(e.get("retryable") for e in events)
    failure = next((e["failure"] for e in reversed(events) if "failure" in e), "unknown failure")
    return retryable, failure


def load_or_check_routes(db):
    """Validate local lab prerequisites and obtain frozen routes if already saved."""
    task = preflight()
    if pilot.IMAGE not in docker.from_env().images.get(pilot.IMAGE).attrs["RepoDigests"]:
        raise SystemExit("Missing pinned FRR image")
    for model in plus.BY_MODEL:
        for arm in ("H0", "HF"):
            Harness(task, model, arm).render(0, 0, 600)
    row = db.execute("SELECT data FROM plus_manifest WHERE phase='main'").fetchone()
    if row:
        return json.loads(row[0])["routes"]
    return plus.check()


def run_resilient_campaign(
    db,
    routes,
    send,
    *,
    max_passes=MAX_PASSES,
    max_attempts_per_job=MAX_ATTEMPTS_PER_JOB,
    cooldowns=COOLDOWNS,
    sleep=time.sleep,
    clock=time.monotonic,
):
    rows = plus.schedule("main")
    if not all(plus.done(db, row) for row in plus.schedule("smoke")):
        raise SystemExit("Complete the six smoke episodes first.")
    plus.freeze(db, "smoke", plus.schedule("smoke"), routes)
    plus.freeze(db, "main", rows, routes)
    recover(db)

    budget = plus.CAP
    non_retryable_jobs = set()
    blocked_models = set()

    # Scan existing incomplete attempts: recover interrupted runs, reconcile retryable
    # pending reservations, and skip non-retryable review runs instead of halting.
    for row in rows:
        last = latest(db, row["id"])
        if not last or plus.done(db, row):
            continue
        if last["status"] == "started" and last["score"] is None:
            record(db, last["id"], status="review", failure="Interrupted", retryable=True)
            last = latest(db, row["id"])
        retryable, failure = last_failure_info(db, last["id"])
        if last["pending"]:
            if last["status"] == "review" and last["clean"] and retryable:
                reconcile_pending(
                    db,
                    last["id"],
                    last["pending"],
                    f"runner auto-reconcile on startup after {failure}",
                )
                print(
                    f"Reconciled pending USD {last['pending']:.6f} on attempt #{last['id']} "
                    f"({row['id']}) after {failure}",
                    flush=True,
                )
            else:
                print(
                    f"Skipping {row['id']} (attempt #{last['id']}): unresolved pending "
                    f"USD {last['pending']:.6f} with non-retryable failure ({failure})",
                    flush=True,
                )
                non_retryable_jobs.add(row["id"])
        if not retryable:
            print(
                f"Skipping {row['id']} (attempt #{last['id']}): non-retryable review ({failure})",
                flush=True,
            )
            non_retryable_jobs.add(row["id"])
        path = plus.OUTPUT / "main" / "runs" / row["instance"] / f"{row['id']}_attempt{last['id']}.json"
        if not path.exists():
            plus.export(db, rows, row, last["id"])

    model_streak = defaultdict(int)
    model_cooldown_until = {}

    def apply_cooldown(model, reason):
        model_streak[model] += 1
        delay = cooldowns[min(model_streak[model] - 1, len(cooldowns) - 1)]
        model_cooldown_until[model] = clock() + delay
        print(
            f"Cooling down {model} for {delay}s (streak {model_streak[model]}): {reason}",
            flush=True,
        )

    for pass_num in range(1, max_passes + 1):
        checked = None
        progressed = False
        deferred_this_pass = set()

        for row in rows:
            job_id = row["id"]
            model = row["model"]
            if plus.done(db, row):
                continue
            if model in blocked_models or job_id in non_retryable_jobs or job_id in deferred_this_pass:
                continue
            if attempt_count(db, job_id) >= max_attempts_per_job:
                print(
                    f"Skipping {job_id}: reached max attempts ({max_attempts_per_job})",
                    flush=True,
                )
                non_retryable_jobs.add(job_id)
                continue
            if clock() < model_cooldown_until.get(model, 0):
                deferred_this_pass.add(job_id)
                continue

            if checked != row["block"]:
                try:
                    current_route = plus.endpoint(model)
                except (URLError, TimeoutError, json.JSONDecodeError, ConnectionError, OSError) as exc:
                    print(
                        f"Skipping {job_id}: transient endpoint check failure for {model}: {exc}",
                        flush=True,
                    )
                    deferred_this_pass.add(job_id)
                    apply_cooldown(model, f"endpoint check error: {exc}")
                    continue
                except RuntimeError as exc:
                    print(
                        f"Skipping model {model}: endpoint check failed ({exc})",
                        flush=True,
                    )
                    blocked_models.add(model)
                    continue
                if not route_matches(model, current_route, routes[model]):
                    print(
                        f"Skipping model {model}: endpoint metadata changed before block {row['block']}",
                        flush=True,
                    )
                    blocked_models.add(model)
                    continue
                checked = row["block"]

            try:
                ok = plus.execute(db, rows, row, budget, send)
            except (KeyboardInterrupt, SystemExit):
                raise
            except plus.ProviderFailure as exc:
                saved = latest(db, job_id)
                if saved and not saved["clean"]:
                    recover(db)
                    saved = latest(db, job_id)
                if saved and saved["pending"]:
                    if saved["clean"]:
                        reconcile_pending(
                            db,
                            saved["id"],
                            saved["pending"],
                            f"runner auto-reconcile after ProviderFailure: {exc}",
                        )
                    else:
                        raise RuntimeError(
                            f"Unclean teardown on attempt #{saved['id']} ({job_id})"
                        ) from exc
                print(
                    f"Skipped {job_id} after ProviderFailure ({exc}); continuing with other runs.",
                    flush=True,
                )
                deferred_this_pass.add(job_id)
                apply_cooldown(model, f"ProviderFailure: {exc}")
                continue
            except Exception as exc:
                msg = str(exc)
                if any(marker in msg for marker in HARD_STOP_MARKERS):
                    raise
                saved = latest(db, job_id)
                if saved and not saved["clean"]:
                    recover(db)
                print(
                    f"Skipped {job_id} after {type(exc).__name__} ({exc}); marked review (not retried).",
                    flush=True,
                )
                non_retryable_jobs.add(job_id)
                if any(marker in msg for marker in MODEL_BLOCK_MARKERS):
                    print(
                        f"Blocking remaining runs for {model} until reviewed ({exc}).",
                        flush=True,
                    )
                    blocked_models.add(model)
                continue

            if ok:
                progressed = True
                model_streak[model] = 0
                model_cooldown_until.pop(model, None)
            else:
                print(
                    f"Skipped {job_id} after retryable provider failure; continuing with other runs.",
                    flush=True,
                )
                deferred_this_pass.add(job_id)
                apply_cooldown(model, "retryable provider failure")

        if all(plus.done(db, row) for row in rows):
            print(f"main complete, cumulative USD {spent(db):.7f}", flush=True)
            return True

        retryable_remaining = [
            row
            for row in rows
            if not plus.done(db, row)
            and row["id"] not in non_retryable_jobs
            and row["model"] not in blocked_models
            and attempt_count(db, row["id"]) < max_attempts_per_job
        ]
        if not retryable_remaining:
            break
        if pass_num < max_passes:
            now = clock()
            wait_times = [
                max(0.0, model_cooldown_until.get(r["model"], 0) - now)
                for r in retryable_remaining
            ]
            wait = min(wait_times)
            if wait > 0:
                print(
                    f"Pass {pass_num} done ({len(retryable_remaining)} retryable jobs left); "
                    f"waiting {wait:.0f}s for provider cooldown before pass {pass_num + 1}.",
                    flush=True,
                )
                sleep(wait)
            elif not progressed:
                print(
                    f"Pass {pass_num} made no progress with {len(retryable_remaining)} retryable jobs left.",
                    flush=True,
                )

    incomplete = [row["id"] for row in rows if not plus.done(db, row)]
    print(
        f"Study A+ finished with {len(rows) - len(incomplete)}/{len(rows)} complete, "
        f"{len(incomplete)} skipped/incomplete, cumulative USD {spent(db):.7f}",
        flush=True,
    )
    for job_id in incomplete:
        last = latest(db, job_id)
        if last:
            _, failure = last_failure_info(db, last["id"])
            print(f"  incomplete: {job_id} (attempt #{last['id']}, {last['status']}, {failure})", flush=True)
        else:
            print(f"  incomplete: {job_id} (not attempted)", flush=True)
    return False


def main():
    plus.configure()
    apply_price_amendments()
    key = pilot.load_key(plus.ROOT / ".env")
    if not key:
        raise SystemExit("Missing OpenRouter key")
    STATE.mkdir(mode=0o700, exist_ok=True)
    with (STATE / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another study holds the lab lock.") from None
        db = database(plus.LEDGER)
        try:
            routes = load_or_check_routes(db)
            completed = run_resilient_campaign(db, routes, partial(pilot.complete, key))
            if not completed:
                raise SystemExit(1)
        finally:
            db.close()


if __name__ == "__main__":
    main()
