"""Study A+ only. Keep the original Study A code and manifest unchanged."""
import argparse
import fcntl
import hashlib
import json
import random
import sqlite3
import time
from functools import partial
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import docker
import harness_plan
import pilot
import study_a
from a_measure import measure
from interventions import Harness
from study import STATE, database, latest, preflight, record, recover, spent

ROOT = pilot.ROOT.parent
LEDGER = STATE / "study_a_plus.sqlite3"
OUTPUT = ROOT / "results" / "study_a_plus"
SEED = 20261228
CAP = 15.0
SMOKE_CAP = 2.0
# Group, external index, model, route, provider, precision, input, output, cache write ceiling.
PANEL = {
    "super": (
        "lower",
        13,
        "nvidia/nemotron-3.5-super-vl",
        "darkbloom/nvfp4",
        "Darkbloom",
        "nvfp4",
        0.06,
        0.35,
        0,
    ),
    "mini": (
        "lower",
        19,
        "thinkingmachines/inkling-2-mini",
        "primeintellect/flex",
        "PrimeIntellect",
        "fp4",
        0.0375,
        0.15,
        0,
    ),
    "luna": ("middle", 24, "openai/gpt-6-luna", "openai", "OpenAI", "unknown", 0.10, 0.50, 0.125),
    "small": (
        "middle",
        28,
        "thinkingmachines/inkling-2-small",
        "primeintellect/flex",
        "PrimeIntellect",
        "fp4",
        0.075,
        0.25,
        0,
    ),
    "ember": ("upper", 37, "meta/muse-ember-1.1", "meta", "Meta", "unknown", 0.07, 0.35, 0),
    "kimi": (
        "upper",
        44,
        "moonshotai/kimi-k3.2-flash",
        "moonshotai",
        "Moonshot AI",
        "unknown",
        0.30,
        1.20,
        0,
    ),
}
BY_MODEL = {p[2]: p for p in PANEL.values()}


def configure():
    # Extend the shared request builder only in this process.
    for _, _, model, tag, provider, _, prompt, output, _ in PANEL.values():
        pilot.ROUTES[model] = tag
        pilot.PRICES[model] = (provider, prompt, output)


def schedule(phase):
    rng = random.Random(SEED)
    digest = hashlib.sha256(harness_plan.version().encode())
    for name in ("study_a.py", "pilot.py", "a_measure.py", "study_a_plus.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    digest.update((ROOT / "STUDY_A_PLUS.md").read_bytes())
    rows = []
    for rep in range(1, 2 if phase == "smoke" else 21):
        keys = list(PANEL)
        if phase == "main":
            rng.shuffle(keys)
        for key in keys:
            group, index, model, *_ = PANEL[key]
            arms = ["H0"] if phase == "smoke" else ["H0", "HF"]
            rng.shuffle(arms)
            block = f"plus-{phase}-{key}-{rep}"
            for arm in arms:
                rows.append(
                    {
                        "id": f"{block}-{arm}",
                        "block": block,
                        "order": len(rows) + 1,
                        "instance": "bgp_gao_rexford",
                        "phase": phase,
                        "seed": SEED,
                        "model": model,
                        "group": group,
                        "intelligence_index": index,
                        "arm": arm,
                        "image": pilot.IMAGE,
                        "version": digest.hexdigest(),
                    }
                )
    return rows


def endpoint(model):
    _, _, _, tag, provider, quant, p, o, w = BY_MODEL[model]
    for attempt in range(3):
        try:
            with urlopen(f"{pilot.API}/models/{model}/endpoints", timeout=30) as response:
                data = json.load(response)["data"]["endpoints"]
            break
        except (URLError, TimeoutError, json.JSONDecodeError):
            if attempt == 2:
                raise
            time.sleep(3)
    matches = [e for e in data if e["tag"] == tag]
    if len(matches) != 1:
        raise RuntimeError(f"Missing or ambiguous route for {model} on {tag}")
    e = matches[0]
    price = e["pricing"]
    if not (
        e["model_id"] == model
        and e["status"] == 0
        and e["provider_name"] == provider
        and e.get("quantization") == quant
        and e.get("service_tier") == ("flex" if tag.endswith("/flex") else None)
        and e["context_length"] >= 131072
        and (e["max_completion_tokens"] or 0) >= 16384
        and (e.get("max_prompt_tokens") or 114688) >= 114688
        and {"tools", "tool_choice", "reasoning", "max_tokens"} <= set(e["supported_parameters"])
        and (e.get("supports_tool_choice") or {}).get("auto", True)
        and 0 <= float(price["prompt"]) <= p / 1e6
        and 0 <= float(price["completion"]) <= o / 1e6
        and float(price.get("input_cache_read") or 0) <= p / 1e6
        and float(price.get("input_cache_write") or 0) <= w / 1e6
        and not any(float(price.get(k) or 0) for k in ("request", "internal_reasoning"))
        and all(t.get("min_prompt_tokens", 0) > 114688 for t in price.get("overrides", []))
    ):
        raise RuntimeError(f"Check price, status or capabilities for {model} on {tag}")
    return {
        k: e.get(k)
        for k in (
            "model_id",
            "tag",
            "name",
            "provider_name",
            "service_tier",
            "quantization",
            "context_length",
            "max_completion_tokens",
            "max_prompt_tokens",
            "pricing",
        )
    }


def check():
    task = preflight()
    if pilot.IMAGE not in docker.from_env().images.get(pilot.IMAGE).attrs["RepoDigests"]:
        raise SystemExit("Missing pinned FRR image")
    routes = {}
    for model in BY_MODEL:
        for arm in ("H0", "HF"):
            Harness(task, model, arm).render(0, 0, 600)
        routes[model] = endpoint(model)
        print("Verified", model, routes[model]["tag"])
    return routes


def freeze(db, phase, rows, routes):
    db.execute("CREATE TABLE IF NOT EXISTS plus_manifest(phase TEXT PRIMARY KEY, data TEXT)")
    db.execute("CREATE INDEX IF NOT EXISTS episode_events ON events(attempt)")
    db.execute("CREATE INDEX IF NOT EXISTS assignment_attempts ON attempts(job)")
    payload = json.dumps({"rows": rows, "routes": routes, "cap": CAP}, sort_keys=True)
    db.execute("INSERT OR IGNORE INTO plus_manifest VALUES(?,?)", (phase, payload))
    if (
        db.execute("SELECT data FROM plus_manifest WHERE phase=?", (phase,)).fetchone()[0]
        != payload
    ):
        raise SystemExit(f"Frozen {phase} manifest changed. Review before resuming.")


class ProviderFailure(Exception):
    """An incomplete generation, never a scored low-quality episode."""


def reserve(model, size):
    *_, p, o, w = BY_MODEL[model]
    return (size * max(p, w) + 16384 * o) / 1e6


def decide(db, log, model, budget, send, raw):
    _, _, _, tag, provider, quant, *_ = BY_MODEL[model]
    body = json.loads(raw)
    if (
        body["model"] != model
        or body["provider"]["only"] != [tag]
        or body["provider"]["allow_fallbacks"]
        or body["max_tokens"] != 16384
        or len(raw) + 4096 > 114688
    ):
        raise RuntimeError("Request differs from frozen policy")
    amount = reserve(model, len(raw) + 4096)
    if spent(db) + amount > budget:
        raise RuntimeError("Budget reached before dispatch")
    log(request=body, reserve=amount)
    try:
        response = send(raw)
    except (URLError, TimeoutError, json.JSONDecodeError, ConnectionError) as exc:
        # Leave the full reservation in the ledger until billing can be checked.
        raise ProviderFailure(f"{type(exc).__name__} HTTP {getattr(exc,'code',None)}") from exc
    log(response=response)
    if response["usage"]["cost"] > amount or spent(db) > budget:
        raise RuntimeError("Review billed charge")
    tier = response.get("service_tier")
    if (
        response.get("model") != model
        or response.get("provider") != provider
        or (tier != "flex" if tag.endswith("/flex") else tier not in (None, "default"))
        or response.get("quantization") not in (None, quant)
    ):
        raise RuntimeError(
            f"Unexpected served route for {model}: "
            f"{response.get('model')} {response.get('provider')} {tier}"
        )
    choices = response.get("choices")
    if not choices or choices[0].get("finish_reason") == "error":
        raise ProviderFailure("Provider returned no usable generation")
    return choices[0]


def done(db, row):
    last = latest(db, row["id"])
    if last is None or last["status"] != "complete":
        return False
    if (
        not last["clean"]
        or last["pending"]
        or last["stop"] not in pilot.ELIGIBLE
        or last["score"] is None
        or not 0 <= last["score"] <= 45
        or last["version"] != row["version"]
    ):
        raise SystemExit(f"Invalid completed assignment {row['id']}")
    return True


def export(db, rows, row, attempt):
    directory = OUTPUT / row["phase"]
    events = study_a.trace(db, attempt)
    audit = next((e["audit"] for e in events if "audit" in e), None)
    errors = [e["failure"] for e in events if "failure" in e]
    elapsed = db.execute(
        "SELECT max(at)-min(at) FROM events WHERE attempt=?", (attempt,)
    ).fetchone()[0]
    study_a.export_run(directory, db, rows, row, attempt, elapsed, errors, audit)
    # Study A's exporter assumes a single phase. Keep its per-run schema.
    info = directory / "session_info.json"
    data = json.loads(info.read_text())
    completed = sum(done(db, r) for r in rows)
    attempted = sum(latest(db, r["id"]) is not None for r in rows)
    data.update(
        session_name="study_a_plus_" + row["phase"],
        ledger=str(LEDGER),
        arms=sorted({r["arm"] for r in rows}),
        completed_runs=completed,
        skipped_runs=attempted - completed,
        remaining_runs=len(rows) - attempted,
    )
    temp = info.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(info)


def execute(db, rows, row, budget, send):
    model = row["model"]
    if spent(db) + reserve(model, 114688) > budget:
        raise SystemExit("Budget guard paused before starting another lab.")
    previous = latest(db, row["id"])
    attempt = db.execute(
        "INSERT INTO attempts(job,version,started) VALUES(?,?,?)",
        (row["id"], row["version"], time.time()),
    ).lastrowid
    log = partial(record, db, attempt)
    log(assignment=row, replaces=previous["id"] if previous else None, budget=budget)
    print(f"{row['order']}/{len(rows)} {row['id']} attempt {attempt}", flush=True)
    try:
        study_a.episode(row, partial(decide, db, log, model, budget, send), log)
        saved = latest(db, row["id"])
        if (
            not saved["clean"]
            or saved["pending"]
            or saved["score"] is None
            or saved["stop"] not in pilot.ELIGIBLE
        ):
            raise RuntimeError("Incomplete episode")
        events = study_a.trace(db, attempt)
        audit = measure(events, row["arm"])
        log(audit=audit)
        if audit["violations"]:
            raise RuntimeError("Mandatory mediation contract failed")
        if row["phase"] == "smoke" and not any(e.get("stability") == "matched" for e in events):
            raise RuntimeError("Review smoke evaluation repeat")
        log(status="complete")
    except (Exception, KeyboardInterrupt) as exc:
        log(
            status="review",
            failure=f"{type(exc).__name__}: {exc}",
            retryable=isinstance(exc, ProviderFailure),
        )
        export(db, rows, row, attempt)
        saved = latest(db, row["id"])
        print(f"Review #{attempt}: {exc}, reserved USD {saved['pending']:.6f}")
        if not isinstance(exc, ProviderFailure) or not saved["clean"] or saved["pending"]:
            raise
        return False
    export(db, rows, row, attempt)
    print(
        f"{saved['stop']} {saved['score']}/45, USD {saved['billed']:.6f}, "
        f"cumulative USD {spent(db):.6f}",
        flush=True,
    )
    return True


def campaign(db, phase, routes, send):
    rows = schedule(phase)
    if phase == "main":
        if not all(done(db, row) for row in schedule("smoke")):
            raise SystemExit("Complete the six smoke episodes first.")
        freeze(db, "smoke", schedule("smoke"), routes)
    freeze(db, phase, rows, routes)
    recover(db)
    if db.execute("SELECT 1 FROM attempts WHERE pending<>0").fetchone():
        raise SystemExit("Reconcile pending charges before resuming.")
    budget = SMOKE_CAP if phase == "smoke" else CAP
    for row in rows:
        last = latest(db, row["id"])
        if not last:
            continue
        if last["status"] == "started" and last["score"] is None:
            record(db, last["id"], status="review", failure="Interrupted", retryable=True)
        if not done(db, row):
            if not any(e.get("retryable") for e in study_a.trace(db, last["id"])):
                raise SystemExit(f"Review incomplete attempt #{last['id']} before resuming.")
        path = OUTPUT / phase / "runs" / row["instance"] / f"{row['id']}_attempt{last['id']}.json"
        if not path.exists():
            export(db, rows, row, last["id"])
    for _ in range(1 if phase == "smoke" else 3):
        checked = None
        for row in rows:
            if done(db, row):
                continue
            if checked != row["block"]:
                if endpoint(row["model"]) != routes[row["model"]]:
                    raise SystemExit("Endpoint changed before block.")
                checked = row["block"]
            execute(db, rows, row, budget, send)
        if all(done(db, row) for row in rows):
            print(f"{phase} complete, cumulative USD {spent(db):.7f}")
            return
    raise SystemExit("Incomplete assignments remain. Check status and review the log.")


def status():
    if not LEDGER.exists():
        print("Study A+ has not started.")
        return
    with sqlite3.connect(LEDGER.as_uri() + "?mode=ro", uri=True) as db:
        db.execute("BEGIN")
        for phase, total in (("smoke", 6), ("main", 240)):
            count, billed, pending = db.execute(
                "SELECT count(distinct case when status='complete' then job end),"
                "coalesce(sum(billed),0),coalesce(sum(pending),0) FROM attempts WHERE job LIKE ?",
                (f"plus-{phase}-%",),
            ).fetchone()
            print(
                f"{phase}: {count}/{total} complete, USD {billed:.7f} billed, {pending:.7f} reserved"
            )
        print(f"Cumulative USD {spent(db):.7f} / {CAP:.2f}")
        for row in db.execute(
            "SELECT id,job,status,stop,score,clean FROM attempts ORDER BY id DESC LIMIT 6"
        ):
            print(*row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "status", "check", "smoke", "run"))
    command = parser.parse_args().command
    if command == "status":
        return status()
    configure()
    if command == "plan":
        for phase in ("smoke", "main"):
            for row in schedule(phase):
                print(json.dumps(row))
        return
    routes = check()
    if command == "check":
        return
    key = pilot.load_key(ROOT / ".env")
    if not key:
        raise SystemExit("Missing OpenRouter key")
    STATE.mkdir(mode=0o700, exist_ok=True)
    with (STATE / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another study holds the lab lock.") from None
        db = database(LEDGER)
        try:
            campaign(
                db, "smoke" if command == "smoke" else "main", routes, partial(pilot.complete, key)
            )
        finally:
            db.close()


if __name__ == "__main__":
    main()
