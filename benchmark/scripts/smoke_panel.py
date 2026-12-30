"""One synthetic tool request per selected route. No tool dispatch or retries."""

import argparse
import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROUTES = {
    "qwen/qwen4-35b-a3b": "primeintellect/flex",
    "deepseek/deepseek-v4.1-flash-1214": "modelrun/fp4",
    "google/gemma-4-26b-a4b-it": "chutes/fp4",
    "ibm-granite/granite-4.2-8b": "coreweave/bf16",
    "z-ai/glm-5.4": "primeintellect",
}


def load_key(path):
    if path:
        for line in path.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() in {"OPEN_ROUTER_API_KEY", "OPENROUTER_API_KEY"}:
                return value.strip().strip("'\"")
        return None
    return os.getenv("OPENROUTER_API_KEY")


def payload(model, tag):
    return {
        "model": model,
        "provider": {
            "only": [tag], "allow_fallbacks": False, "require_parameters": True,
            "max_price": {"prompt": 1.2, "completion": 4},
        },
        "messages": [{"role": "user", "content": "Call get_nodes once with no arguments to list the lab routers."}],
        "tools": [{"type": "function", "function": {
            "name": "get_nodes", "description": "List lab routers.",
            "parameters": {"type": "object", "properties": {}},
        }}],
        "tool_choice": "auto",
        "max_tokens": 512,
    }


def inspect_reply(data):
    choice = data["choices"][0]
    calls = choice["message"].get("tool_calls") or []
    function = calls[0]["function"] if calls else {}
    try:
        valid = (len(calls) == 1 and function.get("name") == "get_nodes"
                 and json.loads(function.get("arguments", "")) == {})
    except (TypeError, ValueError):
        valid = False
    return dict(valid=valid, provider=data.get("provider"), served=data.get("model"),
                tier=data.get("service_tier"), finish=choice.get("finish_reason"),
                usage=data.get("usage"), generation=data.get("id"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    key = None
    if args.live:
        local = Path(__file__).resolve().parents[2] / ".env"
        key = load_key(args.env_file)
        if not key and not args.env_file and local.is_file():
            key = load_key(local)
    if args.live and not key:
        raise SystemExit("OpenRouter key missing")
    total = 0
    passed = 0
    for model, tag in ROUTES.items():
        body = json.dumps(payload(model, tag)).encode()
        if not args.live:
            print(model, tag, len(body))
            continue
        request = Request("https://openrouter.ai/api/v1/chat/completions", data=body,
                          headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        start = time.monotonic()
        try:
            with urlopen(request, timeout=90) as response:
                result = inspect_reply(json.load(response))
        except HTTPError as exc:
            result = {"http_error": exc.code}
            try:
                msg = json.loads(exc.read())["error"]["message"]
                result["message"] = msg.replace(key, "[redacted]")[:180]
            except (KeyError, TypeError, ValueError):
                pass
        except (URLError, TimeoutError, KeyError, IndexError, ValueError) as exc:
            result = {"error": type(exc).__name__}
        print(json.dumps(dict(requested=model, tag=tag, seconds=round(time.monotonic()-start, 3),
                              **result)), flush=True)
        if result.get("http_error") in (401, 402, 403):
            return 1
        if "http_error" in result:
            continue
        cost = (result.get("usage") or {}).get("cost")
        if cost is None:
            return 1
        total += cost
        passed += int(result["valid"])
        if total >= 0.04:
            break
    if args.live:
        print(json.dumps(dict(passed=passed, reported_usd=total)))
        return int(passed != len(ROUTES))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
