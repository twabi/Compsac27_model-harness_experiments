"""Call one benchmark MCP tool over streamable HTTP, as an agent would (used for manual solving).

Usage:
  poetry run python scripts/mcp_call.py exec NODE 'COMMAND' [config|read]
  poetry run python scripts/mcp_call.py nodes | status | submit
The MCP server must be running (benchmark run-task TASK --wait-for-submit).
"""

import json
import sys

import httpx

URL = "http://localhost:8001/mcp"
HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


def call(name: str, arguments: dict) -> dict:
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    r = httpx.post(URL, json=body, headers=HEADERS, timeout=300)
    r.raise_for_status()
    msg = r.json()
    if "error" in msg:
        return {"error": msg["error"]}
    content = msg["result"].get("structuredContent") or msg["result"]
    return content


def main(argv: list[str]) -> None:
    cmd = argv[0]
    if cmd == "exec":
        args = {"node": argv[1], "command": argv[2], "command_type": argv[3] if len(argv) > 3 else "config"}
        res = call("exec_command", args)
    elif cmd == "nodes":
        res = call("get_nodes", {})
    elif cmd == "status":
        res = call("get_session_status", {})
    elif cmd == "submit":
        res = call("submit", {})
    else:
        raise SystemExit(__doc__)
    if isinstance(res, dict) and "stdout" in res:
        print(res.get("stdout", ""))
        extra = {k: v for k, v in res.items() if k not in ("stdout",)}
        print("--", json.dumps(extra)[:400])
    else:
        print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    main(sys.argv[1:])
