#!/Users/zzy/code/thunder-agent/.venv/bin/python3
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    rid = req.get("id")
    t = req.get("type")
    if t == "ping":
        print(json.dumps({"id": rid, "ok": True, "result": {"pong": True}}), flush=True)
    elif t == "capture":
        print(json.dumps({"id": rid, "ok": True, "result": {"base64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFgQIAHh8s2QAAAABJRU5ErkJggg==", "mime": "image/png"}}), flush=True)
    elif t == "exec":
        action = (req.get("params") or {}).get("action") or {}
        if action.get("type") == "click" and action.get("x") == 999:
            print(json.dumps({"id": rid, "ok": False, "error": {"code": "action_failed", "message": "boom"}}), flush=True)
        else:
            print(json.dumps({"id": rid, "ok": True, "result": {"action": action.get("type"), "method": "fake", "elapsed_ms": 0.1}}), flush=True)
    elif t == "shutdown":
        print(json.dumps({"id": rid, "ok": True, "result": {"ok": True}}), flush=True)
        break
    else:
        print(json.dumps({"id": rid, "ok": False, "error": {"code": "unknown", "message": t}}), flush=True)
