"""SkyFree 本地训练工作台：数据集检查、FIM 训练控制与日志查看。"""
from __future__ import annotations
import json, os, signal, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).resolve().parent / "studio_web"
DATA = ROOT / "training" / "data"
_LOCK = threading.Lock()
_JOB: dict = {"process": None, "log": "", "config": {}}


def datasets() -> list[dict]:
    rows = []
    for p in sorted(DATA.iterdir()) if DATA.exists() else []:
        if not p.is_dir(): continue
        label = p / "labels.jsonl"
        count = 0
        if label.is_file():
            try: count = sum(1 for line in label.open(encoding="utf-8") if line.strip())
            except OSError: pass
        rows.append({"name": p.name, "path": str(p.relative_to(ROOT)), "has_labels": label.is_file(), "samples": count})
    return rows


def status() -> dict:
    with _LOCK:
        proc = _JOB["process"]
        running = bool(proc and proc.poll() is None)
        if proc and not running: _JOB["process"] = None
        return {"running": running, "returncode": None if running or not proc else proc.returncode,
                "log": _JOB["log"][-18000:], "config": _JOB["config"]}


def start(body: dict) -> dict:
    name = str(body.get("dataset", ""))
    epochs = int(body.get("epochs", 8)); batch = int(body.get("batch_size", 32))
    lr = float(body.get("lr", 0.001))
    if not name or Path(name).name != name: raise ValueError("数据集名称无效")
    if not 1 <= epochs <= 200 or not 1 <= batch <= 512 or not 1e-6 <= lr <= 0.1: raise ValueError("训练参数超出允许范围")
    folder = (DATA / name).resolve()
    if DATA.resolve() not in folder.parents or not (folder / "labels.jsonl").is_file(): raise ValueError("找不到含 labels.jsonl 的训练数据集")
    with _LOCK:
        proc = _JOB["process"]
        if proc and proc.poll() is None: raise ValueError("已有训练任务在运行")
        out = ROOT / "training" / "checkpoints" / f"studio-{name}.pt"
        log_path = ROOT / "training" / "outputs" / "studio" / f"{name}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = log_path.open("w", encoding="utf-8")
        cmd = [sys.executable, str(ROOT / "training" / "train.py"), "--data-dir", str(folder), "--epochs", str(epochs), "--batch-size", str(batch), "--lr", str(lr), "--device", "auto", "--out", str(out), "--metrics", str(log_path.with_suffix(".json"))]
        _JOB.update(process=subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True), log="", config={"dataset": name, "epochs": epochs, "batch_size": batch, "lr": lr, "checkpoint": str(out.relative_to(ROOT)), "log": str(log_path.relative_to(ROOT))})
    threading.Thread(target=_tail, args=(log_path,), daemon=True).start()
    return {"ok": True}


def _tail(path: Path) -> None:
    pos = 0
    while True:
        with _LOCK:
            proc = _JOB["process"]
        try:
            with path.open(encoding="utf-8", errors="replace") as f:
                f.seek(pos); chunk = f.read(); pos = f.tell()
            if chunk:
                with _LOCK: _JOB["log"] = (_JOB["log"] + chunk)[-24000:]
        except OSError: pass
        if not proc or proc.poll() is not None: return
        threading.Event().wait(.4)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def send(self, code: int, obj, ctype="application/json; charset=utf-8"):
        raw = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(raw))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(raw)
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/state": return self.send(200, {"datasets": datasets(), "job": status()})
        if path == "/": path = "/index.html"
        file = (WEB / path.lstrip("/")).resolve()
        if WEB.resolve() not in file.parents or not file.is_file(): return self.send(404, {"error":"not found"})
        return self.send(200, file.read_bytes(), "text/html; charset=utf-8" if file.suffix == ".html" else "text/plain; charset=utf-8")
    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", "0")), 8192)))
            if self.path == "/api/start": start(body)
            elif self.path == "/api/stop":
                with _LOCK:
                    proc = _JOB["process"]
                    if proc and proc.poll() is None: os.killpg(proc.pid, signal.SIGTERM)
            else: return self.send(404, {"error":"not found"})
            return self.send(200, {"ok": True})
        except Exception as e: return self.send(400, {"ok":False,"error":str(e)})


def main():
    import argparse
    p=argparse.ArgumentParser(description="启动 SkyFree 本地训练工作台"); p.add_argument("--port",type=int,default=8766); a=p.parse_args()
    server=ThreadingHTTPServer(("127.0.0.1",a.port),Handler)
    print(f"SkyFree 本地训练工作台：http://127.0.0.1:{a.port}"); server.serve_forever()

if __name__ == "__main__": main()
