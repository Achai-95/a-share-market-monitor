#!/usr/bin/env python3
"""
轻量级本地 Web 监控服务（纯 Python 标准库，零重型框架依赖）
启动方式：python3 src/server.py
浏览器打开：http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.db import DB_PATH
from src.engine import load_all_and_compute

SNAPSHOT_PATH = ROOT_DIR / "data" / "snapshot.json"
WEB_INDEX = ROOT_DIR / "web" / "index.html"
_SYNC_LOCK = threading.Lock()
_SYNC_STATE = {"running": False, "last_msg": "就绪"}


def ensure_snapshot(force: bool = False) -> bytes:
    if force or not SNAPSHOT_PATH.exists():
        data = load_all_and_compute(DB_PATH)
        SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            data, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)
        ).encode("utf-8")
        SNAPSHOT_PATH.write_bytes(payload)
        return payload
    return SNAPSHOT_PATH.read_bytes()


class MonitorHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        # 精简终端日志
        sys.stdout.write(f"[web] {self.address_string()} - {fmt % args}\n")

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            if not WEB_INDEX.exists():
                self._send(404, b"web/index.html not found", "text/plain; charset=utf-8")
                return
            self._send(200, WEB_INDEX.read_bytes(), "text/html; charset=utf-8")
            return

        if parsed.path == "/api/snapshot":
            qs = parse_qs(parsed.query)
            force = qs.get("refresh", ["0"])[0] == "1"
            try:
                payload = ensure_snapshot(force=force)
                self._send(200, payload, "application/json; charset=utf-8")
            except Exception as exc:
                err = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                self._send(500, err, "application/json; charset=utf-8")
            return

        if parsed.path == "/api/sync_status":
            body = json.dumps(_SYNC_STATE, ensure_ascii=False).encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8")
            return

        self._send(404, b"Not Found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/sync":
            if not _SYNC_LOCK.acquire(blocking=False):
                body = json.dumps({"ok": False, "msg": "已有同步任务正在运行"}, ensure_ascii=False).encode("utf-8")
                self._send(409, body, "application/json; charset=utf-8")
                return

            def _worker():
                _SYNC_STATE["running"] = True
                _SYNC_STATE["last_msg"] = "正在同步 Tushare 最新收盘数据..."
                try:
                    proc = subprocess.run(
                        [sys.executable, str(ROOT_DIR / "src" / "sync.py"), "--breadth-days", "30"],
                        capture_output=True,
                        text=True,
                        timeout=300,
                    )
                    if proc.returncode != 0:
                        _SYNC_STATE["last_msg"] = f"同步失败: {proc.stderr[-200:]}"
                    else:
                        _SYNC_STATE["last_msg"] = "正在重新计算打分与历史回测..."
                        ensure_snapshot(force=True)
                        _SYNC_STATE["last_msg"] = "已更新至最新交易日"
                except Exception as exc:
                    _SYNC_STATE["last_msg"] = f"同步异常: {exc}"
                finally:
                    _SYNC_STATE["running"] = False
                    _SYNC_LOCK.release()

            threading.Thread(target=_worker, daemon=True).start()
            body = json.dumps({"ok": True, "msg": "已启动后台增量更新"}, ensure_ascii=False).encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8")
            return

        self._send(404, b"Not Found", "text/plain; charset=utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="启动大盘与板块中期风险监控看板")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    ensure_snapshot(force=False)
    server = ThreadingHTTPServer((args.host, args.port), MonitorHandler)
    print(f"监控看板已启动: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
