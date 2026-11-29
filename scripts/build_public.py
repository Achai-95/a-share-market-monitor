#!/usr/bin/env python3
"""
构建公开静态托管目录 dist/（供 GitHub Pages / Cloudflare Pages 部署）：
- 复制 web/index.html 到 dist/index.html
- 生成瘦身版 dist/snapshot.json（剔除前端未使用的历史回测/推荐等冗余字段，体积缩小约 80%）
- 写入 dist/.nojekyll
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SNAP_IN = ROOT / "data" / "snapshot.json"
HTML_IN = ROOT / "web" / "index.html"
DIST = ROOT / "dist"


def _slim_hist(hist: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not hist:
        return []
    keep = ("date", "close", "pct", "ma5", "ma13", "ma60", "bl", "bu", "mid", "sl", "su")
    return [{k: pt[k] for k in keep if k in pt and pt[k] is not None} for pt in hist]


def _slim_tech(t: dict[str, Any] | None) -> dict[str, Any]:
    if not t:
        return {}
    keep = ("above_ma5", "ma5_gt_ma13", "daily_macd_label", "weekly_macd_label", "ma5_val", "ma13_val", "ma60_val")
    return {k: t.get(k) for k in keep}


def _slim_levels(lv: dict[str, Any] | None) -> dict[str, Any]:
    if not lv:
        return {}
    keep = ("support", "dist_support_pct", "resistance", "dist_resist_pct")
    return {k: lv.get(k) for k in keep}


def _slim_tz(tz: dict[str, Any] | None) -> dict[str, Any]:
    if not tz or not tz.get("bounds"):
        return {}
    return {"bounds": tz["bounds"]}


def _slim_etf(etf: dict[str, Any] | None) -> dict[str, Any] | None:
    if not etf or not etf.get("code"):
        return None
    return {"code": etf["code"], "name": etf.get("name")}


def _slim_item(item: dict[str, Any], is_index: bool) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ts_code": item["ts_code"],
        "name": item["name"],
        "close": item.get("close"),
        "pct_chg": item.get("pct_chg"),
        "etf": _slim_etf(item.get("etf")),
        "tech": _slim_tech(item.get("tech")),
        "levels": _slim_levels(item.get("levels")),
        "trade_zone": _slim_tz(item.get("trade_zone")),
        "history": _slim_hist(item.get("history")),
    }
    if is_index:
        out["pe_ttm"] = item.get("pe_ttm")
        out["pb"] = item.get("pb")
        out["pos_1y_pct"] = item.get("pos_1y_pct")
        out["dev_ma60_pct"] = item.get("dev_ma60_pct")
    else:
        out["pe"] = item.get("pe")
        out["pb"] = item.get("pb")
        dims = item.get("dims") or {}
        out["dims"] = {"V": dims.get("V"), "P": dims.get("P"), "Q": dims.get("Q")}
    return out


def _slim_six(metrics: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not metrics:
        return []
    keep = ("key", "name", "value", "w1_avg", "m1_avg", "y1_pct")
    return [{k: m.get(k) for k in keep} for m in metrics]


def build_public() -> None:
    if not SNAP_IN.exists():
        raise FileNotFoundError(f"未找到 {SNAP_IN}，请先运行 src/engine.py")

    raw = json.loads(SNAP_IN.read_text(encoding="utf-8"))
    wv = raw.get("weekly_view") or {}

    slim = {
        "generated_at": raw.get("generated_at"),
        "latest_date": raw.get("latest_date"),
        "six_metrics": _slim_six(raw.get("six_metrics")),
        "metrics_history": raw.get("metrics_history"),
        "sector_motion": raw.get("sector_motion"),
        "indices": [_slim_item(x, True) for x in raw.get("indices", [])],
        "sectors": [_slim_item(x, False) for x in raw.get("sectors", [])],
        "weekly_view": {
            "freeze_date": wv.get("freeze_date"),
            "valid_until": wv.get("valid_until"),
            "six_metrics": _slim_six(wv.get("six_metrics")),
            "indices": [_slim_item(x, True) for x in wv.get("indices", [])],
            "sectors": [_slim_item(x, False) for x in wv.get("sectors", [])],
        },
    }

    DIST.mkdir(parents=True, exist_ok=True)
    shutil.copy2(HTML_IN, DIST / "index.html")
    (DIST / ".nojekyll").write_text("", encoding="utf-8")

    out_json = DIST / "snapshot.json"
    out_json.write_text(json.dumps(slim, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    orig_mb = SNAP_IN.stat().st_size / 1024 / 1024
    slim_mb = out_json.stat().st_size / 1024 / 1024
    print(f"已构建公开静态包: {DIST}")
    print(f"  snapshot.json: {orig_mb:.2f} MB -> {slim_mb:.2f} MB (瘦身 {(1 - slim_mb / orig_mb) * 100:.1f}%)")


if __name__ == "__main__":
    build_public()
