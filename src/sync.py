#!/usr/bin/env python3
"""
Tushare 历史与增量数据同步脚本
- 快速层（约 15~30 秒）：交易日历、6 大核心宽基日线与估值、申万 31 一级行业日线与估值、两融汇总、10 年期国债收益率
- 市场广度层（可选增量补齐）：全市场涨跌家数、站上 MA20/MA60 占比、涨跌停统计
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import tushare as ts

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.db import CORE_INDICES, DB_PATH, get_conn, init_db, upsert_many


CST = dt.timezone(dt.timedelta(hours=8))


def now_cst() -> dt.datetime:
    return dt.datetime.now(CST)


def load_env(path: Path = ROOT_DIR / ".env") -> None:
    if not path.exists():
        if os.environ.get("TUSHARE_TOKEN", "").strip():
            return
        raise FileNotFoundError(f"未找到配置文件: {path}（且未设置环境变量 TUSHARE_TOKEN）")
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def get_pro():
    load_env()
    token = os.environ.get("TUSHARE_TOKEN", "").strip()
    if not token:
        raise RuntimeError(".env 中未配置 TUSHARE_TOKEN")
    ts.set_token(token)
    return ts.pro_api(token)


def date_chunks(start_date: str, end_date: str, step_days: int = 365) -> list[tuple[str, str]]:
    s = dt.datetime.strptime(start_date, "%Y%m%d").date()
    e = dt.datetime.strptime(end_date, "%Y%m%d").date()
    chunks = []
    cur = s
    while cur <= e:
        nxt = min(cur + dt.timedelta(days=step_days - 1), e)
        chunks.append((cur.strftime("%Y%m%d"), nxt.strftime("%Y%m%d")))
        cur = nxt + dt.timedelta(days=1)
    return chunks


def safe_call(fn, retries: int = 3, sleep_s: float = 0.25):
    for i in range(retries):
        try:
            df = fn()
            time.sleep(sleep_s)
            return df
        except Exception as exc:
            if i == retries - 1:
                raise
            wait = 1.5 * (i + 1)
            print(f"  [重试 {i+1}/{retries}] {exc} -> 等待 {wait:.1f}s")
            time.sleep(wait)


def sync_trade_cal(pro, conn, start_date: str, end_date: str) -> list[str]:
    df = safe_call(lambda: pro.trade_cal(exchange="SSE", start_date=start_date, end_date=end_date))
    rows = [(r.cal_date, int(r.is_open)) for r in df.itertuples(index=False)]
    upsert_many(conn, "trade_cal", ["cal_date", "is_open"], rows)
    open_days = sorted(df.loc[df["is_open"] == 1, "cal_date"].tolist())
    # 排除今天（按北京时间判断，16:30 前尚未收盘完成，避免写入不完整数据）
    now_bj = now_cst()
    today_str = now_bj.strftime("%Y%m%d")
    now_hhmm = now_bj.strftime("%H%M")
    if now_hhmm < "1630":
        open_days = [d for d in open_days if d < today_str]
    print(f"[trade_cal] 同步 {len(rows)} 条，有效已完成交易日 {len(open_days)} 天 (最新: {open_days[-1]})")
    return open_days


def sync_indices(pro, conn, start_date: str, end_date: str) -> None:
    for ts_code, name, _ in CORE_INDICES:
        cur_max = conn.execute(
            "SELECT MAX(trade_date) FROM index_daily WHERE ts_code=?", (ts_code,)
        ).fetchone()[0]
        s_date = cur_max if cur_max and cur_max > start_date else start_date
        total_daily = 0
        for cs, ce in date_chunks(s_date, end_date, 1000):
            df = safe_call(
                lambda cs=cs, ce=ce: pro.index_daily(ts_code=ts_code, start_date=cs, end_date=ce)
            )
            if df is not None and not df.empty:
                cols = ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "pct_chg", "vol", "amount"]
                total_daily += upsert_many(conn, "index_daily", cols, df[cols].itertuples(index=False, name=None))

        cur_max_b = conn.execute(
            "SELECT MAX(trade_date) FROM index_dailybasic WHERE ts_code=?", (ts_code,)
        ).fetchone()[0]
        sb_date = cur_max_b if cur_max_b and cur_max_b > start_date else start_date
        total_basic = 0
        for cs, ce in date_chunks(sb_date, end_date, 1000):
            df_b = safe_call(
                lambda cs=cs, ce=ce: pro.index_dailybasic(ts_code=ts_code, start_date=cs, end_date=ce)
            )
            if df_b is not None and not df_b.empty:
                cols_b = ["ts_code", "trade_date", "total_mv", "float_mv", "turnover_rate", "turnover_rate_f", "pe", "pe_ttm", "pb"]
                total_basic += upsert_many(conn, "index_dailybasic", cols_b, df_b[cols_b].itertuples(index=False, name=None))
        print(f"[index] {ts_code} ({name}): daily +{total_daily}, dailybasic +{total_basic}")


def sync_sw_industries(pro, conn, start_date: str, end_date: str) -> None:
    cls_df = safe_call(lambda: pro.index_classify(level="L1", src="SW2021"))
    cls_cols = ["index_code", "industry_name", "industry_code"]
    upsert_many(conn, "sw_classify", cls_cols, cls_df[cls_cols].itertuples(index=False, name=None))
    codes = cls_df["index_code"].tolist()
    print(f"[sw_classify] 申万 2021 一级行业共 {len(codes)} 个")

    total = 0
    for code in codes:
        cur_max = conn.execute(
            "SELECT MAX(trade_date) FROM sw_daily WHERE ts_code=?", (code,)
        ).fetchone()[0]
        s_date = cur_max if cur_max and cur_max > start_date else start_date
        for cs, ce in date_chunks(s_date, end_date, 1200):
            df = safe_call(
                lambda code=code, cs=cs, ce=ce: pro.sw_daily(ts_code=code, start_date=cs, end_date=ce),
                sleep_s=0.18,
            )
            if df is not None and not df.empty:
                cols = [
                    "ts_code", "trade_date", "name", "open", "high", "low", "close",
                    "pct_change", "vol", "amount", "pe", "pb", "float_mv", "total_mv",
                ]
                total += upsert_many(conn, "sw_daily", cols, df[cols].itertuples(index=False, name=None))
    print(f"[sw_daily] 同步申万一级行业行情 +{total} 条")


def sync_margin(pro, conn, start_date: str, end_date: str) -> None:
    cur_max = conn.execute("SELECT MAX(trade_date) FROM margin_daily").fetchone()[0]
    s_date = cur_max if cur_max and cur_max > start_date else start_date
    total = 0
    for cs, ce in date_chunks(s_date, end_date, 365):
        df = safe_call(lambda cs=cs, ce=ce: pro.margin(start_date=cs, end_date=ce), sleep_s=0.2)
        if df is not None and not df.empty:
            agg = df.groupby("trade_date", as_index=False)[["rzye", "rzmre", "rqye", "rzrqye"]].sum()
            cols = ["trade_date", "rzye", "rzmre", "rqye", "rzrqye"]
            total += upsert_many(conn, "margin_daily", cols, agg[cols].itertuples(index=False, name=None))
    print(f"[margin_daily] 同步两融汇总 +{total} 条")


def sync_cn10y_bond(conn, start_date: str, end_date: str | None = None) -> None:
    """从中债估值中心官网公开页面同步 10 年期中债国债收益率，失败时静默降级不阻断主流程。"""
    import re

    end_date = end_date or now_cst().strftime("%Y%m%d")
    cur_max = conn.execute("SELECT MAX(trade_date) FROM bond_yield").fetchone()[0]
    s_date = cur_max if cur_max and cur_max > start_date else start_date
    url = "https://yield.chinabond.com.cn/cbweb-pbc-web/pbc/historyQuery"
    rows: list[tuple[str, float]] = []

    try:
        for cs, ce in date_chunks(s_date, end_date, 360):
            s_fmt = f"{cs[:4]}-{cs[4:6]}-{cs[6:8]}"
            e_fmt = f"{ce[:4]}-{ce[4:6]}-{ce[6:8]}"
            params = {
                "startDate": s_fmt,
                "endDate": e_fmt,
                "gjqx": "0",
                "qxId": "ycqx",
                "locale": "cn_ZH",
            }
            resp = requests.get(url, params=params, timeout=15)
            resp.raise_for_status()
            for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", resp.text, re.S):
                cells = [
                    re.sub(r"<[^>]+>", "", c).strip()
                    for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)
                ]
                if len(cells) >= 9 and cells[0] == "中债国债收益率曲线":
                    d_str = cells[1].replace("-", "")
                    val_str = cells[8]
                    if len(d_str) == 8 and val_str:
                        try:
                            rows.append((d_str, float(val_str)))
                        except ValueError:
                            pass
            time.sleep(0.2)
        if rows:
            upsert_many(conn, "bond_yield", ["trade_date", "cn10y"], rows)
            print(f"[bond_yield] 从中债官网同步 10Y 国债收益率 +{len(rows)} 条")
        else:
            print("[bond_yield] 未获取到 10Y 国债数据，将使用降级权重")
    except Exception as exc:
        print(f"[bond_yield] 获取 10Y 国债收益率失败（已安全降级）: {exc}")


def sync_market_breadth(pro, conn, open_days: list[str], breadth_days: int = 800) -> None:
    """
    增量同步全市场广度（含 MA20/MA30/MA60 占比、20日新低占比、前5%成交拥挤度、上涨成交额占比、涨跌停统计）。
    使用 close/pre_close 连乘构造复权可比价，严格不落盘个股，仅落盘每日聚合指标。
    """
    target_days = open_days[-breadth_days:] if len(open_days) > breadth_days else open_days
    existing = {
        r[0]
        for r in conn.execute(
            "SELECT trade_date FROM market_breadth WHERE above_ma60_pct IS NOT NULL AND above_ma30_pct IS NOT NULL AND low20_pct IS NOT NULL"
        ).fetchall()
    }
    existing_limits = {
        r[0]: (r[1], r[2], r[3])
        for r in conn.execute(
            "SELECT trade_date, limit_up_count, limit_down_count, broken_limit_count FROM market_breadth WHERE limit_up_count IS NOT NULL"
        ).fetchall()
    }
    missing = [d for d in target_days if d not in existing]
    if not missing:
        print(f"[market_breadth] 最近 {len(target_days)} 个交易日（含 6 项直接指标）已全部完整，无需补齐。")
        return

    first_missing_idx = open_days.index(missing[0])
    warmup_start_idx = max(0, first_missing_idx - 65)
    fetch_days = open_days[warmup_start_idx : open_days.index(missing[-1]) + 1]
    print(f"[market_breadth] 需补齐 {len(missing)} 天（含预热共遍历 {len(fetch_days)} 天）...")

    # 使用内存滑动窗口记录每只股票最近 60 日复权可比价 J，不落盘个股
    hist_adj: dict[str, deque] = {}
    last_j: dict[str, float] = {}
    batch_rows = []
    t0 = time.time()

    cols = [
        "trade_date", "total_stocks", "up_count", "down_count", "flat_count",
        "above_ma20_count", "above_ma60_count", "above_ma20_pct", "above_ma60_pct",
        "limit_up_count", "limit_down_count", "broken_limit_count", "total_amount",
        "above_ma30_pct", "low20_pct", "top5_amount_pct", "up_amount_pct",
    ]

    for idx, d in enumerate(fetch_days, 1):
        df = safe_call(lambda d=d: pro.daily(trade_date=d), sleep_s=0.14)
        if df is None or df.empty:
            continue

        above20 = above30 = above60 = 0
        valid20 = valid30 = valid60 = 0
        low20_cnt = valid_low20 = 0

        for ts_code, close, pre_close in zip(
            df["ts_code"].values, df["close"].values, df["pre_close"].values
        ):
            if pd.isna(close) or close <= 0:
                continue
            prev_val = last_j.get(ts_code, 1.0)
            if pd.notna(pre_close) and pre_close > 0:
                cur_j = prev_val * (float(close) / float(pre_close))
            else:
                cur_j = prev_val
            last_j[ts_code] = cur_j

            dq = hist_adj.get(ts_code)
            if dq is None:
                dq = deque(maxlen=60)
                hist_adj[ts_code] = dq

            # 先用此前 20 个有效日判断今日是否创 20 日新低
            if len(dq) >= 20:
                valid_low20 += 1
                prev20_min = min(list(dq)[-20:])
                if cur_j < prev20_min:
                    low20_cnt += 1

            dq.append(cur_j)
            n = len(dq)
            if n >= 20:
                valid20 += 1
                if cur_j > (sum(list(dq)[-20:]) / 20.0):
                    above20 += 1
            if n >= 30:
                valid30 += 1
                if cur_j > (sum(list(dq)[-30:]) / 30.0):
                    above30 += 1
            if n >= 60:
                valid60 += 1
                if cur_j > (sum(dq) / 60.0):
                    above60 += 1

        if d in existing or d not in missing:
            continue

        pct = df["pct_chg"].fillna(0)
        amt = df["amount"].fillna(0).to_numpy(dtype=np.float64)
        up_mask = (pct > 0).to_numpy()
        up_cnt = int(up_mask.sum())
        down_cnt = int((pct < 0).sum())
        flat_cnt = int((pct == 0).sum())
        total_cnt = len(df)
        total_amount = float(np.sum(amt))

        # 前 5% 成交额拥挤度 & 上涨成交额占比
        top5_pct = None
        up_amt_pct = None
        valid_amt = amt[amt > 0]
        if len(valid_amt) > 100 and total_amount > 0:
            k_top = max(1, int(round(len(valid_amt) * 0.05)))
            top_sum = float(np.sum(np.sort(valid_amt)[-k_top:]))
            top5_pct = top_sum / total_amount * 100.0
            up_amt_pct = float(np.sum(amt[up_mask])) / total_amount * 100.0

        # 复用已有涨跌停统计，避免重复请求
        if d in existing_limits:
            lu_cnt, ld_cnt, br_cnt = existing_limits[d]
        else:
            lu_cnt = ld_cnt = br_cnt = 0
            try:
                df_lim = safe_call(lambda d=d: pro.limit_list_d(trade_date=d), sleep_s=0.12)
                if df_lim is not None and not df_lim.empty and "limit" in df_lim.columns:
                    lu_cnt = int((df_lim["limit"] == "U").sum())
                    ld_cnt = int((df_lim["limit"] == "D").sum())
                    br_cnt = int((df_lim["limit"] == "Z").sum())
            except Exception:
                pass

        ma20_pct = (above20 / valid20 * 100.0) if valid20 > 100 else None
        ma30_pct = (above30 / valid30 * 100.0) if valid30 > 100 else None
        ma60_pct = (above60 / valid60 * 100.0) if valid60 > 100 else None
        low20_pct = (low20_cnt / valid_low20 * 100.0) if valid_low20 > 100 else None

        batch_rows.append((
            d, total_cnt, up_cnt, down_cnt, flat_cnt,
            above20, above60, ma20_pct, ma60_pct,
            lu_cnt, ld_cnt, br_cnt, total_amount,
            ma30_pct, low20_pct, top5_pct, up_amt_pct,
        ))

        if len(batch_rows) >= 25:
            upsert_many(conn, "market_breadth", cols, batch_rows)
            batch_rows.clear()
            elapsed = time.time() - t0
            print(f"  进度 {idx}/{len(fetch_days)} ({d}), 已耗时 {elapsed:.1f}s")

    if batch_rows:
        upsert_many(conn, "market_breadth", cols, batch_rows)
    print(f"[market_breadth] 完成，耗时 {time.time() - t0:.1f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description="同步 Tushare 大盘与板块历史数据到 SQLite")
    parser.add_argument("--start", default="20180101", help="起始日期 YYYYMMDD (默认 20180101)")
    parser.add_argument("--skip-breadth", action="store_true", help="跳过全市场广度同步（极速模式）")
    parser.add_argument("--breadth-days", type=int, default=260, help="市场广度补齐最近多少个交易日")
    args = parser.parse_args()

    init_db(DB_PATH)
    pro = get_pro()
    today_str = now_cst().strftime("%Y%m%d")

    with get_conn(DB_PATH) as conn:
        open_days = sync_trade_cal(pro, conn, args.start, today_str)
        end_date = open_days[-1]
        sync_indices(pro, conn, args.start, end_date)
        sync_sw_industries(pro, conn, args.start, end_date)
        sync_margin(pro, conn, args.start, end_date)
        sync_cn10y_bond(conn, args.start, end_date)
        if not args.skip_breadth:
            sync_market_breadth(pro, conn, open_days, breadth_days=args.breadth_days)

        upsert_many(
            conn,
            "sync_meta",
            ["key", "value", "updated_at"],
            [("last_trade_date", end_date, dt.datetime.now().isoformat(timespec="seconds"))],
        )

    print("\n全部同步任务完成！数据库路径:", DB_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
