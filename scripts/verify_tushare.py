#!/usr/bin/env python3
"""
Tushare 接口权限验证脚本
安全读取同项目根目录 .env 中的 TUSHARE_TOKEN，逐一测试大盘与板块中期风险监控所需的核心接口。
"""

import os
import sys
import time
import datetime as dt
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"


def load_env(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"未找到配置文件: {path}")
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> int:
    load_env(ENV_PATH)
    token = os.environ.get("TUSHARE_TOKEN", "").strip()
    if not token:
        print("ERROR: .env 中未配置 TUSHARE_TOKEN", file=sys.stderr)
        return 1

    import tushare as ts

    ts.set_token(token)
    pro = ts.pro_api(token)

    print(f"Token 已加载（尾号 ****{token[-4:]}），开始验证接口权限...\n")

    # 1. 先查最近一个交易日（避免硬编码日期）
    today = dt.date.today()
    start_cal = (today - dt.timedelta(days=30)).strftime("%Y%m%d")
    end_cal = today.strftime("%Y%m%d")
    latest_trade_date = None
    prev_trade_date = None

    try:
        cal_df = pro.trade_cal(
            exchange="SSE", start_date=start_cal, end_date=end_cal, is_open="1"
        )
        cal_df = cal_df.sort_values("cal_date", ascending=False)
        # 过滤掉今天（如果今天尚未收盘），优先取前一个已完成交易日确保各衍生表已落库
        dates = [d for d in cal_df["cal_date"].tolist() if d < end_cal]
        if not dates:
            dates = cal_df["cal_date"].tolist()
        latest_trade_date = dates[0]
        prev_trade_date = dates[1] if len(dates) > 1 else dates[0]
        print(f"[OK] trade_cal (交易日历) -> 最近已完成交易日: {latest_trade_date} (前一交易日: {prev_trade_date})")
    except Exception as e:
        print(f"[FAIL] trade_cal (交易日历) -> {e}")
        return 1

    start_90d = (
        dt.datetime.strptime(latest_trade_date, "%Y%m%d") - dt.timedelta(days=90)
    ).strftime("%Y%m%d")

    tests = [
        (
            "index_daily",
            "大盘宽基日线 (沪深300)",
            lambda: pro.index_daily(
                ts_code="000300.SH", start_date=start_90d, end_date=latest_trade_date
            ),
        ),
        (
            "index_weekly",
            "大盘宽基周线 (沪深300)",
            lambda: pro.index_weekly(
                ts_code="000300.SH", start_date=start_90d, end_date=latest_trade_date
            ),
        ),
        (
            "index_dailybasic",
            "大盘每日估值 PE/PB/换手率",
            lambda: pro.index_dailybasic(
                ts_code="000300.SH", start_date=start_90d, end_date=latest_trade_date
            ),
        ),
        (
            "index_classify",
            "申万2021一级行业分类",
            lambda: pro.index_classify(level="L1", src="SW2021"),
        ),
        (
            "sw_daily",
            "申万行业日线 (含PE/PB/成交额)",
            lambda: pro.sw_daily(trade_date=latest_trade_date),
        ),
        (
            "daily",
            "全市场单日行情 (用于后端聚合市场广度)",
            lambda: pro.daily(trade_date=latest_trade_date),
        ),
        (
            "limit_list_d",
            "每日涨跌停/炸板统计",
            lambda: pro.limit_list_d(trade_date=latest_trade_date),
        ),
        (
            "margin",
            "两融汇总数据",
            lambda: pro.margin(trade_date=prev_trade_date),
        ),
        (
            "yc_cb",
            "中债国债收益率曲线 (用于ERP股债性价比)",
            lambda: pro.yc_cb(
                ts_code="1001.CB",
                curve_type="0",
                trade_date=prev_trade_date,
                curve_term=10.0,
            ),
        ),
    ]

    ok_count = 0
    for api_name, desc, fn in tests:
        t0 = time.time()
        try:
            df = fn()
            elapsed = time.time() - t0
            rows = len(df) if df is not None else 0
            cols = list(df.columns)[:8] if df is not None and len(df.columns) > 0 else []
            status = "OK" if rows > 0 else "EMPTY"
            if rows > 0:
                ok_count += 1
            print(f"[{status:5s}] {api_name:18s} | {desc} | rows={rows} | {elapsed:.2f}s | cols={cols}")
        except Exception as e:
            elapsed = time.time() - t0
            print(f"[FAIL ] {api_name:18s} | {desc} | {elapsed:.2f}s | err={e}")
        time.sleep(0.35)

    print(f"\n验证完成：{ok_count}/{len(tests)} 个接口返回有效数据。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
