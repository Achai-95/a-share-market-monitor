"""SQLite 本地数据存储层"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable, Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DB_PATH = DATA_DIR / "market.db"

CORE_INDICES = [
    ("000300.SH", "沪深300", "大盘蓝筹"),
    ("000905.SH", "中证500", "中盘均衡"),
    ("000852.SH", "中证1000", "小盘成长"),
    ("399006.SZ", "创业板指", "成长赛道"),
    ("000688.SH", "科创50", "硬科技"),
    ("000001.SH", "上证指数", "综合大盘"),
]

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS trade_cal (
    cal_date TEXT PRIMARY KEY,
    is_open INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS index_daily (
    ts_code TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    open REAL,
    high REAL,
    low REAL,
    close REAL,
    pre_close REAL,
    pct_chg REAL,
    vol REAL,
    amount REAL,
    PRIMARY KEY (ts_code, trade_date)
);
CREATE INDEX IF NOT EXISTS idx_index_daily_date ON index_daily(trade_date);

CREATE TABLE IF NOT EXISTS index_dailybasic (
    ts_code TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    total_mv REAL,
    float_mv REAL,
    turnover_rate REAL,
    turnover_rate_f REAL,
    pe REAL,
    pe_ttm REAL,
    pb REAL,
    PRIMARY KEY (ts_code, trade_date)
);
CREATE INDEX IF NOT EXISTS idx_index_dailybasic_date ON index_dailybasic(trade_date);

CREATE TABLE IF NOT EXISTS sw_classify (
    index_code TEXT PRIMARY KEY,
    industry_name TEXT NOT NULL,
    industry_code TEXT
);

CREATE TABLE IF NOT EXISTS sw_daily (
    ts_code TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    name TEXT,
    open REAL,
    high REAL,
    low REAL,
    close REAL,
    pct_change REAL,
    vol REAL,
    amount REAL,
    pe REAL,
    pb REAL,
    float_mv REAL,
    total_mv REAL,
    PRIMARY KEY (ts_code, trade_date)
);
CREATE INDEX IF NOT EXISTS idx_sw_daily_date ON sw_daily(trade_date);

CREATE TABLE IF NOT EXISTS margin_daily (
    trade_date TEXT PRIMARY KEY,
    rzye REAL,
    rzmre REAL,
    rqye REAL,
    rzrqye REAL
);

CREATE TABLE IF NOT EXISTS bond_yield (
    trade_date TEXT PRIMARY KEY,
    cn10y REAL
);

CREATE TABLE IF NOT EXISTS market_breadth (
    trade_date TEXT PRIMARY KEY,
    total_stocks INTEGER,
    up_count INTEGER,
    down_count INTEGER,
    flat_count INTEGER,
    above_ma20_count INTEGER,
    above_ma60_count INTEGER,
    above_ma20_pct REAL,
    above_ma60_pct REAL,
    limit_up_count INTEGER,
    limit_down_count INTEGER,
    broken_limit_count INTEGER,
    total_amount REAL,
    above_ma30_pct REAL,
    low20_pct REAL,
    top5_amount_pct REAL,
    up_amount_pct REAL
);

CREATE TABLE IF NOT EXISTS sync_meta (
    key TEXT PRIMARY KEY,
    value TEXT,
    updated_at TEXT
);
"""


def get_conn(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    with get_conn(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        # 兼容已有旧表，安全补齐 v3 新增的 4 个直接市场指标列
        existing_cols = {
            r[1] for r in conn.execute("PRAGMA table_info(market_breadth)").fetchall()
        }
        for col_name in ("above_ma30_pct", "low20_pct", "top5_amount_pct", "up_amount_pct"):
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE market_breadth ADD COLUMN {col_name} REAL")
        conn.commit()


def upsert_many(
    conn: sqlite3.Connection,
    table: str,
    columns: Sequence[str],
    rows: Iterable[Sequence],
) -> int:
    rows_list = list(rows)
    if not rows_list:
        return 0
    cols_sql = ", ".join(columns)
    placeholders = ", ".join(["?"] * len(columns))
    sql = f"INSERT OR REPLACE INTO {table} ({cols_sql}) VALUES ({placeholders})"
    conn.executemany(sql, rows_list)
    conn.commit()
    return len(rows_list)
