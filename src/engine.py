#!/usr/bin/env python3
"""
A 股大盘与申万一级行业中期风险评分及无未来函数回测引擎
严格遵循 docs/scoring_design.md v1.0 规范：
- 所有历史分位仅使用截至 t-1 的历史窗口，杜绝未来函数
- 两融汇总固定滞后一个交易日 (t-1)
- 周线周内仅读上一完整周，周末交易日收盘后才读本周
- 经验相关性图连通分量去重，杜绝同源指标伪共振
- 企稳确认状态机，防止单边阴跌反复接飞刀
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.db import CORE_INDICES, DB_PATH, get_conn
from src.etf_map import get_etf_info
from src.payoff import compute_regime_series, evaluate_family_payoff
from src.playbook_v3 import (
    USER_FOCUS_SECTORS,
    compute_position_plan,
    compute_six_direct_metrics,
    compute_tech_discipline,
    score_and_classify_sector,
)
from src.radar import (
    build_weekly_radar_view,
    classify_radar_tag,
    compute_support_resistance,
    detect_low_ignition,
)
from src.signals import compute_trade_zones, summarize_trade_zone_at
from src.weekly import build_weekly_playbook

CYCLICAL_INDUSTRIES = {"煤炭", "钢铁", "有色金属", "基础化工", "石油石化"}
FINANCIAL_PROP_INDUSTRIES = {"银行", "房地产"}

INDEX_WEIGHTS = {"V": 0.30, "P": 0.25, "Q": 0.15, "B": 0.20, "L": 0.10}
SW_WEIGHTS = {"V": 0.30, "P": 0.25, "Q": 0.25, "B": 0.10, "L": 0.10}

DIM_LABELS = {
    "V": "估值便宜度",
    "P": "价格位置",
    "Q": "交易热度",
    "B": "赚钱广度",
    "L": "杠杆资金",
}

SW_DIM_LABELS = {
    "V": "行业估值",
    "P": "走势强弱",
    "Q": "成交拥挤度",
    "B": "大盘广度",
    "L": "融资环境",
}

HORIZONS = [20, 60, 120]


# ---------------------------------------------------------------------------
# 基础数学与无未来函数工具
# ---------------------------------------------------------------------------

def rolling_pct(arr: np.ndarray, window: int, n_min: int) -> np.ndarray:
    """
    严格无未来函数滚动分位：对位置 t，仅用 [max(0, t-window), t) 的有限值排名。
    返回 0~100 分数，不足 n_min 返回 NaN。
    """
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(n_min, n):
        val = arr[t]
        if not np.isfinite(val):
            continue
        ref = arr[max(0, t - window) : t]
        ref = ref[np.isfinite(ref)]
        cnt = len(ref)
        if cnt < n_min:
            continue
        less = np.sum(ref < val)
        eq = np.sum(ref == val)
        out[t] = 100.0 * (less + 0.5 * eq) / cnt
    return out


def rolling_mean_strict(arr: np.ndarray, k: int) -> np.ndarray:
    """最近 k 个交易日算术均值（含当日），须齐 k 个有限值。"""
    s = pd.Series(arr, dtype=np.float64)
    return s.rolling(window=k, min_periods=k).mean().to_numpy(dtype=np.float64)


def safe_log_pos(arr: np.ndarray) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float64)
    mask = np.isfinite(arr) & (arr > 0)
    out[mask] = np.log(arr[mask])
    return out


def build_weekly_position_score(
    dates: list[str], closes: np.ndarray, week_ma: int = 26, L: int = 156, n_min: int = 52
) -> np.ndarray:
    """
    从日线按交易日历构造完整交易周收盘：
    - 周内只读上一完整周，周末交易日收盘后才读本周
    - 在周频数组上计算 P_156(log(Cw / W_26(Cw)))，再映射回日历
    """
    n = len(dates)
    if n == 0:
        return np.array([], dtype=np.float64)

    iso_weeks = []
    for d in dates:
        dt_obj = dt.date(int(d[:4]), int(d[4:6]), int(d[6:8]))
        iso = dt_obj.isocalendar()
        iso_weeks.append((iso.year, iso.week))

    # 识别每个交易周的最后一个开市日下标
    week_end_indices: list[int] = []
    for i in range(n):
        if i == n - 1 or iso_weeks[i] != iso_weeks[i + 1]:
            week_end_indices.append(i)

    # 若最后一个交易日是周一~周四，仍保留其作为最新一周的索引？
    # 按设计规范：周内只读上一完整周；只有周末最后一个计划开市日才算完整周。
    # 对历史全部周均已完整；对最后一天，如果它是周五（weekday==4）算本周完整，否则最后一天读上一完整周。
    last_d = dates[-1]
    last_wd = dt.date(int(last_d[:4]), int(last_d[4:6]), int(last_d[6:8])).weekday()
    if last_wd < 4 and len(week_end_indices) > 1:
        week_end_indices = week_end_indices[:-1]

    w_close = np.array([closes[idx] for idx in week_end_indices], dtype=np.float64)
    w_ma = rolling_mean_strict(w_close, week_ma)
    ratio = np.full(len(w_close), np.nan, dtype=np.float64)
    valid = np.isfinite(w_close) & np.isfinite(w_ma) & (w_close > 0) & (w_ma > 0)
    ratio[valid] = np.log(w_close[valid] / w_ma[valid])
    w_score = rolling_pct(ratio, L, n_min)

    # 映射回日历：在 week_end_idx 当天收盘后可见，延续至下一个 week_end_idx 前一天
    daily_score = np.full(n, np.nan, dtype=np.float64)
    for k, end_idx in enumerate(week_end_indices):
        nxt_idx = week_end_indices[k + 1] if k + 1 < len(week_end_indices) else n
        daily_score[end_idx:nxt_idx] = w_score[k]
    return daily_score


def combine_subscores(
    parts: list[tuple[np.ndarray, float]], required_indices: list[int] | None = None
) -> np.ndarray:
    """维内按有效子分原比例重新归一；若 required_indices 中任一项缺失则整维缺失。"""
    n = len(parts[0][0])
    num = np.zeros(n, dtype=np.float64)
    den = np.zeros(n, dtype=np.float64)
    for arr, w in parts:
        valid = np.isfinite(arr)
        num[valid] += arr[valid] * w
        den[valid] += w
    out = np.full(n, np.nan, dtype=np.float64)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    if required_indices:
        for idx in required_indices:
            req_arr = parts[idx][0]
            out[~np.isfinite(req_arr)] = np.nan
    return out


def compute_weighted_temp(
    dims: dict[str, np.ndarray],
    weights: dict[str, float],
    min_dims: int = 3,
    min_coverage: float = 0.65,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (T, M_available_dims, coverage)"""
    keys = list(weights.keys())
    n = len(next(iter(dims.values())))
    num = np.zeros(n, dtype=np.float64)
    cov = np.zeros(n, dtype=np.float64)
    m_cnt = np.zeros(n, dtype=np.int32)
    for k in keys:
        arr = dims[k]
        w = weights[k]
        valid = np.isfinite(arr)
        num[valid] += arr[valid] * w
        cov[valid] += w
        m_cnt[valid] += 1
    temp = np.full(n, np.nan, dtype=np.float64)
    ok = (m_cnt >= min_dims) & (cov >= min_coverage - 1e-9)
    temp[ok] = num[ok] / cov[ok]
    return temp, m_cnt, cov


def _spearman_pair(a: np.ndarray, b: np.ndarray, min_obs: int = 126) -> float | None:
    mask = np.isfinite(a) & np.isfinite(b)
    if np.sum(mask) < min_obs:
        return None
    sa = pd.Series(a[mask]).rank(method="average").to_numpy(copy=True)
    sb = pd.Series(b[mask]).rank(method="average").to_numpy(copy=True)
    sa = sa - sa.mean()
    sb = sb - sb.mean()
    denom = math.sqrt(float(np.dot(sa, sa) * np.dot(sb, sb)))
    if denom <= 1e-12:
        return None
    return float(np.dot(sa, sb) / denom)


def _connected_components(nodes: list[str], adj: dict[str, set[str]]) -> list[list[str]]:
    visited: set[str] = set()
    comps: list[list[str]] = []
    for node in nodes:
        if node in visited:
            continue
        comp = []
        stack = [node]
        visited.add(node)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj.get(cur, ()):
                if nb in nodes and nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        comps.append(sorted(comp))
    return comps


def compute_resonance_series(
    dims: dict[str, np.ndarray],
    is_sector: bool = False,
    cold_th: float = 20.0,
    hot_th: float = 80.0,
    corr_win: int = 252,
    corr_th: float = 0.75,
) -> dict[str, Any]:
    """
    计算每日经验相关性去重后的冷票 Kc、热票 Kh、以及详细分组信息。
    仅在候选维度 >= 2 的日子计算 Spearman 相关性矩阵，保证极快速度。
    """
    keys = ["V", "P", "Q", "B", "L"]
    n = len(dims["V"])
    kc = np.zeros(n, dtype=np.int32)
    kh = np.zeros(n, dtype=np.int32)
    kc_raw = np.zeros(n, dtype=np.int32)
    kh_raw = np.zeros(n, dtype=np.int32)
    sector_cold_ok = np.zeros(n, dtype=bool)
    sector_hot_ok = np.zeros(n, dtype=bool)
    cold_groups_last: list[list[str]] = []
    hot_groups_last: list[list[str]] = []

    mat = np.vstack([dims[k] for k in keys])  # shape (5, n)

    for t in range(n):
        col = mat[:, t]
        cold_nodes = [keys[i] for i in range(5) if np.isfinite(col[i]) and col[i] <= cold_th]
        hot_nodes = [keys[i] for i in range(5) if np.isfinite(col[i]) and col[i] >= hot_th]
        kc_raw[t] = len(cold_nodes)
        kh_raw[t] = len(hot_nodes)

        def eval_side(nodes: list[str]) -> tuple[int, list[list[str]], bool]:
            if len(nodes) == 0:
                return 0, [], False
            if len(nodes) == 1:
                return 1, [nodes], False
            s_idx = max(0, t - corr_win)
            adj: dict[str, set[str]] = {u: set() for u in nodes}
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    u, v = nodes[i], nodes[j]
                    ui, vi = keys.index(u), keys.index(v)
                    rho = _spearman_pair(mat[ui, s_idx:t], mat[vi, s_idx:t], min_obs=126)
                    # 历史不足或高相关均连边，避免伪独立
                    if rho is None or abs(rho) >= corr_th:
                        adj[u].add(v)
                        adj[v].add(u)
            comps = _connected_components(nodes, adj)
            # 行业强信号要求 V/P/Q 至少两项在候选且位于不同连通分量
            vpq_comps = 0
            for c in comps:
                if any(x in ("V", "P", "Q") for x in c):
                    vpq_comps += 1
            return len(comps), comps, (vpq_comps >= 2)

        c_cnt, c_grps, c_sec_ok = eval_side(cold_nodes)
        h_cnt, h_grps, h_sec_ok = eval_side(hot_nodes)
        kc[t] = c_cnt
        kh[t] = h_cnt
        sector_cold_ok[t] = c_sec_ok if is_sector else True
        sector_hot_ok[t] = h_sec_ok if is_sector else True
        if t == n - 1:
            cold_groups_last = c_grps
            hot_groups_last = h_grps

    return {
        "kc": kc,
        "kh": kh,
        "kc_raw": kc_raw,
        "kh_raw": kh_raw,
        "sector_cold_ok": sector_cold_ok,
        "sector_hot_ok": sector_hot_ok,
        "cold_groups_last": cold_groups_last,
        "hot_groups_last": hot_groups_last,
    }


def run_stabilization_state_machine(
    dates: list[str],
    closes: np.ndarray,
    temp: np.ndarray,
    m_cnt: np.ndarray,
    cov: np.ndarray,
    dims: dict[str, np.ndarray],
    res: dict[str, Any],
    b20: np.ndarray,
    hs300_closes: np.ndarray | None = None,
    is_sector: bool = False,
) -> dict[str, Any]:
    """
    严格实现 5.2 节防“接飞刀”企稳状态机：
    - 仍在下行 F
    - 价格止跌 G
    - 参与改善 J
    - 观察窗口 [a, a+14]，确认后锁定，需连续 5 日 T>30 且间隔 >=20 交易日方可再确认
    """
    n = len(dates)
    ma20 = rolling_mean_strict(closes, 20)
    ma60 = rolling_mean_strict(closes, 60)

    kc = res["kc"]
    kh = res["kh"]
    sec_cold_ok = res["sector_cold_ok"]

    # 预计算 F / G / J
    flag_F = np.zeros(n, dtype=bool)
    flag_new_low = np.zeros(n, dtype=bool)
    flag_G = np.zeros(n, dtype=bool)
    flag_J = np.zeros(n, dtype=bool)

    for t in range(n):
        c_t = closes[t]
        if not np.isfinite(c_t):
            continue
        # F: 仍在下行（用于首页警告）；确认期防接飞刀检查是否仍在创 20 日新低
        f_down = False
        f_new_low = False
        if t >= 10 and np.isfinite(ma60[t]) and np.isfinite(ma60[t - 10]):
            if c_t < ma60[t] and ma60[t] < ma60[t - 10]:
                f_down = True
        if t >= 20:
            prev20 = closes[t - 20 : t]
            if np.all(np.isfinite(prev20)) and c_t < np.min(prev20):
                f_down = True
                f_new_low = True
        flag_F[t] = f_down
        flag_new_low[t] = f_new_low

        # G: 连续三日 C > MA20 且 MA20_t >= MA20_{t-5}
        if t >= 5 and np.isfinite(ma20[t]) and np.isfinite(ma20[t - 5]):
            if ma20[t] >= ma20[t - 5]:
                if (
                    np.isfinite(ma20[t - 1])
                    and np.isfinite(ma20[t - 2])
                    and closes[t] > ma20[t]
                    and closes[t - 1] > ma20[t - 1]
                    and closes[t - 2] > ma20[t - 2]
                ):
                    flag_G[t] = True

        # J: 参与改善
        if not is_sector:
            if t >= 5 and np.isfinite(b20[t]) and np.isfinite(b20[t - 5]):
                # b20 为 0~100 百分比，0.05 对应 5.0 个百分点
                if (b20[t] - b20[t - 5]) >= 5.0:
                    flag_J[t] = True
            elif not np.isfinite(b20[t]):
                # 历史无广度数据时，仅在回测早年以“5日涨幅为正且放量/企稳”做保守替代，不放水
                if t >= 5 and np.isfinite(closes[t - 5]) and closes[t] > closes[t - 5] * 1.01:
                    flag_J[t] = True
        else:
            if (
                t >= 5
                and hs300_closes is not None
                and np.isfinite(closes[t - 5])
                and np.isfinite(hs300_closes[t])
                and np.isfinite(hs300_closes[t - 5])
                and closes[t - 5] > 0
                and hs300_closes[t - 5] > 0
            ):
                rel5 = math.log(closes[t] / closes[t - 5]) - math.log(
                    hs300_closes[t] / hs300_closes[t - 5]
                )
                b_ok = True
                if np.isfinite(b20[t]) and np.isfinite(b20[t - 5]):
                    b_ok = b20[t] >= b20[t - 5]
                if rel5 > 0 and b_ok:
                    flag_J[t] = True

    # 状态机遍历
    # state: "IDLE", "WATCHING", "LOCKED"
    state = "IDLE"
    anchor_idx = -1
    anchor_temp = np.nan
    anchor_kc = 0
    last_confirm_idx = -999
    release_streak = 0

    confirm_flags = np.zeros(n, dtype=bool)
    anchor_flags = np.zeros(n, dtype=bool)
    state_history: list[str] = ["IDLE"] * n
    confirm_events: list[dict[str, Any]] = []

    for t in range(n):
        t_val = temp[t]
        vp_ok = np.isfinite(dims["V"][t]) and np.isfinite(dims["P"][t])
        op_ok = (m_cnt[t] >= 4) and (cov[t] >= 0.80 - 1e-9) and vp_ok

        is_anchor = (
            np.isfinite(t_val)
            and (t_val <= 20.0)
            and (kc[t] >= 2)
            and (kh[t] == 0)
            and op_ok
            and bool(sec_cold_ok[t])
        )
        if is_anchor:
            anchor_flags[t] = True

        if state == "LOCKED":
            if np.isfinite(t_val) and t_val > 30.0:
                release_streak += 1
                if release_streak >= 5:
                    state = "IDLE"
                    release_streak = 0
            else:
                release_streak = 0

        if state == "IDLE" and is_anchor:
            state = "WATCHING"
            anchor_idx = t
            anchor_temp = float(t_val)
            anchor_kc = int(kc[t])

        if state == "WATCHING":
            # 超时（25交易日）或反转取消
            if (t - anchor_idx) > 25 or (np.isfinite(t_val) and t_val > 45.0) or (kh[t] > 0):
                state = "LOCKED"
                release_streak = 0
            else:
                can_confirm = (
                    np.isfinite(t_val)
                    and (t_val <= 45.0)
                    and op_ok
                    and (kh[t] == 0)
                    and (not flag_new_low[t])
                    and flag_G[t]
                    and flag_J[t]
                    and ((t - last_confirm_idx) >= 20)
                )
                if can_confirm:
                    confirm_flags[t] = True
                    last_confirm_idx = t
                    confirm_events.append(
                        {
                            "confirm_idx": t,
                            "confirm_date": dates[t],
                            "anchor_date": dates[anchor_idx],
                            "anchor_temp": round(anchor_temp, 1),
                            "anchor_kc": anchor_kc,
                            "confirm_temp": round(float(t_val), 1),
                            "close": float(closes[t]),
                        }
                    )
                    state = "LOCKED"
                    release_streak = 0

        state_history[t] = state

    return {
        "flag_F": flag_F,
        "flag_G": flag_G,
        "flag_J": flag_J,
        "anchor_flags": anchor_flags,
        "confirm_flags": confirm_flags,
        "state_history": state_history,
        "confirm_events": confirm_events,
        "last_confirm_date": confirm_events[-1]["confirm_date"] if confirm_events else None,
        "current_state": state_history[-1] if state_history else "IDLE",
        "current_F": bool(flag_F[-1]) if n else False,
        "current_G": bool(flag_G[-1]) if n else False,
        "current_J": bool(flag_J[-1]) if n else False,
    }


# ---------------------------------------------------------------------------
# 回测统计（冷却期去重 + 胜率 + 中位数收益 + 期间最大回撤中位数）
# ---------------------------------------------------------------------------

def eval_event_indices(
    closes: np.ndarray, event_indices: list[int], cooldown: int = 20
) -> dict[str, Any]:
    """
    给定原始触发下标列表，按 cooldown 交易日去重后，统计未来 20/60/120 交易日表现。
    买入价：信号日 t 的收盘价（晚间决策，次日开盘/收盘近似；此处固定收盘价口径，无未来函数）。
    """
    dedup: list[int] = []
    last_i = -9999
    for idx in event_indices:
        if idx - last_i >= cooldown:
            dedup.append(idx)
            last_i = idx

    n = len(closes)
    result: dict[str, Any] = {"raw_days": len(event_indices), "events": len(dedup), "horizons": {}}

    for h in HORIZONS:
        rets = []
        mdds = []
        for idx in dedup:
            if idx + h >= n:
                continue
            entry = closes[idx]
            exit_p = closes[idx + h]
            if not (np.isfinite(entry) and np.isfinite(exit_p) and entry > 0):
                continue
            window_p = closes[idx : idx + h + 1]
            if not np.all(np.isfinite(window_p)):
                continue
            ret = (exit_p / entry - 1.0) * 100.0
            min_p = float(np.min(window_p))
            mdd = (min_p / entry - 1.0) * 100.0  # 买入后相对成本的最大浮亏
            rets.append(ret)
            mdds.append(mdd)

        m = len(rets)
        if m == 0:
            result["horizons"][str(h)] = {
                "n": 0,
                "win_rate": None,
                "median_ret": None,
                "mean_ret": None,
                "median_mdd": None,
            }
        else:
            arr_r = np.array(rets, dtype=np.float64)
            arr_m = np.array(mdds, dtype=np.float64)
            result["horizons"][str(h)] = {
                "n": m,
                "win_rate": round(float(np.mean(arr_r > 0) * 100.0), 1),
                "median_ret": round(float(np.median(arr_r)), 2),
                "mean_ret": round(float(np.mean(arr_r)), 2),
                "median_mdd": round(float(np.median(arr_m)), 2),
            }
    return result


def build_backtest_summary(
    closes: np.ndarray,
    temp: np.ndarray,
    res: dict[str, Any],
    stab: dict[str, Any],
) -> dict[str, Any]:
    """构建温度 5 桶 + 共振等级 + 企稳确认的完整回测表。"""
    n = len(closes)
    buckets = [
        ("极冷 (0~20)", [i for i in range(n) if np.isfinite(temp[i]) and temp[i] <= 20.0]),
        ("偏冷 (20~40)", [i for i in range(n) if np.isfinite(temp[i]) and 20.0 < temp[i] <= 40.0]),
        ("适中 (40~60)", [i for i in range(n) if np.isfinite(temp[i]) and 40.0 < temp[i] < 60.0]),
        ("偏热 (60~80)", [i for i in range(n) if np.isfinite(temp[i]) and 60.0 <= temp[i] < 80.0]),
        ("极热 (80~100)", [i for i in range(n) if np.isfinite(temp[i]) and temp[i] >= 80.0]),
    ]
    bucket_stats = [{"label": lbl, **eval_event_indices(closes, idxs, cooldown=20)} for lbl, idxs in buckets]

    kc = res["kc"]
    kh = res["kh"]
    res_groups = [
        ("高冷共振 (≥3维冷)", [i for i in range(n) if np.isfinite(temp[i]) and kc[i] >= 3 and kh[i] == 0]),
        ("双维冷共振 (2维冷)", [i for i in range(n) if np.isfinite(temp[i]) and kc[i] == 2 and kh[i] == 0]),
        ("单维偏冷 (1维冷)", [i for i in range(n) if np.isfinite(temp[i]) and kc[i] == 1 and kh[i] == 0]),
        ("无明显共振", [i for i in range(n) if np.isfinite(temp[i]) and kc[i] == 0 and kh[i] == 0]),
        ("偏热预警 (1~2维热)", [i for i in range(n) if np.isfinite(temp[i]) and 1 <= kh[i] <= 2 and kc[i] == 0]),
        ("高热共振 (≥3维热)", [i for i in range(n) if np.isfinite(temp[i]) and kh[i] >= 3 and kc[i] == 0]),
    ]
    resonance_stats = [{"label": lbl, **eval_event_indices(closes, idxs, cooldown=20)} for lbl, idxs in res_groups]

    confirm_idxs = [e["confirm_idx"] for e in stab["confirm_events"]]
    confirm_stats = eval_event_indices(closes, confirm_idxs, cooldown=20)

    return {
        "temp_buckets": bucket_stats,
        "resonance_groups": resonance_stats,
        "confirm_signal": confirm_stats,
    }


# ---------------------------------------------------------------------------
# 人话结论翻译器（零黑话、清晰行动建议）
# ---------------------------------------------------------------------------

def compute_momentum_and_diagnosis(
    closes: np.ndarray,
    temp: np.ndarray,
    dims: dict[str, np.ndarray],
    is_falling: bool,
    price_stable: bool,
    hs300_closes: np.ndarray | None,
    is_sector: bool = False,
) -> dict[str, Any]:
    """计算近 1 个月冷暖变化、连续偏冷天数、防‘一直冷下去’分类桶，以及一句人话原因。"""
    n = len(temp)
    cur_t = float(temp[-1]) if n and np.isfinite(temp[-1]) else None

    # 连续偏冷（<=35）或偏热（>=65）天数
    cold_streak = 0
    hot_streak = 0
    if cur_t is not None and cur_t <= 35.0:
        for i in range(n - 1, -1, -1):
            if np.isfinite(temp[i]) and temp[i] <= 35.0:
                cold_streak += 1
            else:
                break
    elif cur_t is not None and cur_t >= 65.0:
        for i in range(n - 1, -1, -1):
            if np.isfinite(temp[i]) and temp[i] >= 65.0:
                hot_streak += 1
            else:
                break

    temp_chg_20d = None
    if n > 20 and np.isfinite(temp[-1]) and np.isfinite(temp[-21]):
        temp_chg_20d = round(float(temp[-1] - temp[-21]), 1)

    ret_20d = None
    if n > 20 and np.isfinite(closes[-1]) and np.isfinite(closes[-21]) and closes[-21] > 0:
        ret_20d = round(float((closes[-1] / closes[-21] - 1.0) * 100.0), 2)

    rel_ret_20d = None
    if (
        ret_20d is not None
        and hs300_closes is not None
        and n > 20
        and np.isfinite(hs300_closes[-1])
        and np.isfinite(hs300_closes[-21])
        and hs300_closes[-21] > 0
    ):
        hs_ret = (hs300_closes[-1] / hs300_closes[-21] - 1.0) * 100.0
        rel_ret_20d = round(float(ret_20d - hs_ret), 2)

    # 生成一句最直白的人话亮点/风险点
    v = dims["V"][-1] if np.isfinite(dims["V"][-1]) else None
    p = dims["P"][-1] if np.isfinite(dims["P"][-1]) else None
    q = dims["Q"][-1] if np.isfinite(dims["Q"][-1]) else None

    notes = []
    if v is not None:
        if v <= 25:
            notes.append("估值很便宜")
        elif v <= 40:
            notes.append("估值不算贵")
        elif v >= 75:
            notes.append("估值偏贵")
    if q is not None:
        if q <= 25:
            notes.append("成交冷清没人抢" if is_sector else "交易很冷清")
        elif q >= 75:
            notes.append("资金扎堆太拥挤" if is_sector else "成交偏过热")
    if p is not None and len(notes) < 2:
        if p <= 25:
            notes.append("股价在低位")
        elif p >= 75:
            notes.append("股价已涨高")
    if is_falling:
        notes.append("但跌势还没刹住")
    elif price_stable:
        notes.append("短线已站稳20日线")
    elif temp_chg_20d is not None and temp_chg_20d >= 4.0:
        notes.append("近1月明显回暖")
    elif temp_chg_20d is not None and temp_chg_20d <= -4.0:
        notes.append("近1月还在降温")

    plain_reason = "，".join(notes[:2]) if notes else "各项指标不冷不热，处于中间位置"

    # 破解“一直冷下去”的 4 类行动桶
    if cur_t is None:
        bucket, bucket_label, trend_hint = "neutral", "数据不足", "观望"
    elif cur_t >= 65.0 or (q is not None and q >= 78.0):
        bucket = "overheated"
        bucket_label = "偏热拥挤 · 小心回撤"
        trend_hint = f"已偏热 {hot_streak} 天" if hot_streak >= 5 else "资金偏拥挤，别追高"
    elif cur_t <= 42.0:
        is_warming = (
            (not is_falling)
            and (
                price_stable
                or (temp_chg_20d is not None and temp_chg_20d >= 2.5)
                or (rel_ret_20d is not None and rel_ret_20d >= 2.0)
            )
        )
        if is_warming:
            bucket = "warming_cold"
            bucket_label = "便宜且在回暖 · 重点看"
            parts = []
            if price_stable:
                parts.append("站稳20日线")
            if temp_chg_20d is not None and temp_chg_20d > 0:
                parts.append(f"近1月升温+{temp_chg_20d:.0f}分")
            if rel_ret_20d is not None and rel_ret_20d > 0:
                parts.append(f"跑赢大盘+{rel_ret_20d:.1f}%")
            trend_hint = "，".join(parts[:2]) or "已有企稳迹象"
        else:
            bucket = "still_cold"
            bucket_label = "便宜但还在冷 · 等拐点"
            if cold_streak >= 20:
                trend_hint = f"已连续冷了 {cold_streak} 天，还在磨底，别急着重仓"
            elif is_falling:
                trend_hint = "价格还在往下探，先放自选等止跌"
            else:
                trend_hint = "人气还没起来，可能继续横盘"
    else:
        bucket = "neutral"
        bucket_label = "不冷不热 · 正常持有"
        if rel_ret_20d is not None and rel_ret_20d >= 3.0:
            trend_hint = f"近1月跑赢大盘 +{rel_ret_20d:.1f}%"
        elif rel_ret_20d is not None and rel_ret_20d <= -3.0:
            trend_hint = f"近1月跑输大盘 {rel_ret_20d:.1f}%"
        else:
            trend_hint = "跟着大盘正常波动"

    return {
        "cold_streak_days": cold_streak,
        "hot_streak_days": hot_streak,
        "temp_chg_20d": temp_chg_20d,
        "ret_20d": ret_20d,
        "rel_ret_20d": rel_ret_20d,
        "plain_reason": plain_reason,
        "action_bucket": bucket,
        "action_bucket_label": bucket_label,
        "trend_hint": trend_hint,
    }


def translate_human_verdict(
    temp_val: float | None,
    kc: int,
    kh: int,
    state: str,
    is_falling: bool,
    last_confirm_date: str | None,
    latest_date: str,
) -> dict[str, str]:
    if temp_val is None or not np.isfinite(temp_val):
        return {
            "zone": "数据不足",
            "zone_key": "unknown",
            "headline": "历史数据尚在积累中，暂不出结论",
            "action": "观望等待",
            "reason": "有效指标维度不足，暂时无法给出可靠冷热判断。",
        }

    # 检查是否刚企稳确认（近 5 天内）
    recently_confirmed = bool(last_confirm_date and last_confirm_date >= latest_date)

    if temp_val <= 20.0:
        zone, zone_key = "冰点极冷", "ice"
        if recently_confirmed:
            return {
                "zone": zone,
                "zone_key": zone_key,
                "headline": "很便宜，且刚刚出现止跌企稳信号",
                "action": "适合分批建仓",
                "reason": f"当前处于历史极低位，且有 {kc} 类独立指标同时提示过冷，价格已初步止跌。",
            }
        if is_falling:
            return {
                "zone": zone,
                "zone_key": zone_key,
                "headline": "已经很便宜，但跌势还没刹住车",
                "action": "加入观察 / 轻仓试探",
                "reason": f"估值和位置都很低（{kc} 类指标共振偏冷），但还在创新低或沿着下行趋势走，别急着一把梭哈，等止跌更稳。",
            }
        return {
            "zone": zone,
            "zone_key": zone_key,
            "headline": "处在历史冷门区，赔率很有吸引力",
            "action": "可开始定投 / 逢低分批买",
            "reason": f"当前温度仅 {temp_val:.0f} 分，{kc} 类独立指标偏冷，中期向下的空间相对有限。",
        }

    if temp_val <= 40.0:
        zone, zone_key = "偏冷机会区", "cool"
        if recently_confirmed:
            return {
                "zone": zone,
                "zone_key": zone_key,
                "headline": "此前很冷，现在已经初步企稳",
                "action": "适合分批建仓",
                "reason": "经历过极冷砸盘后价格重新站稳，中期胜率和性价比都比较舒服。",
            }
        return {
            "zone": zone,
            "zone_key": zone_key,
            "headline": "位置偏低，整体不算贵",
            "action": "适合逢低定投 / 持有",
            "reason": f"当前温度 {temp_val:.0f} 分，还没到极度恐慌的冰点，但中长期持有胜率已偏向有利。",
        }

    if temp_val < 60.0:
        zone, zone_key = "温度适中", "neutral"
        return {
            "zone": zone,
            "zone_key": zone_key,
            "headline": "不冷不热，处于历史中间位置",
            "action": "正常持有 / 不追高",
            "reason": f"当前温度 {temp_val:.0f} 分，估值和情绪都比较温和，没有明显的低估捡漏或过热风险。",
        }

    if temp_val < 80.0:
        zone, zone_key = "偏热拥挤区", "warm"
        return {
            "zone": zone,
            "zone_key": zone_key,
            "headline": "有点热闹了，性价比开始下降",
            "action": "别盲目追高 / 逐步止盈",
            "reason": f"当前温度 {temp_val:.0f} 分（{kh} 类指标偏热），短期可能还有惯性，但现在新开重仓容易买在半山腰。",
        }

    zone, zone_key = "高危过热区", "hot"
    return {
        "zone": zone,
        "zone_key": zone_key,
        "headline": "人声鼎沸，中期回撤风险很高",
        "action": "建议分批减仓 / 严控风险",
        "reason": f"当前温度高达 {temp_val:.0f} 分，{kh} 类独立指标同时过热，历史上在这个区间追高，未来 1~6 个月大概率不好赚钱。",
    }


# ---------------------------------------------------------------------------
# 主数据加载与全量计算管线
# ---------------------------------------------------------------------------

def load_all_and_compute(db_path: Path = DB_PATH) -> dict[str, Any]:
    t_start = time.time()
    with get_conn(db_path) as conn:
        cal_df = pd.read_sql_query(
            "SELECT cal_date FROM trade_cal WHERE is_open=1 ORDER BY cal_date", conn
        )
        idx_df = pd.read_sql_query("SELECT * FROM index_daily ORDER BY trade_date", conn)
        idx_b_df = pd.read_sql_query("SELECT * FROM index_dailybasic ORDER BY trade_date", conn)
        sw_cls_df = pd.read_sql_query("SELECT * FROM sw_classify ORDER BY index_code", conn)
        sw_df = pd.read_sql_query("SELECT * FROM sw_daily ORDER BY trade_date", conn)
        margin_df = pd.read_sql_query("SELECT * FROM margin_daily ORDER BY trade_date", conn)
        bond_df = pd.read_sql_query("SELECT * FROM bond_yield ORDER BY trade_date", conn)
        breadth_df = pd.read_sql_query("SELECT * FROM market_breadth ORDER BY trade_date", conn)

    # 以沪深300实际存在的日期作为有效交易日历主轴
    hs300_dates = sorted(idx_df.loc[idx_df["ts_code"] == "000300.SH", "trade_date"].unique().tolist())
    dates = hs300_dates
    n = len(dates)
    date_index = pd.Index(dates, name="trade_date")

    # 1. 共享维度 B（市场广度）
    bdf = breadth_df.set_index("trade_date").reindex(date_index)
    b60_raw = bdf["above_ma60_pct"].to_numpy(dtype=np.float64)
    b20_raw = bdf["above_ma20_pct"].to_numpy(dtype=np.float64)
    up_cnt = bdf["up_count"].to_numpy(dtype=np.float64)
    down_cnt = bdf["down_count"].to_numpy(dtype=np.float64)
    tot_cnt = bdf["total_stocks"].to_numpy(dtype=np.float64)
    lu_cnt = bdf["limit_up_count"].to_numpy(dtype=np.float64)
    ld_cnt = bdf["limit_down_count"].to_numpy(dtype=np.float64)

    a_raw = np.where((tot_cnt > 0) & np.isfinite(up_cnt) & np.isfinite(down_cnt), (up_cnt - down_cnt) / tot_cnt, np.nan)
    l_raw = np.where(np.isfinite(lu_cnt) & np.isfinite(ld_cnt), (lu_cnt - ld_cnt) / (lu_cnt + ld_cnt + 1.0), np.nan)

    b60_s = rolling_pct(b60_raw, 756, 252)
    b20_s = rolling_pct(b20_raw, 756, 252)
    a_s = rolling_pct(rolling_mean_strict(a_raw, 5), 252, 126)
    l_s = rolling_pct(rolling_mean_strict(l_raw, 5), 252, 126)
    dim_B_shared = combine_subscores([(b60_s, 0.50), (b20_s, 0.25), (a_s, 0.15), (l_s, 0.10)], required_indices=[0])

    # 2. 共享维度 L（融资活动，严格滞后 1 个交易日）
    mdf = margin_df.set_index("trade_date").reindex(date_index)
    rzye = mdf["rzye"].to_numpy(dtype=np.float64)
    rzmre = mdf["rzmre"].to_numpy(dtype=np.float64)

    f_chg20 = np.full(n, np.nan, dtype=np.float64)
    for t in range(20, n):
        if np.isfinite(rzye[t]) and np.isfinite(rzye[t - 20]) and rzye[t] > 0 and rzye[t - 20] > 0:
            f_chg20[t] = math.log(rzye[t] / rzye[t - 20])
    m5_i = rolling_mean_strict(rzmre, 5)
    m60_i = rolling_mean_strict(rzmre, 60)
    i_ratio = np.where(np.isfinite(m5_i) & np.isfinite(m60_i) & (m60_i > 0), m5_i / m60_i, np.nan)

    l1_raw = rolling_pct(f_chg20, 756, 252)
    l2_raw = rolling_pct(i_ratio, 756, 252)
    dim_L_unlagged = combine_subscores([(l1_raw, 0.60), (l2_raw, 0.40)])
    # 滞后 1 个交易日：日 t 晚间只能看 t-1 的两融汇总
    dim_L_shared = np.roll(dim_L_unlagged, 1)
    dim_L_shared[0] = np.nan

    # 3. 10Y 国债收益率（保守向后匹配，滞后 1 个交易日生效）
    ydf = bond_df.set_index("trade_date").reindex(date_index)
    y10_obs = ydf["cn10y"].to_numpy(dtype=np.float64) / 100.0  # 转为小数
    y10_obs_lagged = np.roll(y10_obs, 1)
    y10_obs_lagged[0] = np.nan
    has_new_y = np.isfinite(y10_obs_lagged)
    y10_ffill = pd.Series(y10_obs_lagged).ffill().to_numpy(dtype=np.float64)

    # 计算 ERP 平滑系数 q
    q_arr = np.zeros(n, dtype=np.float64)
    days_since_y = 999
    for t in range(n):
        if has_new_y[t]:
            days_since_y = 0
        else:
            days_since_y += 1
        win20 = has_new_y[max(0, t - 19) : t + 1]
        freq20 = float(np.sum(win20)) / 20.0
        q_arr[t] = max(0.0, min(1.0, 1.0 - days_since_y / 5.0)) * freq20

    # 4. 计算 6 大宽基指数
    indices_results: dict[str, Any] = {}
    index_payoff_items: list[dict[str, Any]] = []
    hs300_closes = None
    hs300_opens = None
    hs300_pb = None

    for ts_code, name, style in CORE_INDICES:
        d_sub = idx_df.loc[idx_df["ts_code"] == ts_code].set_index("trade_date").reindex(date_index)
        b_sub = idx_b_df.loc[idx_b_df["ts_code"] == ts_code].set_index("trade_date").reindex(date_index)

        opens = d_sub["open"].to_numpy(dtype=np.float64)
        highs = d_sub["high"].to_numpy(dtype=np.float64)
        lows = d_sub["low"].to_numpy(dtype=np.float64)
        closes = d_sub["close"].to_numpy(dtype=np.float64)
        pct_chg = d_sub["pct_chg"].to_numpy(dtype=np.float64)
        amounts = d_sub["amount"].to_numpy(dtype=np.float64)
        if ts_code == "000300.SH":
            hs300_closes = closes
            hs300_opens = opens
            hs300_highs = highs
            hs300_lows = lows
            hs300_amounts = amounts

        pe_ttm = b_sub["pe_ttm"].to_numpy(dtype=np.float64)
        pb = b_sub["pb"].to_numpy(dtype=np.float64)
        if ts_code == "000300.SH":
            hs300_pb = pb
        tr_f = b_sub["turnover_rate_f"].to_numpy(dtype=np.float64)
        tr = b_sub["turnover_rate"].to_numpy(dtype=np.float64)

        # V: 估值
        pe_s = rolling_pct(safe_log_pos(pe_ttm), 1260, 504)
        pb_s = rolling_pct(safe_log_pos(pb), 1260, 504)
        v_base = combine_subscores([(pe_s, 0.60), (pb_s, 0.40)])

        erp_raw = np.where(np.isfinite(pe_ttm) & (pe_ttm > 0) & np.isfinite(y10_ffill), (1.0 / pe_ttm) - y10_ffill, np.nan)
        erp_s = 100.0 - rolling_pct(erp_raw, 1260, 504)

        dim_V = np.full(n, np.nan, dtype=np.float64)
        for t in range(n):
            if not np.isfinite(v_base[t]):
                continue
            qt = q_arr[t] if (np.isfinite(erp_s[t]) and np.isfinite(pe_ttm[t]) and pe_ttm[t] > 0) else 0.0
            if qt <= 0.0:
                dim_V[t] = v_base[t]
            else:
                dim_V[t] = (1.0 - 0.30 * qt) * v_base[t] + 0.30 * qt * erp_s[t]

        # P: 周线价格位置
        dim_P = build_weekly_position_score(dates, closes)

        # Q: 交易活跃度
        q_f = rolling_pct(rolling_mean_strict(tr_f, 20), 756, 252)
        q_raw = rolling_pct(rolling_mean_strict(tr, 20), 756, 252)
        dim_Q = np.where(np.isfinite(q_f), q_f, q_raw)

        dims = {"V": dim_V, "P": dim_P, "Q": dim_Q, "B": dim_B_shared, "L": dim_L_shared}
        temp, m_cnt, cov = compute_weighted_temp(dims, INDEX_WEIGHTS)
        res = compute_resonance_series(dims, is_sector=False)
        stab = run_stabilization_state_machine(
            dates, closes, temp, m_cnt, cov, dims, res, b20_raw, hs300_closes=hs300_closes, is_sector=False
        )
        bt = build_backtest_summary(closes, temp, res, stab)

        latest_t = float(temp[-1]) if np.isfinite(temp[-1]) else None
        verdict = translate_human_verdict(
            latest_t, int(res["kc"][-1]), int(res["kh"][-1]),
            stab["current_state"], stab["current_F"], stab["last_confirm_date"], dates[-1],
        )
        diag = compute_momentum_and_diagnosis(
            closes, temp, dims, stab["current_F"], stab["current_G"], hs300_closes, is_sector=False
        )
        levels = compute_support_resistance(closes, highs, lows, amounts)
        ign = detect_low_ignition(dates, opens, closes, highs, lows, pct_chg, amounts, temp, is_index=True)
        q_last = float(dims["Q"][-1]) if np.isfinite(dims["Q"][-1]) else None
        rtag = classify_radar_tag(latest_t, q_last, ign["is_ignited"], levels["near_support"])

        # 导出近 750 交易日走势给前端画曲线
        tail = min(750, n)
        history = [
            {
                "date": dates[i],
                "close": round(float(closes[i]), 2) if np.isfinite(closes[i]) else None,
                "pct": round(float(pct_chg[i]), 2) if np.isfinite(pct_chg[i]) else None,
                "temp": round(float(temp[i]), 1) if np.isfinite(temp[i]) else None,
                "kc": int(res["kc"][i]),
                "kh": int(res["kh"][i]),
                "confirm": bool(stab["confirm_flags"][i]),
                "ign": bool(ign["daily_flags"][i]),
            }
            for i in range(n - tail, n)
        ]

        indices_results[ts_code] = {
            "ts_code": ts_code,
            "name": name,
            "style": style,
            "latest_date": dates[-1],
            "close": round(float(closes[-1]), 2) if np.isfinite(closes[-1]) else None,
            "pct_chg": round(float(pct_chg[-1]), 2) if np.isfinite(pct_chg[-1]) else None,
            "pe_ttm": round(float(pe_ttm[-1]), 2) if np.isfinite(pe_ttm[-1]) else None,
            "pb": round(float(pb[-1]), 2) if np.isfinite(pb[-1]) else None,
            "erp_pct": round(float(erp_raw[-1] * 100.0), 2) if np.isfinite(erp_raw[-1]) else None,
            "temp": round(latest_t, 1) if latest_t is not None else None,
            "coverage": round(float(cov[-1] * 100.0), 0),
            "dims": {k: (round(float(dims[k][-1]), 1) if np.isfinite(dims[k][-1]) else None) for k in ["V", "P", "Q", "B", "L"]},
            "kc": int(res["kc"][-1]),
            "kh": int(res["kh"][-1]),
            "kc_raw": int(res["kc_raw"][-1]),
            "kh_raw": int(res["kh_raw"][-1]),
            "cold_groups": res["cold_groups_last"],
            "hot_groups": res["hot_groups_last"],
            "state": stab["current_state"],
            "is_falling": stab["current_F"],
            "price_stable": stab["current_G"],
            "breadth_improve": stab["current_J"],
            "last_confirm_date": stab["last_confirm_date"],
            "verdict": verdict,
            "diag": diag,
            "levels": levels,
            "ignition": {"is_ignited": ign["is_ignited"], "detail": ign["detail"], "date": ign["date"]},
            "radar_tag": rtag,
            "etf": get_etf_info(ts_code),
            "backtest": bt,
            "history": history,
            "_raw_dims": dims,  # 仅供大盘总览汇总，导出 JSON 前剔除
        }
        index_payoff_items.append(
            {
                "key": ts_code,
                "ts_code": ts_code,
                "name": name,
                "etf": get_etf_info(ts_code),
                "opens": opens,
                "highs": highs,
                "lows": lows,
                "closes": closes,
                "pct_chg": pct_chg,
                "amounts": amounts,
                "pe_ttm": pe_ttm,
                "pb": pb,
                "dims": dims,
                "temp": temp,
                "kc": res["kc"],
                "kh": res["kh"],
            }
        )

    # 5. 大盘综合总览（6 个宽基 V/P/Q 横截面中位数 + 共享 B/L，收益与企稳绑定沪深300）
    ov_V = np.full(n, np.nan, dtype=np.float64)
    ov_P = np.full(n, np.nan, dtype=np.float64)
    ov_Q = np.full(n, np.nan, dtype=np.float64)
    all_codes = [c[0] for c in CORE_INDICES]
    for dim_key, target_arr in [("V", ov_V), ("P", ov_P), ("Q", ov_Q)]:
        stack = np.vstack([indices_results[c]["_raw_dims"][dim_key] for c in all_codes])
        hs300_arr = indices_results["000300.SH"]["_raw_dims"][dim_key]
        for t in range(n):
            col = stack[:, t]
            valid = col[np.isfinite(col)]
            if len(valid) >= 4 and np.isfinite(hs300_arr[t]):
                target_arr[t] = float(np.median(valid))

    ov_dims = {"V": ov_V, "P": ov_P, "Q": ov_Q, "B": dim_B_shared, "L": dim_L_shared}
    ov_temp, ov_m, ov_cov = compute_weighted_temp(ov_dims, INDEX_WEIGHTS)
    ov_res = compute_resonance_series(ov_dims, is_sector=False)
    ov_stab = run_stabilization_state_machine(
        dates, hs300_closes, ov_temp, ov_m, ov_cov, ov_dims, ov_res, b20_raw, hs300_closes=hs300_closes, is_sector=False
    )
    ov_bt = build_backtest_summary(hs300_closes, ov_temp, ov_res, ov_stab)
    ov_latest_t = float(ov_temp[-1]) if np.isfinite(ov_temp[-1]) else None
    ov_verdict = translate_human_verdict(
        ov_latest_t, int(ov_res["kc"][-1]), int(ov_res["kh"][-1]),
        ov_stab["current_state"], ov_stab["current_F"], ov_stab["last_confirm_date"], dates[-1],
    )

    tail = min(750, n)
    ov_history = [
        {
            "date": dates[i],
            "close": round(float(hs300_closes[i]), 2) if np.isfinite(hs300_closes[i]) else None,
            "temp": round(float(ov_temp[i]), 1) if np.isfinite(ov_temp[i]) else None,
            "kc": int(ov_res["kc"][i]),
            "kh": int(ov_res["kh"][i]),
            "confirm": bool(ov_stab["confirm_flags"][i]),
        }
        for i in range(n - tail, n)
    ]

    market_overview = {
        "name": "大盘综合温度",
        "subtitle": "六大宽基综合评分 · 沪深300历史验证",
        "latest_date": dates[-1],
        "temp": round(ov_latest_t, 1) if ov_latest_t is not None else None,
        "coverage": round(float(ov_cov[-1] * 100.0), 0),
        "dims": {k: (round(float(ov_dims[k][-1]), 1) if np.isfinite(ov_dims[k][-1]) else None) for k in ["V", "P", "Q", "B", "L"]},
        "kc": int(ov_res["kc"][-1]),
        "kh": int(ov_res["kh"][-1]),
        "cold_groups": ov_res["cold_groups_last"],
        "hot_groups": ov_res["hot_groups_last"],
        "state": ov_stab["current_state"],
        "is_falling": ov_stab["current_F"],
        "price_stable": ov_stab["current_G"],
        "breadth_improve": ov_stab["current_J"],
        "last_confirm_date": ov_stab["last_confirm_date"],
        "verdict": ov_verdict,
        "backtest": ov_bt,
        "history": ov_history,
        "breadth_snapshot": {
            "up_count": int(up_cnt[-1]) if np.isfinite(up_cnt[-1]) else None,
            "down_count": int(down_cnt[-1]) if np.isfinite(down_cnt[-1]) else None,
            "above_ma20_pct": round(float(b20_raw[-1]), 1) if np.isfinite(b20_raw[-1]) else None,
            "above_ma60_pct": round(float(b60_raw[-1]), 1) if np.isfinite(b60_raw[-1]) else None,
            "limit_up": int(lu_cnt[-1]) if np.isfinite(lu_cnt[-1]) else None,
            "limit_down": int(ld_cnt[-1]) if np.isfinite(ld_cnt[-1]) else None,
            "cn10y_pct": round(float(y10_ffill[-1] * 100.0), 2) if np.isfinite(y10_ffill[-1]) else None,
            "breadth_days_available": int(np.sum(np.isfinite(b60_raw))),
        },
    }

    # 计算大盘与 6 大宽基跨周期胜率与盈亏比（v2.0）
    regime_arr = compute_regime_series(hs300_closes)
    index_payoff_items.append(
        {"key": "__overview__", "opens": hs300_opens, "closes": hs300_closes, "pb": hs300_pb, "dims": ov_dims}
    )
    idx_payoff_res = evaluate_family_payoff(index_payoff_items, hs300_closes, regime_arr, is_overview_included=True)
    market_overview["payoff"] = idx_payoff_res["__overview__"]
    for c_code in all_codes:
        indices_results[c_code]["payoff"] = idx_payoff_res[c_code]

    # 清理临时字段
    for item in indices_results.values():
        item.pop("_raw_dims", None)

    # 6. 计算 31 个申万一级行业
    sw_codes = sw_cls_df["index_code"].tolist()
    sw_names = dict(zip(sw_cls_df["index_code"], sw_cls_df["industry_name"]))
    sw_df_valid = sw_df[sw_df["ts_code"].isin(sw_codes)].copy()

    # 预计算全行业当日总成交额和总流通市值（仅在完整一级行业集合日有效）
    amt_piv = sw_df_valid.pivot(index="trade_date", columns="ts_code", values="amount").reindex(date_index)
    fmv_piv = sw_df_valid.pivot(index="trade_date", columns="ts_code", values="float_mv").reindex(date_index)
    amt_valid_cnt = amt_piv.notna().sum(axis=1)
    fmv_valid_cnt = fmv_piv.notna().sum(axis=1)
    # SW2021 完整集合为 31 个行业（2021 前部分老口径可能 28 个，要求 >= 28 且无大面积缺失）
    tot_sw_amt = amt_piv.sum(axis=1).where(amt_valid_cnt >= 28, np.nan).to_numpy(dtype=np.float64)
    tot_sw_fmv = fmv_piv.sum(axis=1).where(fmv_valid_cnt >= 28, np.nan).to_numpy(dtype=np.float64)

    sectors_list: list[dict[str, Any]] = []
    sector_payoff_items: list[dict[str, Any]] = []
    for code in sw_codes:
        name = sw_names[code]
        sdf = sw_df_valid.loc[sw_df_valid["ts_code"] == code].set_index("trade_date").reindex(date_index)
        opens = sdf["open"].to_numpy(dtype=np.float64)
        highs = sdf["high"].to_numpy(dtype=np.float64)
        lows = sdf["low"].to_numpy(dtype=np.float64)
        closes = sdf["close"].to_numpy(dtype=np.float64)
        pct_chg = sdf["pct_change"].to_numpy(dtype=np.float64)
        pe = sdf["pe"].to_numpy(dtype=np.float64)
        pb = sdf["pb"].to_numpy(dtype=np.float64)
        amt = sdf["amount"].to_numpy(dtype=np.float64)
        fmv = sdf["float_mv"].to_numpy(dtype=np.float64)

        # V: 行业估值（按强周期/金融地产/常规区分权重）
        pe_s = rolling_pct(safe_log_pos(pe), 1260, 504)
        pb_s = rolling_pct(safe_log_pos(pb), 1260, 504)
        if name in CYCLICAL_INDUSTRIES:
            dim_V = combine_subscores([(pe_s, 0.15), (pb_s, 0.85)], required_indices=[1])
        elif name in FINANCIAL_PROP_INDUSTRIES:
            dim_V = combine_subscores([(pe_s, 0.20), (pb_s, 0.80)], required_indices=[1])
        else:
            dim_V = combine_subscores([(pe_s, 0.50), (pb_s, 0.50)])

        # P: 绝对周线位置 + 60 日相对沪深300强弱
        p_abs = build_weekly_position_score(dates, closes)
        rel60 = np.full(n, np.nan, dtype=np.float64)
        for t in range(60, n):
            if (
                np.isfinite(closes[t]) and np.isfinite(closes[t - 60])
                and np.isfinite(hs300_closes[t]) and np.isfinite(hs300_closes[t - 60])
                and closes[t] > 0 and closes[t - 60] > 0
                and hs300_closes[t] > 0 and hs300_closes[t - 60] > 0
            ):
                rel60[t] = math.log(closes[t] / closes[t - 60]) - math.log(hs300_closes[t] / hs300_closes[t - 60])
        p_rel = rolling_pct(rel60, 756, 252)
        dim_P = combine_subscores([(p_abs, 0.65), (p_rel, 0.35)])

        # Q: 行业成交拥挤度（成交额占比 + 单位流通市值成交占比）
        u_i = np.where(np.isfinite(amt) & np.isfinite(tot_sw_amt) & (tot_sw_amt > 0), amt / tot_sw_amt, np.nan)
        m_i = np.where(np.isfinite(fmv) & np.isfinite(tot_sw_fmv) & (tot_sw_fmv > 0), fmv / tot_sw_fmv, np.nan)
        um_ratio = np.where(np.isfinite(u_i) & np.isfinite(m_i) & (m_i > 0), u_i / m_i, np.nan)
        q1 = rolling_pct(rolling_mean_strict(u_i, 20), 756, 252)
        q2 = rolling_pct(rolling_mean_strict(um_ratio, 20), 756, 252)
        dim_Q = combine_subscores([(q1, 0.65), (q2, 0.35)])

        dims = {"V": dim_V, "P": dim_P, "Q": dim_Q, "B": dim_B_shared, "L": dim_L_shared}
        temp, m_cnt, cov = compute_weighted_temp(dims, SW_WEIGHTS)
        res = compute_resonance_series(dims, is_sector=True)
        stab = run_stabilization_state_machine(
            dates, closes, temp, m_cnt, cov, dims, res, b20_raw, hs300_closes=hs300_closes, is_sector=True
        )
        bt = build_backtest_summary(closes, temp, res, stab)

        latest_t = float(temp[-1]) if np.isfinite(temp[-1]) else None
        verdict = translate_human_verdict(
            latest_t, int(res["kc"][-1]), int(res["kh"][-1]),
            stab["current_state"], stab["current_F"], stab["last_confirm_date"], dates[-1],
        )
        diag = compute_momentum_and_diagnosis(
            closes, temp, dims, stab["current_F"], stab["current_G"], hs300_closes, is_sector=True
        )
        levels = compute_support_resistance(closes, highs, lows, amt)
        ign = detect_low_ignition(dates, opens, closes, highs, lows, pct_chg, amt, temp, is_index=False)
        q_last = float(dims["Q"][-1]) if np.isfinite(dims["Q"][-1]) else None
        rtag = classify_radar_tag(latest_t, q_last, ign["is_ignited"], levels["near_support"])

        tail_s = min(750, n)
        history = [
            {
                "date": dates[i],
                "close": round(float(closes[i]), 2) if np.isfinite(closes[i]) else None,
                "pct": round(float(pct_chg[i]), 2) if np.isfinite(pct_chg[i]) else None,
                "temp": round(float(temp[i]), 1) if np.isfinite(temp[i]) else None,
                "ign": bool(ign["daily_flags"][i]),
            }
            for i in range(n - tail_s, n)
        ]

        sectors_list.append(
            {
                "ts_code": code,
                "name": name,
                "group": "强周期" if name in CYCLICAL_INDUSTRIES else ("金融地产" if name in FINANCIAL_PROP_INDUSTRIES else "常规行业"),
                "close": round(float(closes[-1]), 2) if np.isfinite(closes[-1]) else None,
                "pct_chg": round(float(pct_chg[-1]), 2) if np.isfinite(pct_chg[-1]) else None,
                "pe": round(float(pe[-1]), 2) if np.isfinite(pe[-1]) else None,
                "pb": round(float(pb[-1]), 2) if np.isfinite(pb[-1]) else None,
                "amount_share_pct": round(float(u_i[-1] * 100.0), 2) if np.isfinite(u_i[-1]) else None,
                "temp": round(latest_t, 1) if latest_t is not None else None,
                "dims": {k: (round(float(dims[k][-1]), 1) if np.isfinite(dims[k][-1]) else None) for k in ["V", "P", "Q", "B", "L"]},
                "kc": int(res["kc"][-1]),
                "kh": int(res["kh"][-1]),
                "state": stab["current_state"],
                "is_falling": stab["current_F"],
                "price_stable": stab["current_G"],
                "last_confirm_date": stab["last_confirm_date"],
                "verdict": verdict,
                "diag": diag,
                "levels": levels,
                "ignition": {"is_ignited": ign["is_ignited"], "detail": ign["detail"], "date": ign["date"]},
                "radar_tag": rtag,
                "etf": get_etf_info(name),
                "backtest": bt,
                "history": history,
            }
        )
        sector_payoff_items.append(
            {
                "key": code,
                "ts_code": code,
                "name": name,
                "etf": get_etf_info(name),
                "opens": opens,
                "highs": highs,
                "lows": lows,
                "closes": closes,
                "pb": pb,
                "dims": dims,
                "temp": temp,
                "kc": res["kc"],
                "kh": res["kh"],
                "amounts": amt,
            }
        )

    # 计算 31 个申万一级行业的跨周期胜率与盈亏比（v2.0）
    sec_payoff_res = evaluate_family_payoff(sector_payoff_items, hs300_closes, regime_arr, is_overview_included=False)
    for sec in sectors_list:
        sec["payoff"] = sec_payoff_res[sec["ts_code"]]

    sectors_list.sort(key=lambda x: (x["temp"] if x["temp"] is not None else 999))

    # 构建横截面“当前盈亏比最合适板块 / 宽基 Top 榜”（主周期固定 60 交易日）
    def _rr_key(obj: dict[str, Any]) -> float:
        p60 = (obj.get("payoff") or {}).get("60") or {}
        score = p60.get("rr_score")
        return float(score) if score is not None else -1.0

    idx_ranked = sorted([indices_results[c[0]] for c in CORE_INDICES], key=_rr_key, reverse=True)
    # 行业推荐剔除过热拥挤或总温度 >= 60 的板块
    eligible_sectors = [
        s for s in sectors_list
        if (s.get("diag") or {}).get("action_bucket") != "overheated"
        and (s.get("temp") is not None and s["temp"] < 60.0)
        and _rr_key(s) > 0
    ]
    sec_ranked = sorted(eligible_sectors, key=_rr_key, reverse=True)

    best_idx = idx_ranked[0] if idx_ranked else None
    best_sec = sec_ranked[0] if sec_ranked else None
    warming_cnt = sum(1 for s in sec_ranked[:6] if (s.get("diag") or {}).get("action_bucket") == "warming_cold")

    summary_parts = []
    if best_idx:
        p60 = best_idx["payoff"]["60"]
        summary_parts.append(
            f"宽基里当前性价比最高的是【{best_idx['name']}】（对应 {best_idx['etf']['code']}，盈亏比 {p60['payoff_ratio']}:1，参考胜率 {p60['win_low']:.0f}%~{p60['win_high']:.0f}%）"
        )
    if best_sec:
        p60 = best_sec["payoff"]["60"]
        etf_txt = f"对应 {best_sec['etf']['name']}({best_sec['etf']['code']})" if best_sec["etf"]["code"] else "暂无纯行业ETF"
        summary_parts.append(
            f"行业里盈亏比最突出的是【{best_sec['name']}】（{etf_txt}，盈亏比 {p60['payoff_ratio']}:1，参考胜率 {p60['win_low']:.0f}%~{p60['win_high']:.0f}%）"
        )
    if warming_cnt == 0:
        summary_parts.append("提示：当前排名前列的板块大多还在磨底期，胜率与赔率偏左侧，适合小仓位分批定投，不建议一把梭哈。")

    recommendations = {
        "horizon": "60",
        "headline": "；".join(summary_parts),
        "warming_count_top6": warming_cnt,
        "best_indices": [
            {
                "ts_code": x["ts_code"],
                "name": x["name"],
                "style": x["style"],
                "temp": x["temp"],
                "etf": x["etf"],
                "payoff_60": x["payoff"]["60"],
                "diag": x["diag"],
                "verdict": x["verdict"],
            }
            for x in idx_ranked
        ],
        "best_sectors": [
            {
                "ts_code": x["ts_code"],
                "name": x["name"],
                "group": x["group"],
                "temp": x["temp"],
                "etf": x["etf"],
                "payoff_60": x["payoff"]["60"],
                "diag": x["diag"],
                "verdict": x["verdict"],
            }
            for x in sec_ranked[:8]
        ],
    }

    # 构建周维度交易操作指南（纯交易者视角）
    weekly_playbook = build_weekly_playbook(
        dates=dates,
        overview_raw={
            "closes": hs300_closes,
            "temp": ov_temp,
            "dims": ov_dims,
            "kc": ov_res["kc"],
            "kh": ov_res["kh"],
        },
        indices_raw=[x for x in index_payoff_items if x["key"] != "__overview__"],
        sectors_raw=sector_payoff_items,
    )

    # 汇总顶部 4 格副驾驶雷达（低位放量点火 / 贴近支撑 / 过热拥挤红灯）
    hs300_obj = indices_results["000300.SH"]
    market_overview["levels"] = hs300_obj["levels"]
    market_overview["ignition"] = hs300_obj["ignition"]
    market_overview["close"] = hs300_obj["close"]
    market_overview["pct_chg"] = hs300_obj["pct_chg"]

    idx_list_ordered = [indices_results[c[0]] for c in CORE_INDICES]
    radar_summary = {
        "ignited": [
            {"ts_code": x["ts_code"], "name": x["name"], "kind": "宽基", "temp": x["temp"], "detail": x["ignition"]["detail"]}
            for x in idx_list_ordered if x["radar_tag"]["key"] == "ignite"
        ] + [
            {"ts_code": x["ts_code"], "name": x["name"], "kind": "行业", "temp": x["temp"], "detail": x["ignition"]["detail"]}
            for x in sectors_list if x["radar_tag"]["key"] == "ignite"
        ],
        "hot_warnings": [
            {"ts_code": x["ts_code"], "name": x["name"], "temp": x["temp"], "q": x["dims"]["Q"], "brief": x["radar_tag"]["brief"]}
            for x in sectors_list if x["radar_tag"]["key"] == "hot"
        ],
        "near_support": [
            {"ts_code": x["ts_code"], "name": x["name"], "temp": x["temp"], "dist_support_pct": x["levels"]["dist_support_pct"]}
            for x in sectors_list if x["radar_tag"]["key"] == "support"
        ],
    }

    # 构建周度冻结雷达视图（按已完成交易周冻结，一整周结论保持稳定）
    weekly_view = build_weekly_radar_view(
        dates=dates,
        overview_raw={
            "opens": hs300_opens,
            "highs": hs300_highs,
            "lows": hs300_lows,
            "closes": hs300_closes,
            "amounts": hs300_amounts,
            "temp": ov_temp,
            "dims": ov_dims,
        },
        indices_raw=[x for x in index_payoff_items if x["key"] != "__overview__"],
        sectors_raw=sector_payoff_items,
    )

    # ------------------------------------------------------------------
    # v3 个人交易模式增强（6 项直接市场指标 + 0~100% 仓位参考 + MA5/MA13/MACD + 四角色板块）
    # ------------------------------------------------------------------
    def _strip_private(d_obj: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d_obj.items() if not k.startswith("_")}

    def _enrich_view(view_obj: dict[str, Any], eval_idx: int, is_weekly: bool) -> None:
        six_m = compute_six_direct_metrics(breadth_df, dates, eval_idx)
        hs_tech_full = compute_tech_discipline(dates, hs300_closes, eval_idx)
        hs_tech = _strip_private(hs_tech_full)

        idx_raw_map = {x["ts_code"]: x for x in index_payoff_items if x["key"] != "__overview__"}
        date_to_pos = {d: i for i, d in enumerate(dates)}

        def _attach_trade_zone(
            item: dict[str, Any], raw: dict[str, Any], m5_arr: np.ndarray, m13_arr: np.ndarray, tech_clean: dict[str, Any]
        ) -> None:
            tz = compute_trade_zones(dates, raw["closes"], raw["temp"], raw["dims"]["Q"], m5_arr, ma13=m13_arr)
            item["trade_zone"] = summarize_trade_zone_at(
                tz,
                raw["closes"],
                raw["temp"],
                raw["dims"]["Q"],
                tech_clean["above_ma5"],
                tech_clean["ma5_gt_ma13"],
                eval_idx,
                near_resist_pct=(item.get("levels") or {}).get("dist_resist_pct"),
            )
            bl, bu, mid, sl, su, sigs = tz["buy_lower"], tz["buy_upper"], tz["ma120"], tz["sell_lower"], tz["sell_upper"], tz["signals"]

            # 计算真实交易周起始下标，避免节假日短周向前回溯借到上一周信号
            prev_pos = -1
            for pt in item["history"]:
                pos = date_to_pos.get(pt["date"])
                if pos is not None:
                    pt["bl"] = round(float(bl[pos]), 2) if np.isfinite(bl[pos]) else None
                    pt["bu"] = round(float(bu[pos]), 2) if np.isfinite(bu[pos]) else None
                    pt["mid"] = round(float(mid[pos]), 2) if np.isfinite(mid[pos]) else None
                    pt["sl"] = round(float(sl[pos]), 2) if np.isfinite(sl[pos]) else None
                    pt["su"] = round(float(su[pos]), 2) if np.isfinite(su[pos]) else None
                    if is_weekly:
                        w_s = (prev_pos + 1) if prev_pos >= 0 else max(0, pos - 4)
                        seg = sigs[w_s : pos + 1]
                        # 取该周内最后一次触发的信号（并记录原始触发日）
                        picked_sig = ""
                        picked_date = ""
                        for k_off in range(len(seg) - 1, -1, -1):
                            if seg[k_off]:
                                picked_sig = seg[k_off]
                                picked_date = dates[w_s + k_off]
                                break
                        pt["sig"] = picked_sig
                        if picked_date:
                            pt["sig_date"] = picked_date
                    else:
                        pt["sig"] = sigs[pos]
                    prev_pos = pos

        for idx_item in view_obj["indices"]:
            raw = idx_raw_map[idx_item["ts_code"]]
            t_full = compute_tech_discipline(dates, raw["closes"], eval_idx)
            t_clean = _strip_private(t_full)
            idx_item["tech"] = t_clean
            m5, m13, m60 = t_full["_ma5_arr"], t_full["_ma13_arr"], t_full["_ma60_arr"]
            # 补充直观可解释的客观指标（PE/PB、近1年区间位置、距MA60偏离、近20日涨跌）
            c_arr = raw["closes"]
            pe_arr = raw.get("pe_ttm")
            pb_arr = raw.get("pb")
            if pe_arr is not None and np.isfinite(pe_arr[eval_idx]):
                idx_item["pe_ttm"] = round(float(pe_arr[eval_idx]), 2)
            if pb_arr is not None and np.isfinite(pb_arr[eval_idx]):
                idx_item["pb"] = round(float(pb_arr[eval_idx]), 2)
            win_1y = c_arr[max(0, eval_idx - 249) : eval_idx + 1]
            win_1y = win_1y[np.isfinite(win_1y)]
            if len(win_1y) >= 10 and np.isfinite(c_arr[eval_idx]) and np.max(win_1y) > np.min(win_1y):
                idx_item["pos_1y_pct"] = round(float((c_arr[eval_idx] - np.min(win_1y)) / (np.max(win_1y) - np.min(win_1y)) * 100.0), 0)
            else:
                idx_item["pos_1y_pct"] = None
            idx_item["dev_ma60_pct"] = (
                round(float((c_arr[eval_idx] / m60[eval_idx] - 1.0) * 100.0), 1)
                if np.isfinite(c_arr[eval_idx]) and np.isfinite(m60[eval_idx]) and m60[eval_idx] > 0
                else None
            )
            idx_item["ret_20d"] = (
                round(float((c_arr[eval_idx] / c_arr[eval_idx - 20] - 1.0) * 100.0), 1)
                if eval_idx >= 20 and np.isfinite(c_arr[eval_idx]) and np.isfinite(c_arr[eval_idx - 20]) and c_arr[eval_idx - 20] > 0
                else None
            )
            for pt in idx_item["history"]:
                pos = date_to_pos.get(pt["date"])
                if pos is not None:
                    pt["ma5"] = round(float(m5[pos]), 2) if np.isfinite(m5[pos]) else None
                    pt["ma13"] = round(float(m13[pos]), 2) if np.isfinite(m13[pos]) else None
                    pt["ma60"] = round(float(m60[pos]), 2) if np.isfinite(m60[pos]) else None
            _attach_trade_zone(idx_item, raw, m5, m13, t_clean)

        # 为 31 行业补充技术纪律、四角色分类与动态建仓/减仓区
        sec_raw_map = {x["ts_code"]: x for x in sector_payoff_items}
        for sec_item in view_obj["sectors"]:
            raw = sec_raw_map[sec_item["ts_code"]]
            t_full = compute_tech_discipline(dates, raw["closes"], eval_idx)
            t_clean = _strip_private(t_full)
            sec_item["tech"] = t_clean
            sec_item["role"] = score_and_classify_sector(
                name=sec_item["name"],
                closes=raw["closes"],
                amounts=raw["amounts"],
                hs300_closes=hs300_closes,
                temp=sec_item["temp"],
                q_val=sec_item["dims"].get("Q"),
                tech=t_clean,
                levels=sec_item["levels"],
                is_ignited=bool(sec_item["ignition"]["is_ignited"]),
                eval_idx=eval_idx,
            )
            m5, m13, m60 = t_full["_ma5_arr"], t_full["_ma13_arr"], t_full["_ma60_arr"]
            for pt in sec_item["history"]:
                pos = date_to_pos.get(pt["date"])
                if pos is not None:
                    pt["ma5"] = round(float(m5[pos]), 2) if np.isfinite(m5[pos]) else None
                    pt["ma13"] = round(float(m13[pos]), 2) if np.isfinite(m13[pos]) else None
                    pt["ma60"] = round(float(m60[pos]), 2) if np.isfinite(m60[pos]) else None
            _attach_trade_zone(sec_item, raw, m5, m13, t_clean)

        ign_cnt = len(view_obj["radar_summary"].get("ignited") or [])
        pos_plan = compute_position_plan(
            temp=view_obj["overview"]["temp"],
            six_metrics=six_m,
            hs300_tech=hs_tech,
            hs300_levels=view_obj["overview"]["levels"],
            ignited_count=ign_cnt,
            is_weekly=is_weekly,
        )

        # 收敛重点板块 TOP 8（优先排主线、趋势修复、强势轮动，排除暂且回避）
        role_prio = {"mainline": 0, "repair": 1, "rotation": 2, "watch": 3, "avoid": 4}
        candidates = [s for s in view_obj["sectors"] if s["role"]["role_key"] in ("mainline", "repair", "rotation")]
        candidates.sort(key=lambda s: (role_prio.get(s["role"]["role_key"], 9), -s["role"]["score"]))
        avoid_list = [s for s in view_obj["sectors"] if s["role"]["role_key"] == "avoid"]
        avoid_list.sort(key=lambda s: -(s["temp"] or 0))
        focus_list = [s for s in view_obj["sectors"] if s["name"] in USER_FOCUS_SECTORS]

        # 交易区间汇总（严格区分：真在建仓带 / 深度超跌试错 / 等确认 / 减仓区）
        zone_summary = {
            "buy_ready": [
                {"ts_code": s["ts_code"], "name": s["name"], "temp": s["temp"], "score": s["role"]["score"]}
                for s in view_obj["sectors"] if s["trade_zone"]["zone_key"] == "buy_ready"
            ],
            "oversold_try": [
                {"ts_code": s["ts_code"], "name": s["name"], "temp": s["temp"], "score": s["role"]["score"]}
                for s in view_obj["sectors"] if s["trade_zone"]["zone_key"] == "oversold_try"
            ],
            "buy_wait": [
                {"ts_code": s["ts_code"], "name": s["name"], "temp": s["temp"], "score": s["role"]["score"]}
                for s in view_obj["sectors"] if s["trade_zone"]["zone_key"] == "buy_wait"
            ],
            "sell": [
                {"ts_code": s["ts_code"], "name": s["name"], "temp": s["temp"], "q": s["dims"].get("Q")}
                for s in view_obj["sectors"] if s["trade_zone"]["zone_key"] == "sell"
            ],
        }

        view_obj["six_metrics"] = six_m
        view_obj["position_plan"] = pos_plan
        view_obj["hs300_tech"] = hs_tech
        view_obj["zone_summary"] = zone_summary
        view_obj["top_sectors"] = [
            {
                "ts_code": s["ts_code"],
                "name": s["name"],
                "etf": s["etf"],
                "temp": s["temp"],
                "temp_chg": s.get("temp_chg"),
                "pct_chg": s.get("pct_chg"),
                "q": s["dims"].get("Q"),
                "levels": s["levels"],
                "tech": s["tech"],
                "role": s["role"],
                "trade_zone": s["trade_zone"],
                "ignition": s["ignition"],
            }
            for s in candidates[:8]
        ]
        view_obj["avoid_sectors"] = [
            {
                "ts_code": s["ts_code"],
                "name": s["name"],
                "etf": s["etf"],
                "temp": s["temp"],
                "q": s["dims"].get("Q"),
                "tech": s["tech"],
                "role": s["role"],
                "trade_zone": s["trade_zone"],
            }
            for s in avoid_list[:6]
        ]
        view_obj["focus_sectors"] = [
            {
                "ts_code": s["ts_code"],
                "name": s["name"],
                "etf": s["etf"],
                "temp": s["temp"],
                "temp_chg": s.get("temp_chg"),
                "pct_chg": s.get("pct_chg"),
                "q": s["dims"].get("Q"),
                "levels": s["levels"],
                "tech": s["tech"],
                "role": s["role"],
                "trade_zone": s["trade_zone"],
                "ignition": s["ignition"],
            }
            for s in focus_list
        ]

    # 对周度冻结视图和日度最新视图分别执行 v3 增强
    w_eval_idx = dates.index(weekly_view["freeze_date"])
    _enrich_view(weekly_view, w_eval_idx, is_weekly=True)

    daily_view_wrapper = {
        "overview": market_overview,
        "radar_summary": radar_summary,
        "indices": idx_list_ordered,
        "sectors": sectors_list,
    }
    _enrich_view(daily_view_wrapper, n - 1, is_weekly=False)

    # ------------------------------------------------------------------
    # 新增：1) 全市场指标日频折线历史 + 6 大宽基基准线（供顶部多指标对比图）
    #      2) 31 行业坐标时间轴帧（近 120 日日频 + 近 104 周周频，供拖动看板块移动轨迹）
    # ------------------------------------------------------------------
    def _build_metrics_history() -> dict[str, Any]:
        date_index = pd.Index(dates, name="trade_date")
        bdf = breadth_df.set_index("trade_date").reindex(date_index)
        ma30_s = bdf["above_ma30_pct"].to_numpy(dtype=np.float64) if "above_ma30_pct" in bdf.columns else np.full(n, np.nan)
        low20_s = bdf["low20_pct"].to_numpy(dtype=np.float64) if "low20_pct" in bdf.columns else np.full(n, np.nan)
        top5_s = bdf["top5_amount_pct"].to_numpy(dtype=np.float64) if "top5_amount_pct" in bdf.columns else np.full(n, np.nan)
        up_amt_s = bdf["up_amount_pct"].to_numpy(dtype=np.float64) if "up_amount_pct" in bdf.columns else np.full(n, np.nan)
        ma60_s = bdf["above_ma60_pct"].to_numpy(dtype=np.float64) if "above_ma60_pct" in bdf.columns else np.full(n, np.nan)
        tot_amt_s = bdf["total_amount"].to_numpy(dtype=np.float64)
        lu_s = bdf["limit_up_count"].to_numpy(dtype=np.float64)
        ld_s = bdf["limit_down_count"].to_numpy(dtype=np.float64)

        ma20_amt = pd.Series(tot_amt_s).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float64)
        act_s = np.where(np.isfinite(tot_amt_s) & np.isfinite(ma20_amt) & (ma20_amt > 0), tot_amt_s / ma20_amt * 100.0, np.nan)
        lim_tot = lu_s + ld_s
        lim_s = np.full(n, np.nan, dtype=np.float64)
        lim_ok = np.isfinite(lu_s) & np.isfinite(ld_s) & (lim_tot > 0)
        lim_s[lim_ok] = lu_s[lim_ok] / lim_tot[lim_ok] * 100.0
        amt_yi_s = np.where(np.isfinite(tot_amt_s), tot_amt_s / 1e5, np.nan)  # 千元 -> 亿元

        # 截取近 260 个交易日（约 1 年，与 6 项核心指标覆盖一致）
        start_i = max(0, n - 260)
        def _pack_arr(a: np.ndarray, nd: int = 1) -> list[float | None]:
            return [round(float(a[i]), nd) if np.isfinite(a[i]) else None for i in range(start_i, n)]

        idx_raw_map = {x["ts_code"]: x for x in index_payoff_items if x["key"] != "__overview__"}
        benchmarks = {}
        for c_code, c_name, _ in CORE_INDICES:
            raw = idx_raw_map[c_code]
            benchmarks[c_code] = {
                "name": c_name,
                "closes": _pack_arr(raw["closes"], 2),
            }

        return {
            "dates": dates[start_i:n],
            "ma30_pct": _pack_arr(ma30_s, 1),
            "low20_pct": _pack_arr(low20_s, 1),
            "activity": _pack_arr(act_s, 1),
            "up_amount_pct": _pack_arr(up_amt_s, 1),
            "top5_crowding": _pack_arr(top5_s, 1),
            "limit_strength": _pack_arr(lim_s, 1),
            "above_ma60_pct": _pack_arr(ma60_s, 1),
            "total_amount_yi": _pack_arr(amt_yi_s, 0),
            "benchmarks": benchmarks,
        }

    def _build_sector_motion() -> dict[str, Any]:
        # 固定 31 行业顺序
        sec_meta = [
            {
                "ts_code": x["ts_code"],
                "name": x["name"],
                "group": "强周期" if x["name"] in CYCLICAL_INDUSTRIES else ("金融地产" if x["name"] in FINANCIAL_PROP_INDUSTRIES else "常规行业"),
            }
            for x in sector_payoff_items
        ]

        def _frame_at(pos: int, prev_pos: int) -> list[list[float | None]]:
            pts = []
            for x in sector_payoff_items:
                v_val = x["dims"]["V"][pos]
                p_val = x["dims"]["P"][pos]
                q_val = x["dims"]["Q"][pos]
                if np.isfinite(v_val) and np.isfinite(p_val):
                    xv = round(float(0.55 * v_val + 0.45 * p_val), 1)
                elif np.isfinite(v_val):
                    xv = round(float(v_val), 1)
                else:
                    xv = None
                yv = round(float(q_val), 1) if np.isfinite(q_val) else None
                c_now = x["closes"][pos]
                c_prev = x["closes"][prev_pos] if prev_pos >= 0 else np.nan
                chg = (
                    round(float((c_now / c_prev - 1.0) * 100.0), 1)
                    if np.isfinite(c_now) and np.isfinite(c_prev) and c_prev > 0
                    else None
                )
                cl = round(float(c_now), 1) if np.isfinite(c_now) else None
                pts.append([xv, yv, chg, cl])
            return pts

        # 近 120 交易日日频帧
        d_start = max(5, n - 120)
        daily_dates = [dates[i] for i in range(d_start, n)]
        daily_frames = [_frame_at(i, i - 5) for i in range(d_start, n)]

        # 近 104 周周频帧（每周最后一个交易日）
        iso_weeks = [dt.date(int(d[:4]), int(d[4:6]), int(d[6:8])).isocalendar()[:2] for d in dates]
        w_ends = [i for i in range(n) if i == n - 1 or iso_weeks[i] != iso_weeks[i + 1]]
        w_ends = w_ends[-104:]
        weekly_dates = [dates[i] for i in w_ends]
        weekly_frames = [
            _frame_at(w_ends[k], w_ends[k - 1] if k > 0 else max(0, w_ends[k] - 5))
            for k in range(len(w_ends))
        ]

        return {
            "sectors": sec_meta,
            "daily": {"dates": daily_dates, "frames": daily_frames},
            "weekly": {"dates": weekly_dates, "frames": weekly_frames},
        }

    metrics_history = _build_metrics_history()
    sector_motion = _build_sector_motion()

    elapsed = round(time.time() - t_start, 2)
    return {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "latest_date": dates[-1],
        "total_trade_days": n,
        "compute_seconds": elapsed,
        "dim_labels": DIM_LABELS,
        "sw_dim_labels": SW_DIM_LABELS,
        "user_focus_sectors": USER_FOCUS_SECTORS,
        "overview": market_overview,
        "radar_summary": radar_summary,
        "six_metrics": daily_view_wrapper["six_metrics"],
        "metrics_history": metrics_history,
        "sector_motion": sector_motion,
        "position_plan": daily_view_wrapper["position_plan"],
        "hs300_tech": daily_view_wrapper["hs300_tech"],
        "zone_summary": daily_view_wrapper["zone_summary"],
        "top_sectors": daily_view_wrapper["top_sectors"],
        "avoid_sectors": daily_view_wrapper["avoid_sectors"],
        "focus_sectors": daily_view_wrapper["focus_sectors"],
        "weekly_view": weekly_view,
        "weekly_playbook": weekly_playbook,
        "recommendations": recommendations,
        "indices": idx_list_ordered,
        "sectors": sectors_list,
    }


def print_backtest_report(data: dict[str, Any]) -> None:
    ov = data["overview"]
    print(f"\n{'='*78}")
    print(f"【{ov['name']}】最新交易日: {ov['latest_date']} | 当前温度: {ov['temp']} 分 | 冷票:{ov['kc']} 热票:{ov['kh']}")
    print(f"  人话结论: {ov['verdict']['zone']} — {ov['verdict']['headline']} ({ov['verdict']['action']})")
    print(f"  历史计算耗时: {data['compute_seconds']}s | 样本交易日: {data['total_trade_days']} 天")
    print(f"{'='*78}\n")

    print(">>> 1. 大盘综合温度分桶回测（沪深300，20交易日冷却去重）")
    print(f"{'温度区间':14s} | {'事件数':>5s} | {'20日胜率/中位/回撤':>20s} | {'60日胜率/中位/回撤':>20s} | {'120日胜率/中位/回撤':>21s}")
    print("-" * 92)
    for row in ov["backtest"]["temp_buckets"]:
        cols = []
        for h in ["20", "60", "120"]:
            st = row["horizons"][h]
            if st["n"] == 0:
                cols.append(f"{'-':>20s}")
            else:
                cols.append(f"{st['win_rate']:4.0f}%/{st['median_ret']:+5.1f}%/{st['median_mdd']:+5.1f}%".rjust(20))
        print(f"{row['label']:14s} | {row['events']:5d} | {cols[0]} | {cols[1]} | {cols[2]}")

    print("\n>>> 2. 大盘多维共振分级回测（经验相关性去重后独立票数）")
    print(f"{'共振级别':16s} | {'事件数':>5s} | {'20日胜率/中位/回撤':>20s} | {'60日胜率/中位/回撤':>20s} | {'120日胜率/中位/回撤':>21s}")
    print("-" * 94)
    for row in ov["backtest"]["resonance_groups"]:
        cols = []
        for h in ["20", "60", "120"]:
            st = row["horizons"][h]
            if st["n"] == 0:
                cols.append(f"{'-':>20s}")
            else:
                cols.append(f"{st['win_rate']:4.0f}%/{st['median_ret']:+5.1f}%/{st['median_mdd']:+5.1f}%".rjust(20))
        print(f"{row['label']:16s} | {row['events']:5d} | {cols[0]} | {cols[1]} | {cols[2]}")

    cs = ov["backtest"]["confirm_signal"]
    print(f"\n>>> 3. 极冷后“企稳确认”信号回测（独立事件 {cs['events']} 次）")
    for h in ["20", "60", "120"]:
        st = cs["horizons"][h]
        if st["n"] > 0:
            print(f"  未来 {h:>3s} 交易日 (N={st['n']}): 胜率 {st['win_rate']}% | 中位收益 {st['median_ret']:+.2f}% | 中位最大回撤 {st['median_mdd']:+.2f}%")

    print("\n>>> 4. 31 个申万一级行业汇总检验（按全行业全部独立事件池聚合）")
    # 汇总检查 31 个行业在极冷 vs 极热的平均表现
    for bucket_idx, b_name in [(0, "极冷 (0~20)"), (1, "偏冷 (20~40)"), (2, "适中 (40~60)"), (3, "偏热 (60~80)"), (4, "极热 (80~100)")]:
        w60 = [s["backtest"]["temp_buckets"][bucket_idx]["horizons"]["60"]["win_rate"] for s in data["sectors"] if s["backtest"]["temp_buckets"][bucket_idx]["horizons"]["60"]["n"] >= 2]
        r60 = [s["backtest"]["temp_buckets"][bucket_idx]["horizons"]["60"]["median_ret"] for s in data["sectors"] if s["backtest"]["temp_buckets"][bucket_idx]["horizons"]["60"]["n"] >= 2]
        w120 = [s["backtest"]["temp_buckets"][bucket_idx]["horizons"]["120"]["win_rate"] for s in data["sectors"] if s["backtest"]["temp_buckets"][bucket_idx]["horizons"]["120"]["n"] >= 2]
        r120 = [s["backtest"]["temp_buckets"][bucket_idx]["horizons"]["120"]["median_ret"] for s in data["sectors"] if s["backtest"]["temp_buckets"][bucket_idx]["horizons"]["120"]["n"] >= 2]
        if w60 and w120:
            print(
                f"  {b_name:14s} | 60日平均胜率 {np.mean(w60):5.1f}% (中位收益 {np.median(r60):+5.2f}%) "
                f"| 120日平均胜率 {np.mean(w120):5.1f}% (中位收益 {np.median(r120):+5.2f}%)"
            )

    print("\n>>> 5. 当前最冷 Top 5 行业 vs 最热 Top 5 行业")
    valid_secs = [s for s in data["sectors"] if s["temp"] is not None]
    print("  最冷:", ", ".join(f"{s['name']}({s['temp']}分)" for s in valid_secs[:5]))
    print("  最热:", ", ".join(f"{s['name']}({s['temp']}分)" for s in valid_secs[-5:][::-1]))


def main() -> int:
    parser = argparse.ArgumentParser(description="运行打分与无未来函数历史回测引擎")
    parser.add_argument("--export", default=str(ROOT_DIR / "data" / "snapshot.json"), help="导出快照 JSON 路径")
    parser.add_argument("--backtest", action="store_true", help="打印详细回测检验报告")
    args = parser.parse_args()

    data = load_all_and_compute(DB_PATH)
    out_path = Path(args.export)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(data, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
        encoding="utf-8",
    )
    print(f"已导出最新计算快照至: {out_path}")
    if args.backtest:
        print_backtest_report(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
