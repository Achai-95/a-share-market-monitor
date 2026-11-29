"""
交易副驾驶雷达引擎：
不替交易者下机械买卖命令，只客观提供 3 类肉眼难精准衡量的坐标：
1. 关键技术支撑位与压力位（基于近 1~2 年平台极值、成交额密集带与年线/半年线）
2. 低位放量点火信号（捕捉偏冷区域的放量中大阳线 / 周线放量反包，第一时间接住政策底或资金异动）
3. 过热 / 拥挤风控红灯（温度 >= 70 或成交拥挤度 >= 80）
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import pandas as pd


def compute_support_resistance(
    closes: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    amounts: np.ndarray | None = None,
    lookback: int = 360,
    is_weekly: bool = False,
) -> dict[str, Any]:
    """
    计算客观中长期技术参考支撑位与压力位：
    - is_weekly=True 时，均线与兜底窗口自动使用周频单位（26周半年线 / 52周年线 / 近26周低点 / 近52周高点）
    """
    n = len(closes)
    min_bars = 26 if is_weekly else 60
    if n < min_bars or not np.isfinite(closes[-1]) or closes[-1] <= 0:
        return {
            "support": None,
            "resistance": None,
            "dist_support_pct": None,
            "dist_resist_pct": None,
            "near_support": False,
            "near_resist": False,
            "support_src": "",
            "resist_src": "",
        }

    cur = float(closes[-1])
    s0 = max(0, n - lookback)
    c_win = closes[s0:]
    h_win = highs[s0:] if highs is not None else c_win
    l_win = lows[s0:] if lows is not None else c_win
    a_win = amounts[s0:] if amounts is not None else np.ones_like(c_win)
    m = len(c_win)

    support_cands: list[tuple[float, float, str]] = []
    resist_cands: list[tuple[float, float, str]] = []

    # 1. 局部波段低点 / 高点
    k = 3 if is_weekly else 8
    for i in range(k, m - 2):
        lo_seg = l_win[max(0, i - k) : min(m, i + k + 1)]
        hi_seg = h_win[max(0, i - k) : min(m, i + k + 1)]
        if np.all(np.isfinite(lo_seg)) and l_win[i] <= np.min(lo_seg):
            p = float(l_win[i])
            recency = 0.6 + 0.4 * (i / m)
            if p < cur:
                support_cands.append((p, 1.2 * recency, "前期平台低点"))
        if np.all(np.isfinite(hi_seg)) and h_win[i] >= np.max(hi_seg):
            p = float(h_win[i])
            recency = 0.6 + 0.4 * (i / m)
            if p > cur:
                resist_cands.append((p, 1.2 * recency, "前期平台高点"))

    # 2. 高成交价格带（按成交额加权的直方图峰值，客观表述为高成交价格带）
    valid_mask = np.isfinite(c_win) & np.isfinite(a_win) & (c_win > 0) & (a_win >= 0)
    if np.sum(valid_mask) >= (26 if is_weekly else 60):
        vc = c_win[valid_mask]
        va = a_win[valid_mask]
        p_min, p_max = float(np.min(vc)), float(np.max(vc))
        if p_max > p_min * 1.03:
            bins = 24
            hist_w, edges = np.histogram(vc, bins=bins, range=(p_min, p_max), weights=va)
            mean_w = float(np.mean(hist_w)) if len(hist_w) else 0.0
            for b in range(bins):
                if hist_w[b] >= mean_w * 1.25:
                    mid_p = 0.5 * (edges[b] + edges[b + 1])
                    strength = min(2.0, float(hist_w[b] / (mean_w + 1e-9)))
                    if mid_p < cur:
                        support_cands.append((mid_p, 1.1 * strength, "高成交价格带"))
                    elif mid_p > cur:
                        resist_cands.append((mid_p, 1.1 * strength, "高成交价格带"))

    # 3. 半年线与年线（严格区分周频与日频单位）
    ma_pairs = [(26, "26周线(半年)"), (52, "52周线(年线)")] if is_weekly else [(120, "半年线(MA120)"), (250, "年线(MA250)")]
    for win_len, lbl in ma_pairs:
        if n >= win_len:
            seg = closes[-win_len:]
            if np.all(np.isfinite(seg)):
                ma_p = float(np.mean(seg))
                if ma_p < cur:
                    support_cands.append((ma_p, 1.0, lbl))
                elif ma_p > cur:
                    resist_cands.append((ma_p, 1.0, lbl))

    def pick_level(
        cands: list[tuple[float, float, str]], is_support: bool
    ) -> tuple[float | None, str]:
        min_gap = 0.010
        max_gap = 0.18 if is_support else 0.22
        scored = []
        for p, w, lbl in cands:
            gap = (cur - p) / cur if is_support else (p - cur) / cur
            if min_gap <= gap <= max_gap:
                final_s = w / (0.04 + gap)
                scored.append((final_s, p, lbl))
        if scored:
            scored.sort(key=lambda x: x[0], reverse=True)
            best_p = scored[0][1]
            best_lbl = scored[0][2]
            cluster = [p for _, p, _ in scored if abs(p - best_p) / best_p <= 0.015]
            return float(np.mean(cluster)), best_lbl

        fallback_sup = 26 if is_weekly else 120
        fallback_res = 52 if is_weekly else 250
        if is_support:
            sub = l_win[-min(fallback_sup, m) :]
            sub = sub[np.isfinite(sub)]
            if len(sub) > 0:
                lp = float(np.min(sub))
                if lp < cur:
                    return lp, "近26周低点" if is_weekly else "近半年低点"
        else:
            sub = h_win[-min(fallback_res, m) :]
            sub = sub[np.isfinite(sub)]
            if len(sub) > 0:
                hp = float(np.max(sub))
                if hp > cur:
                    return hp, "近52周高点" if is_weekly else "近一年高点"
        return None, ""

    sup, sup_src = pick_level(support_cands, is_support=True)
    res, res_src = pick_level(resist_cands, is_support=False)

    dist_sup = round((sup / cur - 1.0) * 100.0, 1) if sup else None  # 负数，如 -3.5%
    dist_res = round((res / cur - 1.0) * 100.0, 1) if res else None  # 正数，如 +5.2%

    return {
        "support": round(sup, 2) if sup else None,
        "resistance": round(res, 2) if res else None,
        "dist_support_pct": dist_sup,
        "dist_resist_pct": dist_res,
        "near_support": bool(dist_sup is not None and dist_sup >= -4.8),
        "near_resist": bool(dist_res is not None and dist_res <= 4.5),
        "support_src": sup_src,
        "resist_src": res_src,
    }


def detect_low_ignition(
    dates: list[str],
    opens: np.ndarray,
    closes: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    pct_chg: np.ndarray,
    amounts: np.ndarray,
    temp: np.ndarray,
    is_index: bool = False,
) -> dict[str, Any]:
    """
    捕捉“低位放量点火”右侧异动（解决纯均线滞后、踏空政策底大阳线的问题）：
    1. 日线点火（近 3 个交易日内）：
       - 温度 <= 45（或前 5 日曾 <= 38）
       - 当日涨幅 >= 1.5%（宽基）/ 2.0%（行业），成交额 >= 1.25 * 20日均额，且实体阳线收在当日上半区
    2. 周线放量中阳 / 反包（本周）：
       - 处于偏冷区（本周或上周温度 <= 42）
       - 本周涨幅 >= 1.8%（宽基）/ 2.2%（行业），且本周日均成交额 >= 1.12 * 前4周日均成交额
    同时返回近 750 交易日的点火标记数组，方便在价格图上打点！
    """
    n = len(dates)
    ma20_amt = pd.Series(amounts, dtype=np.float64).rolling(20, min_periods=15).mean().to_numpy(dtype=np.float64)
    pct_th = 1.5 if is_index else 2.0

    daily_ign_flags = np.zeros(n, dtype=bool)
    last_ign_detail = None
    last_ign_date = None

    for i in range(20, n):
        t_val = temp[i]
        t_recent_low = np.nanmin(temp[max(0, i - 5) : i + 1]) if np.any(np.isfinite(temp[max(0, i - 5) : i + 1])) else math.nan
        if not (np.isfinite(t_recent_low) and t_recent_low <= 42.0):
            continue
        p = pct_chg[i]
        a = amounts[i]
        am = ma20_amt[i - 1] if i > 0 else ma20_amt[i]
        c, o, h, l = closes[i], opens[i], highs[i], lows[i]
        if not all(np.isfinite(x) for x in (p, a, am, c, o, h, l)) or am <= 0:
            continue
        vol_ratio = a / am
        rng = h - l
        close_pos = ((c - l) / rng) if rng > 1e-9 else 0.5
        if p >= pct_th and vol_ratio >= 1.25 and c > o and close_pos >= 0.60:
            daily_ign_flags[i] = True
            if i >= n - 3:
                last_ign_date = dates[i]
                last_ign_detail = f"{dates[i][4:6]}/{dates[i][6:8]} 放量 {vol_ratio:.1f}倍 涨 +{p:.1f}%"

    # 检查本周周线放量中阳
    iso_weeks = [dt.date(int(d[:4]), int(d[4:6]), int(d[6:8])).isocalendar()[:2] for d in dates]
    week_ends = [i for i in range(n) if i == n - 1 or iso_weeks[i] != iso_weeks[i + 1]]
    weekly_ign = False
    weekly_detail = None

    if len(week_ends) >= 6:
        w_cur_end = week_ends[-1]
        w_cur_start = week_ends[-2] + 1
        w_prev_end = week_ends[-2]
        w_4_start = week_ends[-6] + 1

        c_now = closes[w_cur_end]
        c_prev = closes[w_prev_end]
        t_now = temp[w_cur_end]
        t_prev = temp[w_prev_end]
        if all(np.isfinite(x) for x in (c_now, c_prev)) and c_prev > 0:
            w_ret = (c_now / c_prev - 1.0) * 100.0
            cur_avg_amt = float(np.nanmean(amounts[w_cur_start : w_cur_end + 1]))
            prev4_avg_amt = float(np.nanmean(amounts[w_4_start : w_prev_end + 1]))
            vol_mult = (cur_avg_amt / prev4_avg_amt) if (np.isfinite(cur_avg_amt) and np.isfinite(prev4_avg_amt) and prev4_avg_amt > 0) else 0.0
            t_low = min(t_now if np.isfinite(t_now) else 99.0, t_prev if np.isfinite(t_prev) else 99.0)
            w_th = 1.8 if is_index else 2.2
            if t_low <= 42.0 and w_ret >= w_th and vol_mult >= 1.12:
                weekly_ign = True
                weekly_detail = f"本周放量 {vol_mult:.1f}倍 涨 +{w_ret:.1f}%"

    is_ignited = bool(last_ign_detail is not None or weekly_ign)
    detail = last_ign_detail or weekly_detail or ""

    return {
        "is_ignited": is_ignited,
        "detail": detail,
        "date": last_ign_date or (dates[-1] if weekly_ign else None),
        "daily_flags": daily_ign_flags,
    }


def classify_radar_tag(
    temp: float | None,
    q_val: float | None,
    is_ignited: bool,
    near_support: bool,
) -> dict[str, str]:
    """纯客观 5 选 1 雷达标签，不越权下绝对买卖命令。"""
    if (temp is not None and temp >= 70.0) or (q_val is not None and q_val >= 80.0):
        reason = []
        if temp is not None and temp >= 70.0:
            reason.append(f"温度{temp:.0f}")
        if q_val is not None and q_val >= 80.0:
            reason.append(f"拥挤{q_val:.0f}")
        return {"key": "hot", "label": "🔥 过热拥挤", "cls": "z-hot", "brief": " / ".join(reason)}

    if is_ignited:
        return {"key": "ignite", "label": "⚡ 低位点火", "cls": "z-cool", "brief": "偏冷区刚出放量阳线"}

    if temp is not None and temp <= 35.0 and near_support:
        return {"key": "support", "label": "🛡️ 偏冷近支撑", "cls": "z-ice", "brief": "贴近下方支撑，留意企稳"}

    if temp is not None and temp <= 35.0:
        return {"key": "cold", "label": "🧊 偏冷观察", "cls": "z-ice", "brief": "处于低位，暂未放量"}

    return {"key": "normal", "label": "⚪ 温和常态", "cls": "z-neutral", "brief": "冷热与位置适中"}


def _get_completed_week_ends(dates: list[str]) -> list[int]:
    """
    提取所有已完成交易周的最后一个交易日下标。
    - 历史所有周均已完整；
    - 对于数据里的最后一周：若最后一个交易日是周五（weekday==4），或距离今天已跨过周末（即已进入新一周），则视为已完成；
      若仍在周中（周一~周四且为当前自然周），则冻结在上一完整交易周，确保一整周内结论不变！
    """
    n = len(dates)
    if n == 0:
        return []
    iso_weeks = [dt.date(int(d[:4]), int(d[4:6]), int(d[6:8])).isocalendar()[:2] for d in dates]
    ends = [i for i in range(n) if i == n - 1 or iso_weeks[i] != iso_weeks[i + 1]]

    last_d = dates[-1]
    last_dt = dt.date(int(last_d[:4]), int(last_d[4:6]), int(last_d[6:8]))
    today = dt.date.today()
    same_week_as_today = (last_dt.isocalendar()[:2] == today.isocalendar()[:2])
    # 如果最后一天就是本周且还没到周五，回退到上一完整周（实现周中冻结）
    if same_week_as_today and last_dt.weekday() < 4 and len(ends) > 1:
        ends = ends[:-1]
    return ends


def _aggregate_weekly_ohlca(
    week_ends: list[int],
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    amounts: np.ndarray,
    temp: np.ndarray,
    dims: dict[str, np.ndarray],
) -> dict[str, Any]:
    """将日线聚合为完整周频 OHLC + 周均成交额 + 周末温度与维度分。"""
    m = len(week_ends)
    wo = np.full(m, np.nan, dtype=np.float64)
    wh = np.full(m, np.nan, dtype=np.float64)
    wl = np.full(m, np.nan, dtype=np.float64)
    wc = np.full(m, np.nan, dtype=np.float64)
    wa_avg = np.full(m, np.nan, dtype=np.float64)
    wt = np.full(m, np.nan, dtype=np.float64)
    wpct = np.full(m, np.nan, dtype=np.float64)
    wdims = {k: np.full(m, np.nan, dtype=np.float64) for k in ["V", "P", "Q", "B", "L"]}

    prev_end = -1
    for j, idx in enumerate(week_ends):
        s = prev_end + 1
        seg_o = opens[s : idx + 1]
        seg_h = highs[s : idx + 1]
        seg_l = lows[s : idx + 1]
        seg_c = closes[s : idx + 1]
        seg_a = amounts[s : idx + 1]

        vo = seg_o[np.isfinite(seg_o)]
        vh = seg_h[np.isfinite(seg_h)]
        vl = seg_l[np.isfinite(seg_l)]
        va = seg_a[np.isfinite(seg_a)]
        if len(vo):
            wo[j] = float(vo[0])
        if len(vh):
            wh[j] = float(np.max(vh))
        if len(vl):
            wl[j] = float(np.min(vl))
        wc[j] = closes[idx]
        if len(va):
            wa_avg[j] = float(np.mean(va))
        wt[j] = temp[idx]
        for k in wdims:
            wdims[k][j] = dims[k][idx]
        if j >= 1 and np.isfinite(wc[j]) and np.isfinite(wc[j - 1]) and wc[j - 1] > 0:
            wpct[j] = (wc[j] / wc[j - 1] - 1.0) * 100.0
        prev_end = idx

    return {
        "open": wo,
        "high": wh,
        "low": wl,
        "close": wc,
        "avg_amt": wa_avg,
        "temp": wt,
        "pct_chg": wpct,
        "dims": wdims,
    }


def _detect_weekly_ignition_series(
    w_dates: list[str], wdata: dict[str, Any], is_index: bool = False
) -> dict[str, Any]:
    """
    严格整周维度的“低位放量点火”检测（彻底过滤单日脉冲噪音）：
    - 处于偏冷区（本周或上周温度 <= 42）
    - 整周涨幅 >= 1.8%（宽基）/ 2.2%（行业）
    - 整周日均成交额 >= 1.12 * 前4周平均日均成交额
    - 整周收实体阳线（周收盘 > 周开盘，且收在周振幅上半区）
    """
    m = len(w_dates)
    flags = np.zeros(m, dtype=bool)
    pct_th = 1.8 if is_index else 2.2
    last_detail = ""
    last_date = None

    for j in range(5, m):
        t_now = wdata["temp"][j]
        t_prev = wdata["temp"][j - 1]
        t_low = min(t_now if np.isfinite(t_now) else 99.0, t_prev if np.isfinite(t_prev) else 99.0)
        if t_low > 42.0:
            continue
        wp = wdata["pct_chg"][j]
        wa = wdata["avg_amt"][j]
        prev4_a = wdata["avg_amt"][j - 4 : j]
        if not (np.isfinite(wp) and np.isfinite(wa) and np.all(np.isfinite(prev4_a))):
            continue
        base_a = float(np.mean(prev4_a))
        if base_a <= 0:
            continue
        vol_mult = wa / base_a
        o, h, l, c = wdata["open"][j], wdata["high"][j], wdata["low"][j], wdata["close"][j]
        if not all(np.isfinite(x) for x in (o, h, l, c)):
            continue
        rng = h - l
        pos = ((c - l) / rng) if rng > 1e-9 else 0.5
        if wp >= pct_th and vol_mult >= 1.12 and c > o and pos >= 0.55:
            flags[j] = True
            if j == m - 1:
                last_date = w_dates[j]
                last_detail = f"整周放量 {vol_mult:.1f}倍 涨 +{wp:.1f}%"

    return {
        "is_ignited": bool(flags[-1]) if m > 0 else False,
        "detail": last_detail,
        "date": last_date,
        "weekly_flags": flags,
    }


def _zone_from_temp(t: float | None) -> tuple[str, str]:
    if t is None or not np.isfinite(t):
        return "数据不足", "unknown"
    if t <= 20.0:
        return "冰点极冷", "ice"
    if t <= 40.0:
        return "偏冷安全区", "cool"
    if t < 60.0:
        return "温度适中", "neutral"
    if t < 80.0:
        return "偏热注意", "warm"
    return "高危过热", "hot"


def build_weekly_radar_view(
    dates: list[str],
    overview_raw: dict[str, Any],
    indices_raw: list[dict[str, Any]],
    sectors_raw: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    构建完整的「周度冻结雷达视图」：
    - 冻结在最近一个已完成交易周的周五收盘，一整周内结论保持稳定，不随单日波动反复摇摆
    - 周频温度曲线（约 156 周）、周线支撑/压力位、整周放量点火、连续过热/偏冷周数
    """
    week_ends = _get_completed_week_ends(dates)
    m = len(week_ends)
    w_dates = [dates[idx] for idx in week_ends]
    freeze_date = w_dates[-1]
    prev_freeze_date = w_dates[-2] if m >= 2 else None
    freeze_dt = dt.date(int(freeze_date[:4]), int(freeze_date[4:6]), int(freeze_date[6:8]))
    next_update_dt = freeze_dt + dt.timedelta(days=7)

    # 1. 大盘综合周视图（绑定沪深300价格与周支撑压力）
    ov_w = _aggregate_weekly_ohlca(
        week_ends,
        overview_raw["opens"],
        overview_raw["highs"],
        overview_raw["lows"],
        overview_raw["closes"],
        overview_raw["amounts"],
        overview_raw["temp"],
        overview_raw["dims"],
    )
    ov_levels = compute_support_resistance(
        ov_w["close"], ov_w["high"], ov_w["low"], ov_w["avg_amt"], lookback=104, is_weekly=True
    )
    ov_t = float(ov_w["temp"][-1]) if np.isfinite(ov_w["temp"][-1]) else None
    ov_t_prev = float(ov_w["temp"][-2]) if m >= 2 and np.isfinite(ov_w["temp"][-2]) else None
    ov_zone, ov_zkey = _zone_from_temp(ov_t)
    tail_w = min(156, m)

    ov_history = [
        {
            "date": w_dates[j],
            "close": round(float(ov_w["close"][j]), 2) if np.isfinite(ov_w["close"][j]) else None,
            "temp": round(float(ov_w["temp"][j]), 1) if np.isfinite(ov_w["temp"][j]) else None,
        }
        for j in range(m - tail_w, m)
    ]

    def process_item(obj: dict[str, Any], is_index: bool) -> dict[str, Any]:
        wd = _aggregate_weekly_ohlca(
            week_ends,
            obj["opens"],
            obj["highs"],
            obj["lows"],
            obj["closes"],
            obj["amounts"],
            obj["temp"],
            obj["dims"],
        )
        levels = compute_support_resistance(
            wd["close"], wd["high"], wd["low"], wd["avg_amt"], lookback=104, is_weekly=True
        )
        ign = _detect_weekly_ignition_series(w_dates, wd, is_index=is_index)
        t_now = float(wd["temp"][-1]) if np.isfinite(wd["temp"][-1]) else None
        t_prev = float(wd["temp"][-2]) if m >= 2 and np.isfinite(wd["temp"][-2]) else None
        t_chg = round(t_now - t_prev, 1) if (t_now is not None and t_prev is not None) else None
        q_now = float(wd["dims"]["Q"][-1]) if np.isfinite(wd["dims"]["Q"][-1]) else None
        rtag = classify_radar_tag(t_now, q_now, ign["is_ignited"], levels["near_support"])
        zone, zkey = _zone_from_temp(t_now)

        # 统计连续偏冷周数 / 连续过热周数
        hot_wks = 0
        cold_wks = 0
        for j in range(m - 1, -1, -1):
            tv = wd["temp"][j]
            qv = wd["dims"]["Q"][j]
            if (np.isfinite(tv) and tv >= 70.0) or (np.isfinite(qv) and qv >= 80.0):
                hot_wks += 1
            else:
                break
        for j in range(m - 1, -1, -1):
            tv = wd["temp"][j]
            if np.isfinite(tv) and tv <= 35.0:
                cold_wks += 1
            else:
                break

        hist = [
            {
                "date": w_dates[j],
                "close": round(float(wd["close"][j]), 2) if np.isfinite(wd["close"][j]) else None,
                "temp": round(float(wd["temp"][j]), 1) if np.isfinite(wd["temp"][j]) else None,
                "ign": bool(ign["weekly_flags"][j]),
            }
            for j in range(m - tail_w, m)
        ]

        return {
            "ts_code": obj["ts_code"],
            "name": obj["name"],
            "etf": obj["etf"],
            "close": round(float(wd["close"][-1]), 2) if np.isfinite(wd["close"][-1]) else None,
            "pct_chg": round(float(wd["pct_chg"][-1]), 2) if np.isfinite(wd["pct_chg"][-1]) else None,
            "temp": round(t_now, 1) if t_now is not None else None,
            "temp_prev": round(t_prev, 1) if t_prev is not None else None,
            "temp_chg": t_chg,
            "dims": {k: (round(float(wd["dims"][k][-1]), 1) if np.isfinite(wd["dims"][k][-1]) else None) for k in ["V", "P", "Q", "B", "L"]},
            "verdict": {"zone": zone, "zone_key": zkey},
            "levels": levels,
            "ignition": {"is_ignited": ign["is_ignited"], "detail": ign["detail"], "date": ign["date"]},
            "radar_tag": rtag,
            "hot_weeks": hot_wks,
            "cold_weeks": cold_wks,
            "history": hist,
        }

    w_indices = [process_item(x, is_index=True) for x in indices_raw]
    w_sectors = [process_item(x, is_index=False) for x in sectors_raw]
    w_sectors.sort(key=lambda x: (x["temp"] if x["temp"] is not None else 999))

    # 汇总周度顶部雷达（过热红灯不与低位点火重复显示，保持干净）
    radar_summary = {
        "ignited": [
            {"ts_code": x["ts_code"], "name": x["name"], "kind": "宽基", "temp": x["temp"], "detail": x["ignition"]["detail"]}
            for x in w_indices if x["radar_tag"]["key"] == "ignite"
        ] + [
            {"ts_code": x["ts_code"], "name": x["name"], "kind": "行业", "temp": x["temp"], "detail": x["ignition"]["detail"]}
            for x in w_sectors if x["radar_tag"]["key"] == "ignite"
        ],
        "hot_warnings": [
            {
                "ts_code": x["ts_code"],
                "name": x["name"],
                "temp": x["temp"],
                "q": x["dims"]["Q"],
                "brief": f"{x['radar_tag']['brief']}" + (f" · 连热{x['hot_weeks']}周" if x["hot_weeks"] >= 2 else ""),
            }
            for x in w_sectors if x["radar_tag"]["key"] == "hot"
        ],
        "near_support": [
            {"ts_code": x["ts_code"], "name": x["name"], "temp": x["temp"], "dist_support_pct": x["levels"]["dist_support_pct"]}
            for x in w_sectors if x["radar_tag"]["key"] == "support"
        ],
    }

    return {
        "freeze_date": freeze_date,
        "prev_freeze_date": prev_freeze_date,
        "valid_until": next_update_dt.strftime("%Y%m%d"),
        "overview": {
            "name": "大盘综合体温（周度冻结）",
            "close": round(float(ov_w["close"][-1]), 2) if np.isfinite(ov_w["close"][-1]) else None,
            "pct_chg": round(float(ov_w["pct_chg"][-1]), 2) if np.isfinite(ov_w["pct_chg"][-1]) else None,
            "temp": round(ov_t, 1) if ov_t is not None else None,
            "temp_prev": round(ov_t_prev, 1) if ov_t_prev is not None else None,
            "temp_chg": round(ov_t - ov_t_prev, 1) if (ov_t is not None and ov_t_prev is not None) else None,
            "verdict": {"zone": ov_zone, "zone_key": ov_zkey},
            "levels": ov_levels,
            "history": ov_history,
        },
        "radar_summary": radar_summary,
        "indices": w_indices,
        "sectors": w_sectors,
    }
