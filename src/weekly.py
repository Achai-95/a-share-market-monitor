"""
周维度交易指引引擎（纯交易者视角）
严格遵循 docs/weekly_playbook_design.md：
- 每周五收盘（或该交易周最后一个计划开市日）生成下周交易清单
- 大盘 5 档周度动作 + 建议总仓位区间 + 对号入座仓位指引
- 三张硬规则操作清单：可以买 / 先放自选等（含精确下周点位门槛） / 建议卖或禁追高
- 本周 vs 上周 vs 4周前 的 4 类关键变化追踪
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np


def extract_week_end_indices(dates: list[str]) -> list[int]:
    """返回每个完整交易周最后一个开市日在 dates 中的下标。"""
    n = len(dates)
    if n == 0:
        return []
    iso_weeks = []
    for d in dates:
        iso = dt.date(int(d[:4]), int(d[4:6]), int(d[6:8])).isocalendar()
        iso_weeks.append((iso.year, iso.week))

    ends: list[int] = []
    for i in range(n):
        if i == n - 1 or iso_weeks[i] != iso_weeks[i + 1]:
            ends.append(i)
    return ends


def _weekly_series_from_daily(
    week_ends: list[int],
    closes: np.ndarray,
    temp: np.ndarray,
    dim_v: np.ndarray,
    dim_q: np.ndarray,
    kc: np.ndarray,
    kh: np.ndarray,
    amounts: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """按周收盘提取周频数组（周成交额为该周内每日成交额之和）。"""
    m = len(week_ends)
    wc = np.full(m, np.nan, dtype=np.float64)
    wt = np.full(m, np.nan, dtype=np.float64)
    wv = np.full(m, np.nan, dtype=np.float64)
    wq = np.full(m, np.nan, dtype=np.float64)
    wkc = np.zeros(m, dtype=np.int32)
    wkh = np.zeros(m, dtype=np.int32)
    wamt = np.full(m, np.nan, dtype=np.float64)

    prev_end = -1
    for j, idx in enumerate(week_ends):
        wc[j] = closes[idx]
        wt[j] = temp[idx]
        wv[j] = dim_v[idx]
        wq[j] = dim_q[idx]
        wkc[j] = int(kc[idx])
        wkh[j] = int(kh[idx])
        if amounts is not None:
            seg = amounts[prev_end + 1 : idx + 1]
            valid = seg[np.isfinite(seg)]
            if len(valid) > 0:
                wamt[j] = float(np.sum(valid))
        prev_end = idx

    # 计算 10 周线（含本周）、4 周涨幅、12 周涨幅
    wma10 = np.full(m, np.nan, dtype=np.float64)
    ret4 = np.full(m, np.nan, dtype=np.float64)
    ret12 = np.full(m, np.nan, dtype=np.float64)
    for j in range(m):
        if j >= 9:
            seg10 = wc[j - 9 : j + 1]
            if np.all(np.isfinite(seg10)):
                wma10[j] = float(np.mean(seg10))
        if j >= 4 and np.isfinite(wc[j]) and np.isfinite(wc[j - 4]) and wc[j - 4] > 0:
            ret4[j] = float(wc[j] / wc[j - 4] - 1.0)
        if j >= 12 and np.isfinite(wc[j]) and np.isfinite(wc[j - 12]) and wc[j - 12] > 0:
            ret12[j] = float(wc[j] / wc[j - 12] - 1.0)

    return {
        "close": wc,
        "temp": wt,
        "v": wv,
        "q": wq,
        "kc": wkc,
        "kh": wkh,
        "ma10": wma10,
        "ret4": ret4,
        "ret12": ret12,
        "amount": wamt,
    }


def _trend_state(ws: dict[str, np.ndarray], j: int) -> str:
    """上行 / 下行 / 震荡"""
    if j < 12:
        return "震荡"
    c = ws["close"][j]
    m10 = ws["ma10"][j]
    m10_prev = ws["ma10"][j - 1]
    r12 = ws["ret12"][j]
    if not (np.isfinite(c) and np.isfinite(m10) and np.isfinite(m10_prev) and np.isfinite(r12)):
        return "震荡"
    if c > m10 and m10 > m10_prev and r12 > 0:
        return "上行"
    if c < m10 and m10 < m10_prev and r12 < 0:
        return "下行"
    return "震荡"


def _eval_market_action(ov_ws: dict[str, np.ndarray], j: int) -> dict[str, Any]:
    """根据 docs/weekly_playbook_design.md 第 2 节判定大盘周度 5 档动作与建议仓位。"""
    trend = _trend_state(ov_ws, j)
    c = float(ov_ws["close"][j]) if np.isfinite(ov_ws["close"][j]) else math.nan
    t_val = float(ov_ws["temp"][j]) if np.isfinite(ov_ws["temp"][j]) else math.nan
    t_prev = float(ov_ws["temp"][j - 1]) if j >= 1 and np.isfinite(ov_ws["temp"][j - 1]) else math.nan
    r4 = float(ov_ws["ret4"][j]) if np.isfinite(ov_ws["ret4"][j]) else math.nan
    kc = int(ov_ws["kc"][j])
    kh = int(ov_ws["kh"][j])

    prev4_low = float(np.min(ov_ws["close"][j - 4 : j])) if j >= 4 and np.all(np.isfinite(ov_ws["close"][j - 4 : j])) else math.nan

    # 从上往下匹配第一条
    if trend == "下行" and np.isfinite(prev4_low) and c < prev4_low and np.isfinite(r4) and r4 <= -0.05:
        return {
            "code": "defend",
            "action": "防守，留现金",
            "short": "防守",
            "position": "0～1 成",
            "pos_min": 0,
            "pos_max": 10,
            "allow_buy": False,
            "discipline": "超出 1 成先降仓，暂停所有新买单，管住手保本金。",
            "trend": trend,
        }
    if (np.isfinite(t_val) and t_val >= 75.0) or kh >= 3 or (trend == "下行" and np.isfinite(r4) and r4 < 0):
        return {
            "code": "reduce",
            "action": "减仓，暂停买入",
            "short": "减仓",
            "position": "2～4 成",
            "pos_min": 20,
            "pos_max": 40,
            "allow_buy": False,
            "discipline": "先减破位及拥挤持仓；不新开仓，不补跌得最多的板块。",
            "trend": trend,
        }
    if trend == "上行" and np.isfinite(t_val) and t_val <= 55.0 and kc >= 2 and np.isfinite(t_prev) and t_val >= t_prev:
        return {
            "code": "active",
            "action": "积极，分批建仓",
            "short": "积极",
            "position": "6～8 成",
            "pos_min": 60,
            "pos_max": 80,
            "allow_buy": True,
            "discipline": "每周最多新增 2 成，只在买入名单内分批，不加杠杆。",
            "trend": trend,
        }
    if trend in ("上行", "震荡") and np.isfinite(t_val) and t_val <= 55.0 and kh == 0 and np.isfinite(t_prev) and t_val >= t_prev and np.isfinite(r4) and r4 > 0:
        return {
            "code": "slow_buy",
            "action": "慢买，先试一笔",
            "short": "慢买",
            "position": "4～6 成",
            "pos_min": 40,
            "pos_max": 60,
            "allow_buy": True,
            "discipline": "每周最多新增 1 成；缺合格标的时保留现金，不强行凑单。",
            "trend": trend,
        }
    return {
        "code": "hold",
        "action": "持仓观望，不新开仓",
        "short": "持仓观望",
        "position": "3～5 成",
        "pos_min": 30,
        "pos_max": 50,
        "allow_buy": False,
        "discipline": "暂停新开仓；手里仓位适中就拿住，超上限的降到 5 成以内，重点处理减仓名单。",
        "trend": trend,
    }


def _eval_hot_warn(ws: dict[str, np.ndarray], j: int) -> tuple[bool, str]:
    """是否触发热预警（温度>=75，或拥挤度>=85，或连续两周温度>=70）。"""
    t = ws["temp"][j]
    t_prev = ws["temp"][j - 1] if j >= 1 else math.nan
    q = ws["q"][j]
    reasons = []
    if np.isfinite(t) and t >= 75.0:
        reasons.append(f"温度高达 {t:.1f} 分")
    if np.isfinite(q) and q >= 85.0:
        reasons.append(f"成交拥挤度达 {q:.1f}")
    if np.isfinite(t) and np.isfinite(t_prev) and t >= 70.0 and t_prev >= 70.0:
        reasons.append(f"温度连续两周高于 70 分（{t_prev:.1f} → {t:.1f}）")
    return (len(reasons) > 0), "；".join(reasons)


def _eval_sell_rule(ws: dict[str, np.ndarray], j: int) -> dict[str, Any] | None:
    """
    评估卖出/减仓/禁追高规则（优先级高于买入与自选）：
    1. break: 破位（下行 + 跌破前4周最低收盘 + 近4周跌>=5%） -> 减半 / 不接
    2. hot_weak: 热预警 + (低于10周线 或 近4周跌 或 温度较上周降>=5) -> 减四分之一 / 不追
    3. hot_only: 仅有热预警 -> 持有不加仓 / 空仓不追
    """
    c = ws["close"][j]
    m10 = ws["ma10"][j]
    r4 = ws["ret4"][j]
    t = ws["temp"][j]
    t_prev = ws["temp"][j - 1] if j >= 1 else math.nan
    trend = _trend_state(ws, j)
    prev4_low = float(np.min(ws["close"][j - 4 : j])) if j >= 4 and np.all(np.isfinite(ws["close"][j - 4 : j])) else math.nan

    if trend == "下行" and np.isfinite(prev4_low) and np.isfinite(c) and c < prev4_low and np.isfinite(r4) and r4 <= -0.05:
        return {
            "level": "break",
            "tag": "破位 · 建议减半",
            "hold_action": "手里有仓的，下周首个交易日先减一半（不等反弹）",
            "empty_action": "空仓别去接飞刀",
            "reason": f"本周新破位，收在过去 4 周最低点下方，近 4 周累计跌 {abs(r4)*100:.1f}%。",
        }

    is_hot, hot_reason = _eval_hot_warn(ws, j)
    if is_hot:
        weak_parts = []
        if np.isfinite(c) and np.isfinite(m10) and c < m10:
            weak_parts.append("周收盘仍在 10 周线下方")
        if np.isfinite(r4) and r4 < 0:
            weak_parts.append(f"近 4 周转跌 {abs(r4)*100:.1f}%")
        if np.isfinite(t) and np.isfinite(t_prev) and (t - t_prev) <= -5.0:
            weak_parts.append(f"本周降温 {abs(t - t_prev):.1f} 分")

        if weak_parts:
            return {
                "level": "hot_weak",
                "tag": "拥挤转弱 · 减四分之一",
                "hold_action": "手里有仓的，建议减掉至少四分之一锁定利润",
                "empty_action": "空仓绝对别追高",
                "reason": f"{hot_reason}，同时{'且'.join(weak_parts)}。",
            }
        return {
            "level": "hot_only",
            "tag": "过热 · 持有但不追高",
            "hold_action": "已有仓位可继续拿着，但停止加仓；若下周跌破 10 周线再减四分之一",
            "empty_action": "空仓别追高",
            "reason": f"{hot_reason}，目前趋势还在，但性价比已变低。",
        }
    return None


def _cold_weeks_streak(ws: dict[str, np.ndarray], j: int) -> int:
    cnt = 0
    for k in range(j, -1, -1):
        if np.isfinite(ws["temp"][k]) and ws["temp"][k] <= 35.0:
            cnt += 1
        else:
            break
    return cnt


def _eval_self_buy_ok(ws: dict[str, np.ndarray], j: int) -> tuple[bool, list[str]]:
    """
    检查标的自身买入条件（不含大盘门槛）：
    1. 周收盘站上 10 周线，且高出不超过 6%
    2. 近 4 周、12 周涨幅都 > 0
    3. 温度在 20~60，且本周未降温
    4. 成交拥挤度 < 75
    5. 若已连续 >=4 周低温(<=35)，额外要求上周也收在当时的 10 周线上方
    """
    c = ws["close"][j]
    m10 = ws["ma10"][j]
    r4 = ws["ret4"][j]
    r12 = ws["ret12"][j]
    t = ws["temp"][j]
    t_prev = ws["temp"][j - 1] if j >= 1 else math.nan
    q = ws["q"][j]

    fails: list[str] = []
    if not (np.isfinite(c) and np.isfinite(m10) and m10 > 0):
        return False, ["周线数据不足"]

    next_ma10_thresh = float(np.mean(ws["close"][j - 8 : j + 1])) if j >= 8 else math.nan
    next_r4_thresh = float(ws["close"][j - 3]) if j >= 3 else math.nan
    next_r12_thresh = float(ws["close"][j - 11]) if j >= 11 else math.nan

    if c <= m10:
        fails.append(f"等周收盘站上 10 周线（下周需收在 {next_ma10_thresh:,.1f} 点以上）")
    elif (c / m10 - 1.0) > 0.06:
        fails.append("短线偏离 10 周线超过 6%，等回踩别追高")

    if not (np.isfinite(r4) and r4 > 0):
        fails.append(f"等近 4 周涨幅转正（下周需高于 {next_r4_thresh:,.1f} 点）")
    if not (np.isfinite(r12) and r12 > 0):
        fails.append(f"等近 12 周涨幅转正（下周需高于 {next_r12_thresh:,.1f} 点）")

    if not (np.isfinite(t) and 20.0 <= t <= 60.0):
        if np.isfinite(t) and t < 20.0:
            fails.append("温度仍低于 20 分极冷区，等企稳回升")
        else:
            fails.append("温度已高于 60 分，不够便宜")
    elif np.isfinite(t_prev) and t < t_prev:
        fails.append("本周仍在降温，等温度企稳")

    if np.isfinite(q) and q >= 75.0:
        fails.append(f"成交偏拥挤（{q:.0f} 分），等降温")

    if _cold_weeks_streak(ws, j) >= 4 and j >= 1:
        if not (np.isfinite(ws["close"][j - 1]) and np.isfinite(ws["ma10"][j - 1]) and ws["close"][j - 1] > ws["ma10"][j - 1]):
            fails.append("长期偏冷，需连续两周站稳 10 周线确认")

    return (len(fails) == 0), fails


def _is_first_rebound_after_ice(ws: dict[str, np.ndarray], j: int) -> bool:
    """极冷后首次抬头：此前 4 周至少一次温度<=20，本周升温>=3分、周收盘上涨、近4周涨幅较上周改善。"""
    if j < 5:
        return False
    prev4_t = ws["temp"][j - 4 : j]
    if not np.any(np.isfinite(prev4_t) & (prev4_t <= 20.0)):
        return False
    t, tp = ws["temp"][j], ws["temp"][j - 1]
    c, cp = ws["close"][j], ws["close"][j - 1]
    r4, r4p = ws["ret4"][j], ws["ret4"][j - 1]
    if not all(np.isfinite(x) for x in (t, tp, c, cp, r4, r4p)):
        return False
    return bool((t - tp >= 3.0) and (c > cp) and (r4 > r4p))


def build_weekly_playbook(
    dates: list[str],
    overview_raw: dict[str, Any],
    indices_raw: list[dict[str, Any]],
    sectors_raw: list[dict[str, Any]],
) -> dict[str, Any]:
    """生成完整周维度交易指引，直接驱动前端首屏与变化速报。"""
    week_ends = extract_week_end_indices(dates)
    m = len(week_ends)
    j = m - 1
    w_dates = [dates[idx] for idx in week_ends]
    cur_week_date = w_dates[j]
    prev_week_date = w_dates[j - 1] if j >= 1 else None
    w4_date = w_dates[j - 4] if j >= 4 else None

    # 1. 大盘周线状态与换档
    ov_ws = _weekly_series_from_daily(
        week_ends,
        overview_raw["closes"],
        overview_raw["temp"],
        overview_raw["dims"]["V"],
        overview_raw["dims"]["Q"],
        overview_raw["kc"],
        overview_raw["kh"],
    )
    mkt_now = _eval_market_action(ov_ws, j)
    mkt_prev = _eval_market_action(ov_ws, j - 1) if j >= 1 else None
    mkt_w4 = _eval_market_action(ov_ws, j - 4) if j >= 4 else None

    hs_c = float(ov_ws["close"][j])
    hs_prev = float(ov_ws["close"][j - 1]) if j >= 1 else math.nan
    hs_m10 = float(ov_ws["ma10"][j])
    hs_next_m10 = float(np.mean(ov_ws["close"][j - 8 : j + 1])) if j >= 8 else math.nan
    hs_r4 = float(ov_ws["ret4"][j] * 100.0) if np.isfinite(ov_ws["ret4"][j]) else None
    hs_r12 = float(ov_ws["ret12"][j] * 100.0) if np.isfinite(ov_ws["ret12"][j]) else None

    # 对号入座仓位建议
    if mkt_now["code"] == "hold":
        pos_guide = (
            f"按无杠杆股票+ETF总仓位算：手里在 {mkt_now['position']} 就留着，只处理右侧减仓名单；"
            f"超过 {mkt_now['pos_max']//10} 成的先把超额部分降下来；目前空仓或轻仓的继续等，不必急着补足下沿。"
        )
    elif mkt_now["code"] in ("defend", "reduce"):
        pos_guide = (
            f"防守优先：总仓位压到 {mkt_now['position']} 以内，先卖破位和拥挤仓位；空仓的管住手继续等。"
        )
    else:
        pos_guide = (
            f"允许动手：总仓位可逐步向 {mkt_now['position']} 靠拢，但严格按纪律分批，只在【可以买】名单里挑，不追名单外的票。"
        )

    mkt_reason = (
        f"沪深 300 本周收在 {hs_c:,.2f} 点（上周 {hs_prev:,.2f} 点），"
        f"近 4 周{'涨' if (hs_r4 or 0) >= 0 else '跌'} {abs(hs_r4 or 0):.2f}%，"
        f"近 12 周{'涨' if (hs_r12 or 0) >= 0 else '跌'} {abs(hs_r12 or 0):.2f}%，"
        f"{'已站上' if hs_c > hs_m10 else '仍在'} 10 周线（{hs_m10:,.2f} 点）{'上方' if hs_c > hs_m10 else '下方'}。"
        f"下周五大盘站上 10 周线的关键点位是 {hs_next_m10:,.1f} 点。"
    )

    # 2. 逐个评估 6 宽基 + 31 行业
    buy_candidates: list[dict[str, Any]] = []
    ready_wait_market: list[dict[str, Any]] = []
    cold_near_ma10: list[dict[str, Any]] = []
    sell_list: list[dict[str, Any]] = []
    no_chase_list: list[dict[str, Any]] = []

    new_hot_changes: list[dict[str, Any]] = []
    rebound_changes: list[dict[str, Any]] = []
    status_by_code: dict[str, dict[str, str]] = {}

    all_objs = [("index", x) for x in indices_raw] + [("sector", x) for x in sectors_raw]
    for kind, obj in all_objs:
        ws = _weekly_series_from_daily(
            week_ends,
            obj["closes"],
            obj["temp"],
            obj["dims"]["V"],
            obj["dims"]["Q"],
            obj["kc"],
            obj["kh"],
            amounts=obj.get("amounts"),
        )
        code = obj["ts_code"]
        name = obj["name"]
        etf = obj["etf"]
        c = float(ws["close"][j]) if np.isfinite(ws["close"][j]) else math.nan
        m10 = float(ws["ma10"][j]) if np.isfinite(ws["ma10"][j]) else math.nan
        t_now = float(ws["temp"][j]) if np.isfinite(ws["temp"][j]) else math.nan
        t_prev = float(ws["temp"][j - 1]) if j >= 1 and np.isfinite(ws["temp"][j - 1]) else math.nan
        t_w4 = float(ws["temp"][j - 4]) if j >= 4 and np.isfinite(ws["temp"][j - 4]) else math.nan
        v_now = float(ws["v"][j]) if np.isfinite(ws["v"][j]) else math.nan
        q_now = float(ws["q"][j]) if np.isfinite(ws["q"][j]) else math.nan
        q_prev = float(ws["q"][j - 1]) if j >= 1 and np.isfinite(ws["q"][j - 1]) else math.nan
        q_w4 = float(ws["q"][j - 4]) if j >= 4 and np.isfinite(ws["q"][j - 4]) else math.nan
        r4 = float(ws["ret4"][j] * 100.0) if np.isfinite(ws["ret4"][j]) else None
        r12 = float(ws["ret12"][j] * 100.0) if np.isfinite(ws["ret12"][j]) else None
        cold_wks = _cold_weeks_streak(ws, j)
        next_m10 = float(np.mean(ws["close"][j - 8 : j + 1])) if j >= 8 else math.nan
        next_r4 = float(ws["close"][j - 3]) if j >= 3 else math.nan
        next_r12 = float(ws["close"][j - 11]) if j >= 11 else math.nan

        # 变化检测 1：本周新入热预警
        hot_now, hot_now_reason = _eval_hot_warn(ws, j)
        hot_prev, _ = _eval_hot_warn(ws, j - 1) if j >= 1 else (False, "")
        if hot_now and not hot_prev:
            if np.isfinite(q_now) and q_now >= 85.0:
                detail = f"拥挤度 {q_w4:.0f} → {q_prev:.0f} → {q_now:.1f}"
            else:
                detail = f"温度 {t_w4:.1f} → {t_prev:.1f} → {t_now:.1f}"
            new_hot_changes.append({"ts_code": code, "name": name, "kind": kind, "detail": detail})

        # 变化检测 2：极冷后本周首次抬头
        reb_now = _is_first_rebound_after_ice(ws, j)
        reb_prev = _is_first_rebound_after_ice(ws, j - 1) if j >= 1 else False
        if reb_now and not reb_prev:
            rebound_changes.append(
                {
                    "ts_code": code,
                    "name": name,
                    "kind": kind,
                    "temp_now": round(t_now, 1),
                    "temp_chg": round(t_now - t_prev, 1),
                }
            )

        # 三栏判定（卖出/禁追优先）
        sell_info = _eval_sell_rule(ws, j)
        if sell_info:
            entry = {
                "ts_code": code,
                "name": name,
                "kind": kind,
                "etf": etf,
                "temp": round(t_now, 1) if np.isfinite(t_now) else None,
                "q": round(q_now, 1) if np.isfinite(q_now) else None,
                "close": round(c, 2) if np.isfinite(c) else None,
                **sell_info,
            }
            if sell_info["level"] in ("break", "hot_weak"):
                sell_list.append(entry)
                status_by_code[code] = {"action": sell_info["tag"], "cls": "z-hot"}
            else:
                no_chase_list.append(entry)
                status_by_code[code] = {"action": "过热 · 禁追高", "cls": "z-warm"}
            continue

        self_ok, fails = _eval_self_buy_ok(ws, j)
        if self_ok:
            if mkt_now["allow_buy"]:
                buy_candidates.append(
                    {
                        "ts_code": code,
                        "name": name,
                        "kind": kind,
                        "etf": etf,
                        "temp": round(t_now, 1),
                        "q": round(q_now, 1) if np.isfinite(q_now) else 50.0,
                        "ret12": round(r12, 2) if r12 is not None else 0.0,
                        "how": f"已站稳 10 周线且近 4/12 周均走强。第一笔最多买总资金 0.5 成，下周五仍过关再加下一笔。",
                    }
                )
            else:
                ready_wait_market.append(
                    {
                        "ts_code": code,
                        "name": name,
                        "kind": kind,
                        "etf": etf,
                        "temp": round(t_now, 1),
                        "q": round(q_now, 1) if np.isfinite(q_now) else 50.0,
                        "ret12": round(r12, 2) if r12 is not None else 0.0,
                        "watch_type": "只差大盘放行",
                        "trigger": f"自身已站上 10 周线且 4/12 周均涨，只等下周五沪深 300 收在 {hs_next_m10:,.1f} 点以上（同时本指数维持在 {next_r4:,.1f} 点上方）。",
                    }
                )
                status_by_code[code] = {"action": "自选 · 等大盘放行", "cls": "z-cool"}
            continue

        # 低温高安全边际自选候选（仅行业，温度<=35 且估值<=40）
        if kind == "sector" and np.isfinite(t_now) and t_now <= 35.0 and np.isfinite(v_now) and v_now <= 40.0 and np.isfinite(c) and np.isfinite(m10) and m10 > 0:
            dist_pct = abs(c / m10 - 1.0) * 100.0
            cold_near_ma10.append(
                {
                    "ts_code": code,
                    "name": name,
                    "kind": kind,
                    "etf": etf,
                    "temp": round(t_now, 1),
                    "cold_weeks": cold_wks,
                    "rebound": reb_now,
                    "dist_pct": round(dist_pct, 2),
                    "watch_type": "低温回暖 · 离均线近" if reb_now else "低估潜伏 · 等站上均线",
                    "trigger": "；".join(fails[:2]) + "。",
                    "next_ma10": round(next_m10, 1) if np.isfinite(next_m10) else None,
                }
            )

        # 默认状态标签
        if cold_wks >= 4:
            status_by_code[code] = {"action": f"已连冷 {cold_wks} 周 · 继续等", "cls": "z-ice"}
        else:
            status_by_code[code] = {"action": "观望不动", "cls": "z-neutral"}

    # 排序并截断：买单最多 2 个
    buy_candidates.sort(key=lambda x: (-x["ret12"], x["q"], x["ts_code"]))
    buy_list = buy_candidates[:2]
    for b in buy_list:
        status_by_code[b["ts_code"]] = {"action": "本周可以买", "cls": "z-cool"}

    # 自选等：只差大盘放行最多 2 个 + 低温离 10 周线最近最多 3 个
    ready_wait_market.sort(key=lambda x: (-x["ret12"], x["q"], x["ts_code"]))
    cold_near_ma10.sort(key=lambda x: (0 if x["rebound"] else 1, x["dist_pct"], x["ts_code"]))
    watch_list = ready_wait_market[:2] + cold_near_ma10[:3]
    for w in cold_near_ma10[:3]:
        status_by_code[w["ts_code"]] = {"action": "自选 · 等企稳信号", "cls": "z-ice"}

    # 卖出列表按破位优先
    sell_list.sort(key=lambda x: (0 if x["level"] == "break" else 1, x["ts_code"]))

    # 构造周度变化汇总
    shift_chain = []
    if mkt_w4 and w4_date:
        shift_chain.append({"date": w4_date, "action": mkt_w4["short"], "temp": round(float(ov_ws["temp"][j - 4]), 1)})
    if mkt_prev and prev_week_date:
        shift_chain.append({"date": prev_week_date, "action": mkt_prev["short"], "temp": round(float(ov_ws["temp"][j - 1]), 1)})
    shift_chain.append({"date": cur_week_date, "action": mkt_now["short"], "temp": round(float(ov_ws["temp"][j]), 1)})

    return {
        "week_date": cur_week_date,
        "prev_week_date": prev_week_date,
        "market": {
            **mkt_now,
            "temp": round(float(ov_ws["temp"][j]), 1) if np.isfinite(ov_ws["temp"][j]) else None,
            "temp_prev": round(float(ov_ws["temp"][j - 1]), 1) if j >= 1 and np.isfinite(ov_ws["temp"][j - 1]) else None,
            "hs300_close": round(hs_c, 2),
            "hs300_ma10": round(hs_m10, 2) if np.isfinite(hs_m10) else None,
            "hs300_next_ma10": round(hs_next_m10, 1) if np.isfinite(hs_next_m10) else None,
            "reason": mkt_reason,
            "pos_guide": pos_guide,
        },
        "buy_list": buy_list,
        "watch_list": watch_list,
        "sell_list": sell_list,
        "no_chase_list": no_chase_list,
        "changes": {
            "market_shift": shift_chain,
            "new_hot": new_hot_changes,
            "first_rebound": rebound_changes,
        },
        "status_by_code": status_by_code,
    }
