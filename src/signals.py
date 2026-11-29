"""
板块与宽基交易信号引擎 v2（建仓区 / 深度超跌观察 / 持有区 / 减仓区）
修复重点（对应审查 P0 项）：
1. 杜绝阴跌中反复标 B（越买越跌）：引入“前次买点失效锁定状态机”——一旦 B 信号后跌破 -6%，
   锁定本轮不再重复出 B，必须等价格真正重新站上 MA13 且高于近 10 日高点（或经历一轮反弹/S）后才解锁。
2. 严格区分“真在建仓带内 [bl, bu]”与“已跌穿建仓带下沿 c < bl”：不再把跌穿下沿硬写成“落在建仓带内”，
   跌穿下沿定性为「深度超跌 · 轻仓试错/等收复」，绝不与正常建仓区混淆。
3. 删掉 t==n-1 尾日特判，确保历史截断重算与全量回放 100% 一致。
4. 全站统一唯一交易动作口径，不再出现象限、首页、图表结论打架。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def compute_trade_zones(
    dates: list[str],
    closes: np.ndarray,
    temp: np.ndarray,
    dim_q: np.ndarray,
    ma5: np.ndarray,
    ma13: np.ndarray | None = None,
    window: int = 756,
    min_obs: int = 240,
) -> dict[str, Any]:
    n = len(closes)
    s = pd.Series(closes, dtype=np.float64)
    ma120 = s.rolling(120, min_periods=100).mean().to_numpy(dtype=np.float64)
    if ma13 is None:
        ma13 = s.rolling(13, min_periods=13).mean().to_numpy(dtype=np.float64)

    dev = np.full(n, np.nan, dtype=np.float64)
    valid_d = np.isfinite(closes) & np.isfinite(ma120) & (closes > 0) & (ma120 > 0)
    dev[valid_d] = np.log(closes[valid_d] / ma120[valid_d])

    buy_lower = np.full(n, np.nan, dtype=np.float64)
    buy_upper = np.full(n, np.nan, dtype=np.float64)
    sell_lower = np.full(n, np.nan, dtype=np.float64)
    sell_upper = np.full(n, np.nan, dtype=np.float64)

    # 严格按固定 5 日步进刷新历史分位（去掉 t==n-1 尾日特判，确保历史回放 100% 一致）
    last_qs = None
    for t in range(min_obs, n):
        if not np.isfinite(ma120[t]) or ma120[t] <= 0:
            continue
        if last_qs is None or (t % 5 == 0):
            ref = dev[max(0, t - window) : t]
            ref = ref[np.isfinite(ref)]
            if len(ref) >= min_obs:
                q08, q28, q76, q95 = np.percentile(ref, [8, 28, 76, 95])
                q28 = min(q28, -0.015)
                q08 = min(q08, q28 - 0.03)
                q76 = max(q76, 0.025)
                q95 = max(q95, q76 + 0.04)
                last_qs = (float(q08), float(q28), float(q76), float(q95))
        if last_qs is not None:
            q08, q28, q76, q95 = last_qs
            m = ma120[t]
            buy_lower[t] = m * math.exp(q08)
            buy_upper[t] = m * math.exp(q28)
            sell_lower[t] = m * math.exp(q76)
            sell_upper[t] = m * math.exp(q95)

    # 带“试错失效锁定”的去重买卖信号状态机，彻底拦截阴跌反复标 B
    signals = [""] * n
    locked_after_fail = np.zeros(n, dtype=bool)
    last_b_idx = -999
    last_b_price = math.nan
    last_s_idx = -999
    is_locked = False

    for t in range(15, n):
        c = closes[t]
        if not (np.isfinite(c) and np.isfinite(buy_lower[t]) and np.isfinite(buy_upper[t]) and np.isfinite(sell_lower[t])):
            locked_after_fail[t] = is_locked
            continue

        t_val = temp[t] if np.isfinite(temp[t]) else 50.0
        q_val = dim_q[t] if np.isfinite(dim_q[t]) else 50.0
        above5 = np.isfinite(ma5[t]) and c > ma5[t]
        above13 = np.isfinite(ma13[t]) and c > ma13[t]
        ma5_gt_13 = np.isfinite(ma5[t]) and np.isfinite(ma13[t]) and ma5[t] > ma13[t]
        prev_below5 = np.isfinite(ma5[t - 1]) and np.isfinite(closes[t - 1]) and closes[t - 1] <= ma5[t - 1]

        # 检查上一次 B 信号是否失效（收盘跌破 B 信号价 -6% -> 进入锁定，阻止继续接飞刀）
        if last_b_idx > last_s_idx and np.isfinite(last_b_price) and c < last_b_price * 0.94:
            is_locked = True

        # 解锁条件：必须出现真正的波段止跌确认（站上 MA13 且 MA5 > MA13，且收回建仓带下沿上方，或突破近 10 日高点）
        if is_locked:
            prev10_hi = float(np.nanmax(closes[t - 10 : t]))
            if above13 and ma5_gt_13 and (c >= buy_lower[t]) and (c >= prev10_hi):
                is_locked = False

        locked_after_fail[t] = is_locked

        # 减仓信号 S：冲入红带，或高拥挤/过热
        in_sell = (c >= sell_lower[t]) or (t_val >= 75.0) or (q_val >= 85.0)
        if in_sell and (t - last_s_idx >= 25):
            signals[t] = "S"
            last_s_idx = t
            is_locked = False  # 完成一轮上涨周期，解锁
            continue

        # 买点信号 B：必须在有效建仓带内 [buy_lower, buy_upper]（不再在跌穿下沿的破位下跌中乱标 B！）
        # 且未锁定、站上 MA5、且至少满足“刚站上 MA5”或“MA5 > MA13”、拥挤度 < 75、冷却 >= 30 交易日
        in_real_buy_band = (buy_lower[t] <= c <= buy_upper[t])
        if (
            (not is_locked)
            and in_real_buy_band
            and above5
            and (prev_below5 or ma5_gt_13)
            and (t - last_b_idx >= 30)
            and q_val < 75.0
        ):
            signals[t] = "B"
            last_b_idx = t
            last_b_price = float(c)

    return {
        "ma120": ma120,
        "buy_lower": buy_lower,
        "buy_upper": buy_upper,
        "sell_lower": sell_lower,
        "sell_upper": sell_upper,
        "signals": signals,
        "locked_after_fail": locked_after_fail,
    }


def summarize_trade_zone_at(
    tz: dict[str, Any],
    closes: np.ndarray,
    temp: np.ndarray,
    dim_q: np.ndarray,
    above_ma5: bool,
    ma5_gt_ma13: bool,
    eval_idx: int,
    near_resist_pct: float | None = None,
) -> dict[str, Any]:
    """
    全站唯一的交易区间与动作定性函数（首屏、象限、信号图、全量表 100% 共享）：
    严格区分 5 档：
    - buy_ready : 真在绿色建仓带 [bl, bu] 内 + 站上 MA5 + 未失效锁定 -> 可分批建仓
    - oversold_try : 已跌穿建仓带下沿 (c < bl) + 站上 MA5 -> 深度超跌，仅轻仓试错，等收复下沿确认
    - buy_wait  : 在建仓带内或下沿以下，但低于 MA5 或处于失效锁定 -> 先观察，等站上 MA5 / 解锁
    - hold      : 处于绿带与红带之间 -> 持有观望区
    - sell      : 冲入红带或过热拥挤 -> 减仓区（别追高）
    """
    c = float(closes[eval_idx]) if np.isfinite(closes[eval_idx]) else None
    bl = float(tz["buy_lower"][eval_idx]) if np.isfinite(tz["buy_lower"][eval_idx]) else None
    bu = float(tz["buy_upper"][eval_idx]) if np.isfinite(tz["buy_upper"][eval_idx]) else None
    sl = float(tz["sell_lower"][eval_idx]) if np.isfinite(tz["sell_lower"][eval_idx]) else None
    su = float(tz["sell_upper"][eval_idx]) if np.isfinite(tz["sell_upper"][eval_idx]) else None
    mid = float(tz["ma120"][eval_idx]) if np.isfinite(tz["ma120"][eval_idx]) else None
    t_val = float(temp[eval_idx]) if np.isfinite(temp[eval_idx]) else 50.0
    q_val = float(dim_q[eval_idx]) if np.isfinite(dim_q[eval_idx]) else 50.0
    is_locked = bool(tz["locked_after_fail"][eval_idx])

    if c is None or bl is None or bu is None or sl is None:
        return {
            "zone_key": "unknown",
            "zone_label": "区间数据不足",
            "zone_cls": "z-neutral",
            "can_trade": False,
            "action_short": "观望",
            "plain_desc": "历史数据不足以划定建仓/减仓带。",
            "next_confirm": "--",
            "fail_line": "--",
            "bounds": {},
        }

    is_sell = (c >= sl) or (t_val >= 72.0) or (q_val >= 82.0)
    below_band = c < bl
    in_band = (bl <= c <= bu)

    if is_sell:
        if c >= sl:
            desc = f"行业指数 {c:,.0f} 已进入红色减仓带（{sl:,.0f}~{su:,.0f}），适合分批兑现，不追高。"
        else:
            desc = f"行业指数 {c:,.0f} 虽未到红带，但温度/拥挤度已过热（拥挤 {q_val:.0f} / 温度 {t_val:.0f}），归入减仓防守区。"
        zone_key, zone_label, zone_cls, can_trade, act = "sell", "🔴 减仓区", "z-hot", False, "分批减仓 / 别追高"
        next_c = f"等拥挤度回落至 70 以下或回踩至 {mid:,.0f} 附近再看" if mid else "等降温回踩"
        fail_l = f"跌破 5 日线即加快兑现"
    elif below_band:
        gap_pct = abs((c / bl - 1.0) * 100.0)
        if above_ma5 and (not is_locked):
            desc = f"行业指数 {c:,.0f} 低于建仓带下沿 {bl:,.0f}（低 {gap_pct:.1f}%），属深度超跌修复且刚站上 5 日线；仅宜轻仓试错，真正加仓等收复 {bl:,.0f}。"
            zone_key, zone_label, zone_cls, can_trade, act = "oversold_try", "🟣 深度超跌 · 轻仓试错", "z-ice", True, "轻仓试错 / 等收复下沿"
            next_c = f"收盘重新站回建仓带下沿 {bl:,.0f}（且 MA5 上穿 MA13）"
            fail_l = f"再次收盘跌破 5 日线即撤销试错"
        else:
            lock_txt = "（前次低位试错已失效锁定）" if is_locked else "（仍在 5 日线下方）"
            desc = f"行业指数 {c:,.0f} 跌穿建仓带下沿 {bl:,.0f}{lock_txt}，禁止盲目接飞刀，等止跌收复再看。"
            zone_key, zone_label, zone_cls, can_trade, act = "buy_wait", "🟡 超跌观察 · 暂不买", "z-warm", False, "暂不买 / 等收复"
            next_c = f"站稳 MA13 且收回建仓带下沿 {bl:,.0f} 上方"
            fail_l = "未开仓，继续等待确认"
    elif in_band:
        if above_ma5 and (not is_locked):
            res_hint = f"（注意第一道技术压力约 +{near_resist_pct}%）" if near_resist_pct else ""
            desc = f"行业指数 {c:,.0f} 正处于绿色建仓带（{bl:,.0f}~{bu:,.0f}）且站上 5 日线{res_hint}，属于合规分批建仓区。"
            zone_key, zone_label, zone_cls, can_trade, act = "buy_ready", "🟢 建仓区 · 可分批买", "z-cool", True, "可分批建仓"
            next_c = "若 MA5 上穿 MA13 且放量，可按计划加下一笔" if not ma5_gt_ma13 else "MA5 已在 MA13 上方，沿 5 日线持有"
            fail_l = f"收盘跌破 5 日线或跌穿建仓带下沿 {bl:,.0f} 停止加仓"
        else:
            why_w = "前次买点失效锁定中，需站上 MA13 解锁" if is_locked else "收盘仍在 5 日线下方"
            desc = f"行业指数 {c:,.0f} 已进入绿色建仓带（{bl:,.0f}~{bu:,.0f}），但{why_w}，先放自选等确认。"
            zone_key, zone_label, zone_cls, can_trade, act = "buy_wait", "🟡 建仓区 · 等确认", "z-warm", False, "等站上5日线/解锁"
            next_c = "重新站上 5 日线（若已锁定则需站上 MA13）"
            fail_l = "未触发，继续观察"
    else:
        desc = f"行业指数 {c:,.0f} 位于绿带（≤{bu:,.0f}）与红带（≥{sl:,.0f}）之间的中性区；手里有的沿 5 日线拿，空仓不急着追。"
        zone_key, zone_label, zone_cls, can_trade, act = "hold", "⚪ 持有观望区", "z-neutral", False, "持有 / 不追高"
        next_c = f"回踩绿色建仓带（≤{bu:,.0f}）再考虑新买"
        fail_l = "持仓跌破 5 日线考虑减仓"

    return {
        "zone_key": zone_key,
        "zone_label": zone_label,
        "zone_cls": zone_cls,
        "can_trade": can_trade,
        "is_locked": is_locked,
        "action_short": act,
        "plain_desc": desc,
        "next_confirm": next_c,
        "fail_line": fail_l,
        "bounds": {
            "buy_lower": round(bl, 2),
            "buy_upper": round(bu, 2),
            "mid": round(mid, 2) if mid else None,
            "sell_lower": round(sl, 2),
            "sell_upper": round(su, 2),
        },
    }
