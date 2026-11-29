"""
贴合用户个人交易模式的「中期持仓计划引擎 v3.0」：
1. 6 项直接可核验的市场广度指标（MA30线上占比、20日新低占比、成交活跃度、前5%拥挤度、涨跌停强弱、上涨成交额占比）
2. 0%~100% 量化仓位参考档位（分母：可投资股票资金）+ 升级条件 + 失效/降仓条件 + 已持仓/未持仓分开建议
3. MA5 独立新介入约束 + MA5/MA13 金叉与间隔 + 日/周 MACD (12/26/9)
4. 行业四角色分层（市场主线 / 强势轮动 / 趋势修复 / 暂且回避，权重：趋势40%+资金30%+位置20%+短期10%）
5. 周期波段快捷关注组（有色金属、基础化工）
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import pandas as pd

USER_FOCUS_SECTORS = ["有色金属", "基础化工"]


# ---------------------------------------------------------------------------
# 技术纪律计算：MA5 / MA13 / MA60 + 日/周 MACD (12/26/9)
# ---------------------------------------------------------------------------

def _ema(arr: np.ndarray, span: int) -> np.ndarray:
    s = pd.Series(arr, dtype=np.float64)
    return s.ewm(span=span, adjust=False, min_periods=span).mean().to_numpy(dtype=np.float64)


def _macd_hist(arr: np.ndarray) -> np.ndarray:
    """标准 MACD (12, 26, 9) 柱状图 = 2 * (DIF - DEA)"""
    ema12 = _ema(arr, 12)
    ema26 = _ema(arr, 26)
    dif = ema12 - ema26
    dea = pd.Series(dif, dtype=np.float64).ewm(span=9, adjust=False, min_periods=9).mean().to_numpy(dtype=np.float64)
    return 2.0 * (dif - dea)


def _macd_ok_at(hist: np.ndarray, idx: int) -> tuple[bool, str]:
    """红柱，或当前柱与前一柱均为负值且当前柱更接近零。"""
    if idx < 1 or idx >= len(hist):
        return False, "数据不足"
    cur, prev = hist[idx], hist[idx - 1]
    if not (np.isfinite(cur) and np.isfinite(prev)):
        return False, "数据不足"
    if cur > 0:
        return True, "红柱"
    if cur < 0 and prev < 0 and cur > prev:
        return True, "绿柱缩短"
    return False, "绿柱走弱"


def compute_tech_discipline(
    dates: list[str], closes: np.ndarray, eval_idx: int
) -> dict[str, Any]:
    """
    严格按交易手册第 4 节计算截至 eval_idx 的客观技术条件：
    - 收盘价 vs MA5（独立新介入约束）
    - MA5 / MA13 当日新金叉及与上次死叉间隔 > 3 个交易日
    - 日线 MACD & 周线 MACD（红柱或负柱缩短）
    同时返回 MA5/MA13/MA60 数组供图表绘制。
    """
    n = len(closes)
    s = pd.Series(closes, dtype=np.float64)
    ma5 = s.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float64)
    ma13 = s.rolling(13, min_periods=13).mean().to_numpy(dtype=np.float64)
    ma60 = s.rolling(60, min_periods=60).mean().to_numpy(dtype=np.float64)

    c = closes[eval_idx]
    m5 = ma5[eval_idx]
    m13 = ma13[eval_idx]
    m60 = ma60[eval_idx]

    above_ma5 = bool(np.isfinite(c) and np.isfinite(m5) and c > m5)
    above_ma60 = bool(np.isfinite(c) and np.isfinite(m60) and c > m60)
    ma5_gt_ma13 = bool(np.isfinite(m5) and np.isfinite(m13) and m5 > m13)

    # 检查当日新金叉及距上次死叉间隔 > 3 交易日
    new_golden = False
    gap_gt_3 = False
    if eval_idx >= 5 and np.isfinite(ma5[eval_idx - 1]) and np.isfinite(ma13[eval_idx - 1]):
        if ma5[eval_idx - 1] <= ma13[eval_idx - 1] and ma5_gt_ma13:
            new_golden = True
            # 往回找上次死叉（MA5 从 >MA13 跌到 <=MA13 的那一天）
            dead_idx = -1
            for k in range(eval_idx - 1, 0, -1):
                if np.isfinite(ma5[k]) and np.isfinite(ma13[k]) and np.isfinite(ma5[k - 1]) and np.isfinite(ma13[k - 1]):
                    if ma5[k - 1] > ma13[k - 1] and ma5[k] <= ma13[k]:
                        dead_idx = k
                        break
            if dead_idx >= 0 and (eval_idx - dead_idx - 1) > 3:
                gap_gt_3 = True

    # 日线 MACD
    d_hist = _macd_hist(closes[: eval_idx + 1])
    d_macd_ok, d_macd_lbl = _macd_ok_at(d_hist, len(d_hist) - 1)

    # 周线 MACD（按 ISO 周聚合截至 eval_idx，未完本周标注暂态）
    sub_dates = dates[: eval_idx + 1]
    iso_weeks = [dt.date(int(d[:4]), int(d[4:6]), int(d[6:8])).isocalendar()[:2] for d in sub_dates]
    w_ends = [i for i in range(len(sub_dates)) if i == len(sub_dates) - 1 or iso_weeks[i] != iso_weeks[i + 1]]
    w_closes = np.array([closes[i] for i in w_ends], dtype=np.float64)
    w_hist = _macd_hist(w_closes) if len(w_closes) >= 35 else np.array([])
    w_macd_ok, w_macd_lbl = _macd_ok_at(w_hist, len(w_hist) - 1) if len(w_hist) >= 2 else (False, "数据不足")

    last_wd = dt.date(int(sub_dates[-1][:4]), int(sub_dates[-1][4:6]), int(sub_dates[-1][6:8])).weekday()
    w_provisional = last_wd < 4

    formal_match = bool(new_golden and gap_gt_3 and d_macd_ok and w_macd_ok)

    if not above_ma5:
        status = "低于MA5"
        status_cls = "z-hot"
        brief = f"收盘低于MA5（按纪律不建议新介入）· 日MACD{d_macd_lbl} / 周MACD{w_macd_lbl}"
    elif formal_match:
        status = "正式触发金叉"
        status_cls = "z-cool"
        brief = f"站上MA5 · MA5/13新金叉 · 日MACD{d_macd_lbl} / 周MACD{w_macd_lbl}"
    elif ma5_gt_ma13 and d_macd_ok and w_macd_ok:
        status = "站上MA5·双MACD多头"
        status_cls = "z-cool"
        brief = f"站上MA5且MA5>MA13 · 日MACD{d_macd_lbl} / 周MACD{w_macd_lbl}"
    elif d_macd_ok or w_macd_ok:
        status = "站上MA5·MACD修复中"
        status_cls = "z-ice"
        brief = f"已站上MA5 · 日MACD{d_macd_lbl} / 周MACD{w_macd_lbl}"
    else:
        status = "站上MA5·动能偏弱"
        status_cls = "z-neutral"
        brief = f"站上MA5但日周MACD仍偏弱"

    return {
        "above_ma5": above_ma5,
        "above_ma60": above_ma60,
        "ma5_gt_ma13": ma5_gt_ma13,
        "new_golden_cross": new_golden,
        "formal_match": formal_match,
        "daily_macd_ok": d_macd_ok,
        "daily_macd_label": d_macd_lbl,
        "weekly_macd_ok": w_macd_ok,
        "weekly_macd_label": w_macd_lbl + ("(本周暂态)" if w_provisional and w_macd_lbl != "数据不足" else ""),
        "status": status,
        "status_cls": status_cls,
        "brief": brief,
        "ma5_val": round(float(m5), 2) if np.isfinite(m5) else None,
        "ma13_val": round(float(m13), 2) if np.isfinite(m13) else None,
        "ma60_val": round(float(m60), 2) if np.isfinite(m60) else None,
        "_ma5_arr": ma5,
        "_ma13_arr": ma13,
        "_ma60_arr": ma60,
    }


# ---------------------------------------------------------------------------
# 6 项直接可核验的市场指标分析（严格按手册 5.2 节）
# ---------------------------------------------------------------------------

def _pct_rank_in_window(arr: np.ndarray, idx: int, win: int) -> float | None:
    val = arr[idx]
    if not np.isfinite(val):
        return None
    sub = arr[max(0, idx - win + 1) : idx + 1]
    sub = sub[np.isfinite(sub)]
    if len(sub) < 5:
        return None
    return round(float((np.sum(sub < val) + 0.5 * np.sum(sub == val)) / len(sub) * 100.0), 0)


def _mean_in_window(arr: np.ndarray, idx: int, win: int) -> float | None:
    sub = arr[max(0, idx - win + 1) : idx + 1]
    sub = sub[np.isfinite(sub)]
    if len(sub) == 0:
        return None
    return round(float(np.mean(sub)), 1)


def compute_six_direct_metrics(breadth_df: pd.DataFrame, dates: list[str], eval_idx: int) -> list[dict[str, Any]]:
    date_index = pd.Index(dates, name="trade_date")
    bdf = breadth_df.set_index("trade_date").reindex(date_index)

    ma30 = bdf["above_ma30_pct"].to_numpy(dtype=np.float64) if "above_ma30_pct" in bdf.columns else np.full(len(dates), np.nan)
    low20 = bdf["low20_pct"].to_numpy(dtype=np.float64) if "low20_pct" in bdf.columns else np.full(len(dates), np.nan)
    top5 = bdf["top5_amount_pct"].to_numpy(dtype=np.float64) if "top5_amount_pct" in bdf.columns else np.full(len(dates), np.nan)
    up_amt = bdf["up_amount_pct"].to_numpy(dtype=np.float64) if "up_amount_pct" in bdf.columns else np.full(len(dates), np.nan)
    tot_amt = bdf["total_amount"].to_numpy(dtype=np.float64)
    lu = bdf["limit_up_count"].to_numpy(dtype=np.float64)
    ld = bdf["limit_down_count"].to_numpy(dtype=np.float64)

    # 市场成交活跃度 = 当日全 A 成交额 ÷ 含当日最近 20 日均额 × 100%
    ma20_amt = pd.Series(tot_amt).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float64)
    activity = np.where(np.isfinite(tot_amt) & np.isfinite(ma20_amt) & (ma20_amt > 0), tot_amt / ma20_amt * 100.0, np.nan)

    # 涨跌停强弱 = 涨停 ÷ (涨停 + 跌停) × 100%（用 np.divide 避免零除 warning）
    lim_tot = lu + ld
    lim_str = np.full(len(dates), np.nan, dtype=np.float64)
    lim_valid = np.isfinite(lu) & np.isfinite(ld) & (lim_tot > 0)
    lim_str[lim_valid] = lu[lim_valid] / lim_tot[lim_valid] * 100.0

    # 计算本周（近 5 个交易日）放量普涨持续天数，避免把单日异动误读成整周趋势
    w_start = max(0, eval_idx - 4)
    strong_days = 0
    low_calm_days = 0
    valid_days = 0
    for k in range(w_start, eval_idx + 1):
        if np.isfinite(activity[k]) and np.isfinite(up_amt[k]):
            valid_days += 1
            if activity[k] >= 110.0 and up_amt[k] >= 60.0:
                strong_days += 1
        if np.isfinite(low20[k]) and low20[k] <= 5.0:
            low_calm_days += 1

    def pack(
        key: str,
        name: str,
        arr: np.ndarray,
        unit: str,
        judge_fn,
        desc: str,
    ) -> dict[str, Any]:
        val = round(float(arr[eval_idx]), 1) if np.isfinite(arr[eval_idx]) else None
        tag, cls = judge_fn(val) if val is not None else ("待补数据", "z-neutral")
        return {
            "key": key,
            "name": name,
            "value": val,
            "unit": unit,
            "tag": tag,
            "cls": cls,
            "w1_avg": _mean_in_window(arr, eval_idx, 5),
            "m1_avg": _mean_in_window(arr, eval_idx, 20),
            "y1_pct": _pct_rank_in_window(arr, eval_idx, 250),
            "desc": desc,
        }

    return [
        pack(
            "ma30_pct",
            "MA30 线上个股占比",
            ma30,
            "%",
            lambda v: ("趋势广度偏强", "z-cool") if v >= 55 else (("广度偏弱", "z-ice") if v <= 30 else ("中性分化", "z-neutral")),
            "复权可比价高于 30 日线的股票比例",
        ),
        pack(
            "low20_pct",
            "20 日新低个股占比",
            low20,
            "%",
            lambda v: ("抛压明显收敛", "z-cool") if v <= 3.5 else (("新低扩散偏弱", "z-hot") if v >= 12 else ("局部承压", "z-warm")),
            "创 20 日新低的股票比例（越低越安全）",
        ),
        pack(
            "activity",
            "市场成交活跃度",
            activity,
            "%",
            lambda v: ("放量活跃", "z-cool") if v >= 115 else (("缩量观望", "z-ice") if v <= 85 else ("量能平稳", "z-neutral")),
            "当日全 A 成交额 ÷ 近 20 日均额",
        ),
        pack(
            "top5_crowding",
            "前 5% 成交拥挤度",
            top5,
            "%",
            lambda v: ("资金高度抱团", "z-hot") if v >= 45 else (("资金分散均衡", "z-cool") if v <= 34 else ("集中度适中", "z-neutral")),
            "成交额前 5% 股票占全市场成交比例",
        ),
        pack(
            "limit_strength",
            "涨跌停强弱",
            lim_str,
            "%",
            lambda v: ("短线情绪偏强", "z-cool") if v >= 75 else (("情绪偏冷", "z-hot") if v <= 40 else ("情绪一般", "z-neutral")),
            "涨停家数 ÷ (涨停 + 跌停)",
        ),
        pack(
            "up_amount_pct",
            "上涨成交额占比",
            up_amt,
            "%",
            lambda v: ("上涨股成交占优", "z-cool") if v >= 62 else (("下跌股成交占优", "z-hot") if v <= 38 else ("多空拉锯", "z-neutral")),
            f"上涨股票成交额占全市场总成交比例（近{valid_days}日内有{strong_days}天同时放量普涨）",
        ),
    ]


# ---------------------------------------------------------------------------
# 0%~100% 量化仓位参考引擎（周度采用整周均值防单日失真，明确区分总仓上限与本周试探额度）
# ---------------------------------------------------------------------------

def compute_position_plan(
    temp: float | None,
    six_metrics: list[dict[str, Any]],
    hs300_tech: dict[str, Any],
    hs300_levels: dict[str, Any],
    ignited_count: int,
    is_weekly: bool = True,
) -> dict[str, Any]:
    # 周度冻结模式使用 5 日均值（w1_avg）定总仓上限，防止周五一根阳线把周度仓位从 0% 直接拉到 80%
    pick_field = "w1_avg" if is_weekly else "value"
    m_used = {m["key"]: (m.get(pick_field) if m.get(pick_field) is not None else m.get("value")) for m in six_metrics}
    m_today = {m["key"]: m.get("value") for m in six_metrics}
    m_w1 = {m["key"]: m.get("w1_avg") for m in six_metrics}

    ma30 = m_used.get("ma30_pct")
    low20 = m_used.get("low20_pct")
    act = m_used.get("activity")
    top5 = m_used.get("top5_crowding")
    up_amt = m_used.get("up_amount_pct")

    # 1. 基础安全边际分（冷热温度决定底仓安全空间）
    t_val = temp if (temp is not None and np.isfinite(temp)) else 50.0
    if t_val <= 20:
        base = 60
    elif t_val <= 40:
        base = 50
    elif t_val < 60:
        base = 40
    elif t_val < 75:
        base = 30
    else:
        base = 10

    pros: list[str] = []
    cons: list[str] = []

    if t_val <= 40:
        pros.append(f"大盘温度 {t_val:.1f} 分（处于偏低安全区）")
    elif t_val >= 70:
        cons.append(f"大盘温度高达 {t_val:.1f} 分（偏热拥挤）")

    # 2. 6 项直接市场指标修正
    if ma30 is not None:
        if ma30 >= 60:
            base += 15
            pros.append(f"MA30线上占比 {ma30}%（趋势覆盖广）")
        elif ma30 >= 45:
            base += 10
            pros.append(f"MA30线上占比 {ma30}%（近半个股走强）")
        elif ma30 <= 25:
            base -= 10
            cons.append(f"MA30线上占比仅 {ma30}%（多数个股仍在中期均线下）")

    if low20 is not None:
        if low20 <= 3.5:
            base += 10
            pros.append(f"20日新低占比收窄至 {low20}%（抛压明显收敛）")
        elif low20 >= 15:
            base -= 20
            cons.append(f"本周5日平均有 {low20}% 股票创20日新低（周五单日虽降至 {m_today.get('low20_pct')}%，持续性待观察）" if is_weekly else f"20日新低占比高达 {low20}%（下跌扩散）")
        elif low20 >= 8:
            base -= 10
            cons.append(f"20日新低占比 {low20}%（抛压尚未完全出清）")

    # 周五单日放量普涨异动（即使周均值还没翻强，也要客观记录在支持证据里，绝不无视政策底大阳线）
    day_act = m_today.get("activity")
    day_up = m_today.get("up_amount_pct")
    day_low20 = m_today.get("low20_pct")
    single_day_surge = bool(day_act is not None and day_up is not None and day_act >= 115 and day_up >= 65 and (day_low20 is not None and day_low20 <= 3.0))

    if act is not None and up_amt is not None:
        if act >= 110 and up_amt >= 60:
            base += 15
            pros.append(f"成交活跃度 {act}% 且上涨股成交占比 {up_amt}%（放量修复）")
        elif act <= 82:
            base -= 5
            cons.append(f"成交活跃度偏淡（{act}%）")
    if is_weekly and single_day_surge:
        pros.insert(0, f"最新交易日放量普涨（活跃度 {day_act}%、上涨股成交占 {day_up}%、新低骤降至 {day_low20}%）")

    # 3. 技术纪律修正（MA5 + MA13 + 日周 MACD）
    if hs300_tech["above_ma5"]:
        base += 10
        if hs300_tech["ma5_gt_ma13"] and hs300_tech["daily_macd_ok"] and hs300_tech["weekly_macd_ok"]:
            base += 15
            pros.append("沪深300站上MA5且MA5>MA13、日周MACD共振")
        elif hs300_tech["daily_macd_ok"] and hs300_tech["weekly_macd_ok"]:
            base += 10
            pros.append("沪深300重回MA5上方，日周MACD绿柱缩短")
            if not hs300_tech["ma5_gt_ma13"]:
                cons.append("沪深300的5日线仍低于13日线，尚属初期修复")
        else:
            pros.append("沪深300已站上MA5")
    else:
        base -= 15
        cons.append("沪深300收盘低于MA5（按纪律不建议新介入）")

    # 4. 极端过热 / 拥挤硬上限保护
    hard_cap = 100
    if t_val >= 80:
        hard_cap = 20
        cons.insert(0, "大盘进入80分以上极热区，触发风控上限")
    elif t_val >= 70:
        hard_cap = 40
        cons.insert(0, "大盘进入70分以上偏热区，限制总仓上限")
    if top5 is not None and top5 >= 48 and low20 is not None and low20 >= 10:
        hard_cap = min(hard_cap, 30)
        cons.insert(0, "前5%股票极端抱团且新低扩散")

    target = int(round(max(0, min(hard_cap, base)) / 10.0) * 10)
    sup = hs300_levels.get("support")
    res = hs300_levels.get("resistance")

    # 明确区分“总仓上限 target”与“本周允许新增试探额度 new_add_pct”
    if not hs300_tech["above_ma5"] or t_val >= 70:
        new_add_pct = 0
    elif hs300_tech["ma5_gt_ma13"] and target >= 60:
        new_add_pct = 20
    elif single_day_surge or target >= 40:
        new_add_pct = 15  # 政策底/首日放量修复：允许空仓先上 10%~20% 试错底仓，绝不盲目满仓也不踏空！
    else:
        new_add_pct = 10

    if t_val >= 75:
        stage, stage_cls = "高位过热 · 逢高降仓", "z-hot"
    elif target >= 70 and hs300_tech["ma5_gt_ma13"]:
        stage, stage_cls = "趋势确立 · 积极持有", "z-cool"
    elif target >= 40 and hs300_tech["above_ma5"]:
        stage, stage_cls = "低位初期修复 · 控节奏试错", "z-ice"
    elif hs300_tech["above_ma5"]:
        stage, stage_cls = "弱势反弹 · 轻仓观察", "z-warm"
    else:
        stage, stage_cls = "低于5日线 · 防守观望", "z-hot"

    ma5_str = f"{hs300_tech['ma5_val']:.0f}" if hs300_tech.get("ma5_val") else "5日线"
    sup_str = f"{sup:.0f}" if sup else "下方支撑"
    res_str = f"{res:.0f}" if res else "上方压力"

    upgrade_cond = f"大盘连续稳在5日线（{ma5_str}）上方、5日线上穿13日线，且整周20日新低均占比降到 8% 以下，再把总仓上限上调 10%~20%。"
    downgrade_cond = f"收盘重新跌破5日线（{ma5_str}）或下方支撑（{sup_str}），且20日新低占比重回 10% 以上，本轮修复判断失效，立即降仓。"

    if hs300_tech["above_ma5"]:
        if_holding = f"已有仓位不超过 {target}%（分母：可投资股票资金）可先拿住观察，不因单日长阳盲目追满；高拥挤持仓趁涨减。"
        if_empty = (
            f"刚出现放量修复，未持仓可先小步试探 {new_add_pct}% 左右底仓（只在下方绿带或试错名单内看图挑），等连续站稳再加。"
            if new_add_pct > 0
            else "暂不开新仓，等趋势更明确。"
        )
    else:
        if_holding = f"总仓位控在 {target}% 以内，优先减掉跌破5日线或高位拥挤的持仓。"
        if_empty = f"大盘低于5日线，按纪律暂不新介入，等重新站回 {ma5_str} 上方再动手。"

    return {
        "target_pct": target,
        "new_add_pct": new_add_pct,
        "denominator": "可投资股票资金（非杠杆总资金）",
        "stage": stage,
        "stage_cls": stage_cls,
        "best_pro": pros[0] if pros else "市场估值与情绪整体温和",
        "best_con": cons[0] if cons else "暂无明显系统性负面压制",
        "reasons": (pros + cons)[:4],
        "upgrade_cond": upgrade_cond,
        "downgrade_cond": downgrade_cond,
        "if_holding": if_holding,
        "if_empty": if_empty,
    }


# ---------------------------------------------------------------------------
# 行业四角色分类（严格按手册第 6 节权重：趋势40% + 资金30% + 位置20% + 短期10%）
# ---------------------------------------------------------------------------

def score_and_classify_sector(
    name: str,
    closes: np.ndarray,
    amounts: np.ndarray,
    hs300_closes: np.ndarray,
    temp: float | None,
    q_val: float | None,
    tech: dict[str, Any],
    levels: dict[str, Any],
    is_ignited: bool,
    eval_idx: int,
) -> dict[str, Any]:
    # 1. 趋势分 (40%)
    trend_s = 30.0
    if tech["above_ma5"]:
        trend_s += 25.0
    if tech["ma5_gt_ma13"]:
        trend_s += 15.0
    if tech["above_ma60"]:
        trend_s += 10.0
    if tech["daily_macd_ok"]:
        trend_s += 10.0
    if tech["weekly_macd_ok"]:
        trend_s += 10.0
    trend_s = min(100.0, trend_s)

    # 2. 资金持续性分 (30%)：近 5 日均成交额 vs 近 20 日 & 60 日均成交额 + 放量延续度
    fund_s = 50.0
    if eval_idx >= 60:
        a5 = np.nanmean(amounts[eval_idx - 4 : eval_idx + 1])
        a20 = np.nanmean(amounts[eval_idx - 19 : eval_idx + 1])
        a60 = np.nanmean(amounts[eval_idx - 59 : eval_idx + 1])
        if np.isfinite(a5) and np.isfinite(a20) and np.isfinite(a60) and a20 > 0 and a60 > 0:
            r5_20 = a5 / a20
            r20_60 = a20 / a60
            fund_s = 50.0 + np.clip((r5_20 - 1.0) * 80.0, -25.0, 30.0) + np.clip((r20_60 - 1.0) * 50.0, -15.0, 20.0)
    if is_ignited:
        fund_s = min(100.0, fund_s + 12.0)

    # 3. 技术位置分 (20%)：不过热 + 贴近支撑或处于 15~55 舒适区得分高，过热扣分
    t_val = temp if (temp is not None and np.isfinite(temp)) else 50.0
    if t_val <= 45:
        pos_s = 85.0 - abs(t_val - 28.0) * 0.6
    elif t_val <= 65:
        pos_s = 60.0 - (t_val - 45.0) * 1.2
    else:
        pos_s = max(5.0, 35.0 - (t_val - 65.0) * 1.2)
    if levels.get("near_support"):
        pos_s = min(100.0, pos_s + 10.0)

    # 4. 短期表现分 (10%)：近 5 日 & 20 日相对沪深 300 超额
    short_s = 50.0
    if eval_idx >= 20 and np.isfinite(closes[eval_idx]) and np.isfinite(closes[eval_idx - 20]) and closes[eval_idx - 20] > 0:
        r20 = (closes[eval_idx] / closes[eval_idx - 20] - 1.0) * 100.0
        h20 = (hs300_closes[eval_idx] / hs300_closes[eval_idx - 20] - 1.0) * 100.0 if hs300_closes[eval_idx - 20] > 0 else 0.0
        rel20 = r20 - h20
        r5 = (closes[eval_idx] / closes[eval_idx - 5] - 1.0) * 100.0 if closes[eval_idx - 5] > 0 else 0.0
        short_s = float(np.clip(50.0 + rel20 * 3.0 + r5 * 2.5, 5.0, 100.0))

    total_score = round(0.40 * trend_s + 0.30 * fund_s + 0.20 * pos_s + 0.10 * short_s, 1)

    # 归类为 4 种市场角色
    is_overheated = (t_val >= 70.0) or (q_val is not None and q_val >= 80.0)
    if is_overheated:
        role_key, role_label, role_cls = "avoid", "暂且回避（过热拥挤）", "z-hot"
        if_hold = "已持仓留意高位分歧，跌破MA5分批兑现"
        if_empty = "拥挤度高，未持仓不建议追高"
    elif (not tech["above_ma5"]) and (not tech["above_ma60"]) and (not tech["daily_macd_ok"]):
        role_key, role_label, role_cls = "avoid", "暂且回避（趋势走弱）", "z-hot"
        if_hold = "趋势偏弱，跌破关键支撑注意减仓"
        if_empty = "低于MA5且动能偏弱，按纪律不介入"
    elif tech["above_ma5"] and total_score >= 66.0 and fund_s >= 55.0 and tech["daily_macd_ok"]:
        role_key, role_label, role_cls = "mainline", "市场主线", "z-cool"
        if_hold = "主线趋势成立，沿MA5/MA13持有"
        if_empty = "符合站上MA5条件，可结合回踩或看图分批介入"
    elif t_val <= 42.0 and (is_ignited or levels.get("near_support") or (tech["above_ma5"] and tech["daily_macd_ok"])):
        role_key, role_label, role_cls = "repair", "趋势修复", "z-ice"
        if_hold = "低位修复中，守住下方支撑继续观察"
        if_empty = (
            "已站上MA5且处于低位，可轻仓试错关注"
            if tech["above_ma5"]
            else "位置很低但暂低于MA5，先放自选等站上MA5"
        )
    elif tech["above_ma5"] and short_s >= 58.0:
        role_key, role_label, role_cls = "rotation", "强势轮动", "z-warm"
        if_hold = "轮动走强中，注意资金持续性，破MA5止盈"
        if_empty = "偏轮动节奏，只适合轻仓快进或等回踩"
    else:
        role_key, role_label, role_cls = "watch", "中性观察", "z-neutral"
        if_hold = "暂无明显强弱信号，按原持仓纪律跟踪"
        if_empty = "缺少趋势与资金共振，暂观望"

    return {
        "role_key": role_key,
        "role_label": role_label,
        "role_cls": role_cls,
        "score": total_score,
        "sub_scores": {
            "trend": round(trend_s, 0),
            "fund": round(fund_s, 0),
            "pos": round(pos_s, 0),
            "short": round(short_s, 0),
        },
        "is_user_focus": name in USER_FOCUS_SECTORS,
        "if_holding": if_hold,
        "if_empty": if_empty,
    }
