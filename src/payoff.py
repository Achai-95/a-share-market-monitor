"""
中期胜率、盈亏比与综合性价比引擎（v2.0）
遵循 docs/payoff_ranking_design.md 核心算法：
1. 不重叠固定网格（每 H 日采样，open[s+1] -> close[s+H]，扣除双边 0.2% 交易摩擦）
2. 跨市场环境（上行/震荡/下行）加权核估计，避免单周期刻舟求剑
3. Beta(2,2) 贝叶斯收缩胜率 + 不确定区间（而非简单历史红绿占比）
4. 历史条件盈亏分布（U_hist / D_hist）与当前位置结构性赔率（U_struct / D_struct）混合
5. 输出直观的盈亏比（payoff_ratio）、参考胜率区间、典型涨跌空间、以及 0~100 综合性价比分
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

FRICTION_C = 0.001  # 单边千一摩擦
HORIZONS = [20, 60, 120]


def net_return(raw_ret: float) -> float:
    return (1.0 + raw_ret) * (1.0 - FRICTION_C) / (1.0 + FRICTION_C) - 1.0


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    if len(values) == 0:
        return math.nan
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    w_sum = float(np.sum(w))
    if w_sum <= 0:
        return math.nan
    cw = np.cumsum(w) / w_sum
    idx = int(np.searchsorted(cw, q, side="left"))
    idx = min(max(idx, 0), len(v) - 1)
    return float(v[idx])


def compute_regime_series(hs300_closes: np.ndarray) -> np.ndarray:
    """
    0 = 下行, 1 = 震荡, 2 = 上行, -1 = 缺失
    上行: C >= MA120 and MA120 >= MA120.shift(20)
    下行: C < MA120 and MA120 < MA120.shift(20)
    """
    n = len(hs300_closes)
    ma120 = pd.Series(hs300_closes).rolling(120, min_periods=120).mean().to_numpy(dtype=np.float64)
    regime = np.full(n, -1, dtype=np.int32)
    for t in range(140, n):
        c = hs300_closes[t]
        m = ma120[t]
        m20 = ma120[t - 20]
        if not (np.isfinite(c) and np.isfinite(m) and np.isfinite(m20)):
            continue
        if c >= m and m >= m20:
            regime[t] = 2
        elif c < m and m < m20:
            regime[t] = 0
        else:
            regime[t] = 1
    return regime


def compute_ex20_series(closes: np.ndarray, hs300_closes: np.ndarray) -> np.ndarray:
    n = len(closes)
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(20, n):
        c0, c1 = closes[t - 20], closes[t]
        h0, h1 = hs300_closes[t - 20], hs300_closes[t]
        if np.isfinite(c0) and np.isfinite(c1) and np.isfinite(h0) and np.isfinite(h1) and c0 > 0 and h0 > 0:
            out[t] = math.log(c1 / c0) - math.log(h1 / h0)
    return out


def compute_state_matrix(
    dims: dict[str, np.ndarray], closes: np.ndarray, hs300_closes: np.ndarray
) -> np.ndarray:
    """构造 n x 4 状态矩阵: (V/100, P/100, Q/100, clip(ex20/0.15, -1, 1))"""
    n = len(closes)
    ex20 = compute_ex20_series(closes, hs300_closes)
    mat = np.full((n, 4), np.nan, dtype=np.float64)
    mat[:, 0] = dims["V"] / 100.0
    mat[:, 1] = dims["P"] / 100.0
    mat[:, 2] = dims["Q"] / 100.0
    valid_ex = np.isfinite(ex20)
    mat[valid_ex, 3] = np.clip(ex20[valid_ex] / 0.15, -1.0, 1.0)
    return mat


def compute_structural_payoff(
    closes: np.ndarray,
    pb: np.ndarray,
    x_rank: float,
    horizon: int,
) -> tuple[float | None, float | None]:
    """
    第 3 节结构性赔率估算：
    根据最近 756 日 PB 对数与 log(C/MA120) 历史中位数/10分位，以及近 60 日实现波动率，
    估算 H 交易日内的结构性向上修复空间 U_struct 与下行风险底线 D_struct。
    """
    n = len(closes)
    t = n - 1
    if t < 260 or not np.isfinite(closes[t]) or closes[t] <= 0:
        return None, None

    ma120 = pd.Series(closes).rolling(120, min_periods=120).mean().to_numpy(dtype=np.float64)
    a_arr = np.full(n, np.nan, dtype=np.float64)
    valid_a = np.isfinite(closes) & np.isfinite(ma120) & (closes > 0) & (ma120 > 0)
    a_arr[valid_a] = np.log(closes[valid_a] / ma120[valid_a])

    pb_log = np.full(n, np.nan, dtype=np.float64)
    valid_pb = np.isfinite(pb) & (pb > 0)
    pb_log[valid_pb] = np.log(pb[valid_pb])

    # 近 60 日日对数收益波动率
    log_c = np.where(np.isfinite(closes) & (closes > 0), np.log(closes), np.nan)
    daily_lr = np.diff(log_c[max(0, t - 60) : t + 1])
    daily_lr = daily_lr[np.isfinite(daily_lr)]
    if len(daily_lr) < 40:
        return None, None
    sigma = float(np.std(daily_lr, ddof=1) * math.sqrt(horizon))
    if not np.isfinite(sigma) or sigma <= 1e-6:
        return None, None

    s0 = max(0, t - 756)
    a_hist = a_arr[s0:t]
    a_hist = a_hist[np.isfinite(a_hist)]
    l_hist = pb_log[s0:t]
    l_hist = l_hist[np.isfinite(l_hist)]

    if len(a_hist) < 252 or not np.isfinite(a_arr[t]):
        return None, None

    has_pb = (len(l_hist) >= 252) and np.isfinite(pb_log[t])
    h_disc = 1.0 - math.exp(-horizon / 120.0)
    x_adj = 1.0 + 0.25 * (0.5 - (x_rank if np.isfinite(x_rank) else 0.5))

    a_up = max(0.0, float(np.median(a_hist)) - float(a_arr[t]))
    a_dn = max(0.0, float(a_arr[t]) - float(np.percentile(a_hist, 10)))

    if has_pb:
        l_up = max(0.0, float(np.median(l_hist)) - float(pb_log[t]))
        l_dn = max(0.0, float(pb_log[t]) - float(np.percentile(l_hist, 10)))
        u_log = h_disc * (0.55 * l_up + 0.45 * a_up) * x_adj
        d_log = max(h_disc * (0.55 * l_dn + 0.45 * a_dn), 1.28 * sigma, 0.01)
    else:
        u_log = h_disc * a_up * x_adj
        d_log = max(h_disc * a_dn, 1.28 * sigma, 0.01)

    u_struct = max(0.0, net_return(math.expm1(min(u_log, 1.65 * sigma))))
    d_struct = -net_return(math.expm1(-d_log))
    return float(u_struct), float(max(d_struct, 0.01))


def _compute_pool_weights(
    grid_days: list[int],
    records_by_day: dict[int, list[tuple[float, float]]],
    regime: np.ndarray,
    cur_regime: int,
) -> tuple[np.ndarray, np.ndarray, float, int, int, bool]:
    """
    records_by_day[s] = [(k_i, R_i), ...]
    按环境重加权（当前环境 1/2，另两种各 1/4），同日多对象内部归一化，日期总权重取正 k 均值。
    返回: (returns_arr, weights_arr, n_eff, n_dates, n_regimes, has_cur_regime)
    """
    # 统计每个有效日期的 (day_weight_raw, regime, normalized_items)
    day_entries: dict[int, list[tuple[int, float, list[tuple[float, float]]]]] = {0: [], 1: [], 2: []}
    for s in grid_days:
        items = records_by_day.get(s)
        if not items:
            continue
        reg = int(regime[s])
        if reg not in (0, 1, 2):
            continue
        ks = [x[0] for x in items if x[0] > 0]
        if not ks:
            continue
        sum_k = sum(ks)
        mean_k = sum_k / len(ks)
        norm_items = [(k / sum_k, r) for k, r in items if k > 0]
        day_entries[reg].append((s, mean_k, norm_items))

    avail_regs = [r for r in (0, 1, 2) if len(day_entries[r]) > 0]
    if not avail_regs:
        return np.array([]), np.array([]), 0.0, 0, 0, False

    has_cur = cur_regime in avail_regs
    raw_pi = {r: (0.5 if r == cur_regime else 0.25) for r in avail_regs}
    pi_sum = sum(raw_pi.values())
    pi = {r: raw_pi[r] / pi_sum for r in avail_regs}

    rets: list[float] = []
    ws: list[float] = []
    day_ws: list[float] = []

    for r in avail_regs:
        entries = day_entries[r]
        tot_day_k = sum(e[1] for e in entries)
        if tot_day_k <= 0:
            continue
        for _, dk, norm_items in entries:
            w_d = pi[r] * (dk / tot_day_k)
            day_ws.append(w_d)
            for inner_w, ret_val in norm_items:
                ws.append(w_d * inner_w)
                rets.append(ret_val)

    if not ws:
        return np.array([]), np.array([]), 0.0, 0, 0, False

    ws_arr = np.array(ws, dtype=np.float64)
    ws_arr /= np.sum(ws_arr)
    day_ws_arr = np.array(day_ws, dtype=np.float64)
    day_ws_arr /= np.sum(day_ws_arr)
    n_eff = float(1.0 / np.sum(day_ws_arr ** 2))
    return (
        np.array(rets, dtype=np.float64),
        ws_arr,
        n_eff,
        len(day_ws),
        len(avail_regs),
        has_cur,
    )


def evaluate_family_payoff(
    items: list[dict[str, Any]],
    hs300_closes: np.ndarray,
    regime: np.ndarray,
    is_overview_included: bool = False,
) -> dict[str, dict[str, Any]]:
    """
    对同一族（宽基族或 31 行业族）统一计算所有标的在 20/60/120 日的：
    - 跨周期相似环境胜率与 80% 不确定区间
    - 历史条件分布 U_hist / D_hist + 当前结构性赔率 U_struct / D_struct
    - 混合盈亏比 payoff_ratio 与 0~100 综合性价比分 risk_reward_score
    每个 item 需包含: key, opens, closes, pb, dims
    """
    n = len(hs300_closes)
    t = n - 1
    cur_regime = int(regime[t]) if t >= 0 else 1
    if cur_regime not in (0, 1, 2):
        cur_regime = 1

    b_vec = np.array([0.25, 0.25, 0.25, 0.60], dtype=np.float64)

    # 预计算每个标的的状态矩阵与横截面估值排名 x
    state_mats: dict[str, np.ndarray] = {}
    v_today: dict[str, float] = {}
    for it in items:
        key = it["key"]
        state_mats[key] = compute_state_matrix(it["dims"], it["closes"], hs300_closes)
        v_val = it["dims"]["V"][t]
        if np.isfinite(v_val):
            v_today[key] = float(v_val)

    # 计算同族横截面 V 中位秩（排除 overview 自身）
    peer_v_vals = np.array([v for k, v in v_today.items() if k != "__overview__"], dtype=np.float64)
    x_ranks: dict[str, float] = {}
    for it in items:
        key = it["key"]
        ref_v = v_today.get("000300.SH") if key == "__overview__" else v_today.get(key)
        if ref_v is not None and len(peer_v_vals) >= 4:
            x_ranks[key] = float((np.sum(peer_v_vals < ref_v) + 0.5 * np.sum(peer_v_vals == ref_v)) / len(peer_v_vals))
        else:
            x_ranks[key] = 0.5

    # 预计算每个 H 的不重叠网格净收益表
    results: dict[str, dict[str, Any]] = {it["key"]: {} for it in items}

    for H in HORIZONS:
        # 固定不重叠网格：从 0 开始每隔 H 天，只保留退出日 <= t 且在 t 前 2016 天内
        grid_days = [s for s in range(0, t - H, H) if (t - s) <= 2016]

        # 预计算每个对象在每个网格日的模拟一次入场净收益 R_s = net(close[s+H]/open[s+1] - 1)
        ret_by_obj: dict[str, dict[int, float]] = {}
        for it in items:
            key = it["key"]
            opens = it["opens"]
            closes = it["closes"]
            rmap: dict[int, float] = {}
            for s in grid_days:
                o1 = opens[s + 1] if (s + 1) < n else np.nan
                ch = closes[s + H] if (s + H) < n else np.nan
                if np.isfinite(o1) and np.isfinite(ch) and o1 > 0:
                    rmap[s] = net_return(float(ch / o1 - 1.0))
            ret_by_obj[key] = rmap

        for it in items:
            key = it["key"]
            z_t = state_mats[key][t]
            u_struct, d_struct = compute_structural_payoff(it["closes"], it["pb"], x_ranks[key], H)

            # 收集自身池与同族池的核权重记录
            self_by_day: dict[int, list[tuple[float, float]]] = {}
            fam_by_day: dict[int, list[tuple[float, float]]] = {}

            if np.all(np.isfinite(z_t)):
                for s in grid_days:
                    age_decay = 2.0 ** (-(t - s) / 756.0)
                    # 自身池
                    if s in ret_by_obj[key]:
                        z_s = state_mats[key][s]
                        if np.all(np.isfinite(z_s)):
                            dist2 = float(np.mean(((z_s - z_t) / b_vec) ** 2))
                            if dist2 <= 4.0:
                                ks = math.exp(-dist2 / 2.0) * age_decay
                                self_by_day.setdefault(s, []).append((ks, ret_by_obj[key][s]))

                    # 同族池（排除自身；若为总览则排除 000300.SH 防路径重复）
                    for peer in items:
                        pk = peer["key"]
                        if pk == key or pk == "__overview__":
                            continue
                        if key == "__overview__" and pk == "000300.SH":
                            continue
                        if s not in ret_by_obj[pk]:
                            continue
                        z_s = state_mats[pk][s]
                        if np.all(np.isfinite(z_s)):
                            dist2 = float(np.mean(((z_s - z_t) / b_vec) ** 2))
                            if dist2 <= 4.0:
                                ks = math.exp(-dist2 / 2.0) * age_decay
                                fam_by_day.setdefault(s, []).append((ks, ret_by_obj[pk][s]))

            r_i, w_i, neff_i, nd_i, nreg_i, has_cur_i = _compute_pool_weights(grid_days, self_by_day, regime, cur_regime)
            r_f, w_f, neff_f, nd_f, nreg_f, has_cur_f = _compute_pool_weights(grid_days, fam_by_day, regime, cur_regime)

            # Beta(2,2) 贝叶斯收缩胜率与 80% 区间
            m = min(neff_f, 12.0)
            p_f = float(np.sum(w_f * (r_f > 0))) if len(r_f) > 0 else 0.5
            p_i = float(np.sum(w_i * (r_i > 0))) if len(r_i) > 0 else 0.5
            p0 = (2.0 + m * p_f) / (4.0 + m)
            k0 = 4.0 + m
            alpha = k0 * p0 + (neff_i * p_i if len(r_i) > 0 else 0.0)
            beta = k0 * (1.0 - p0) + (neff_i * (1.0 - p_i) if len(r_i) > 0 else 0.0)
            p_est = alpha / (alpha + beta)

            # 用 Beta 后验的解析 10%/90% 分位近似（速度极快，且平滑可靠）
            var_p = (alpha * beta) / (((alpha + beta) ** 2) * (alpha + beta + 1.0))
            sd_p = math.sqrt(max(var_p, 1e-6))
            p_low = max(0.05, p_est - 1.28 * sd_p)
            p_high = min(0.95, p_est + 1.28 * sd_p)

            # 混合历史分布 U_hist / D_hist
            lam = neff_i / (neff_i + k0) if len(r_i) > 0 else 0.0
            if len(r_i) > 0 and len(r_f) > 0:
                r_all = np.concatenate([r_i, r_f])
                w_all = np.concatenate([lam * w_i, (1.0 - lam) * w_f])
            elif len(r_i) > 0:
                r_all, w_all = r_i, w_i
            elif len(r_f) > 0:
                r_all, w_all = r_f, w_f
            else:
                r_all, w_all = np.array([]), np.array([])

            u_hist = None
            d_hist = None
            if len(r_all) > 0:
                pos_mask = r_all > 0
                neg_mask = r_all <= 0
                if np.sum(pos_mask) >= 2:
                    u_hist = weighted_quantile(r_all[pos_mask], w_all[pos_mask], 0.50)
                if np.sum(neg_mask) >= 2:
                    losses = -r_all[neg_mask]
                    q50 = weighted_quantile(losses, w_all[neg_mask], 0.50)
                    q80 = weighted_quantile(losses, w_all[neg_mask], 0.80)
                    if np.isfinite(q50) and np.isfinite(q80):
                        d_hist = max(0.70 * q50 + 0.30 * q80, 0.01)

            # 混合历史 + 结构性赔率
            w_struct = float(np.clip(12.0 / (12.0 + neff_i), 0.25, 0.55))
            if u_hist is not None and u_struct is not None:
                u_mix = (1.0 - w_struct) * u_hist + w_struct * u_struct
            elif u_struct is not None:
                u_mix = u_struct
            else:
                u_mix = u_hist

            if d_hist is not None and d_struct is not None:
                d_mix = (1.0 - w_struct) * d_hist + w_struct * d_struct
            elif d_struct is not None:
                d_mix = d_struct
            else:
                d_mix = d_hist

            payoff_ratio = None
            rr_score = None
            if u_mix is not None and d_mix is not None and d_mix > 1e-4:
                payoff_ratio = round(float(u_mix / d_mix), 2)
                p_floor = 0.5 * (p_est + p_low)
                edge = p_floor * u_mix - (1.0 - p_floor) * d_mix
                rr_score = round(float(100.0 / (1.0 + math.exp(-4.0 * edge / d_mix))), 1)

            # 证据充足度评级
            if neff_i >= 10 and nreg_i >= 3 and (p_high - p_low) <= 0.22:
                evidence = "较足"
            elif (neff_i >= 4 or neff_f >= 6) and (nreg_i >= 2 or nreg_f >= 2):
                evidence = "中等"
            else:
                evidence = "偏少"

            results[key][str(H)] = {
                "win_rate": round(float(p_est * 100.0), 1),
                "win_low": round(float(p_low * 100.0), 0),
                "win_high": round(float(p_high * 100.0), 0),
                "up_pct": round(float(u_mix * 100.0), 1) if u_mix is not None else None,
                "down_pct": round(float(d_mix * 100.0), 1) if d_mix is not None else None,
                "payoff_ratio": payoff_ratio,
                "rr_score": rr_score,
                "evidence": evidence,
                "regime": ["下行期", "震荡期", "上行期"][cur_regime],
            }

    return results
