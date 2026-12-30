#!/usr/bin/env python3
"""bio-discovery-suite 共享轻量纯 numpy + scipy 统计计算核心模块。

设计目标：
- 零 statsmodels / scikit-learn / lifelines 依赖，保障二分类与连续终点在精简环境下稳定运行；
- 提供严格边界保护的 BH-FDR、精确 Mann-Whitney ROC-AUC、带验秩与高杠杆保护的 OLS+HC3、
  近似偏 Spearman、线性规划分离检测及带解析导数/完整 J Sigma J^T 协方差反算的逻辑回归。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

MISSING_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "none", "null", "unknown", "missing", "not reported", "--", "-"}
)


def _clean_cat_token(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() in MISSING_TOKENS else s


def bh_fdr(pvals: Any) -> np.ndarray:
    """基于 scipy.stats.false_discovery_control 的 BH-FDR 校正（保留 NaN，空/单值安全）。"""
    arr = np.asarray(pvals, dtype=np.float64).ravel()
    n = arr.size
    if n == 0:
        return np.array([], dtype=np.float64)
    out = np.full(n, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    if not np.any(valid):
        return out
    p_valid = np.clip(arr[valid], 0.0, 1.0)
    if p_valid.size == 1:
        out[valid] = p_valid
    else:
        out[valid] = stats.false_discovery_control(p_valid, method="bh")
    return out


def family_bh_fdr(
    current_p: float,
    family_size: int = 1,
    family_pvalues: Any = None,
    *,
    includes_current: bool | None = None,
) -> tuple[int, float]:
    """按预定义候选检验族规模或同族 P 值列表（保留 NaN/None 失败项计入分母）计算当前检验 BH-FDR。

    - 若提供 `family_pvalues`，总分母 M = max(family_size, len(all_items))，失败/空项保留在 M 中；
    - 极小 P 值采用相对容差匹配（rel_tol=1e-9, abs_tol=0.0，且 0.0 仅精确匹配 0.0），杜绝 <1e-15 误判；
    - 对有效有限 P 值升序排列，按标准 BH 排序公式 q_(i) = min(1, min_{j >= i} (M / j) * p_(j)) 精确计算；
    - 返回 (M, q_current)。
    """
    m_base = max(1, int(family_size))
    try:
        p_curr = float(current_p)
    except (TypeError, ValueError):
        p_curr = float("nan")

    if family_pvalues is None:
        if not math.isfinite(p_curr):
            return m_base, float("nan")
        p_clamped = float(np.clip(p_curr, 0.0, 1.0))
        return m_base, float(min(1.0, m_base * p_clamped))

    raw_items = list(family_pvalues)
    m_total = max(m_base, len(raw_items))
    if not math.isfinite(p_curr):
        if includes_current is False:
            m_total = max(m_base, len(raw_items) + 1)
        return m_total, float("nan")
    p_clamped = float(np.clip(p_curr, 0.0, 1.0))

    def _p_matches(a: float, b: float) -> bool:
        if a == 0.0 or b == 0.0:
            return a == b
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=0.0)

    valid_ps: list[float] = []
    for item in raw_items:
        if item is None:
            continue
        try:
            v = float(item)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            valid_ps.append(float(np.clip(v, 0.0, 1.0)))

    if includes_current is False:
        valid_ps.append(p_clamped)
        m_total = max(m_base, len(raw_items) + 1)
    elif includes_current is True:
        if not any(_p_matches(v, p_clamped) for v in valid_ps):
            valid_ps.append(p_clamped)
            m_total = max(m_total, len(valid_ps))
    else:
        # 自动探测：严格按相对容差判断，0.0 仅精确匹配 0.0；未命中则追加当前 P 值并扩大总分母
        if not any(_p_matches(v, p_clamped) for v in valid_ps):
            valid_ps.append(p_clamped)
            m_total = max(m_base, len(raw_items) + 1)

    p_sorted = np.sort(np.asarray(valid_ps, dtype=np.float64))
    k = p_sorted.size
    ranks = np.arange(1, k + 1, dtype=np.float64)
    raw_q = (float(m_total) / ranks) * p_sorted
    # 从后向前取累积最小值并截断到 [0, 1]
    q_sorted = np.minimum(1.0, np.minimum.accumulate(raw_q[::-1])[::-1])

    matches = [i for i, val in enumerate(p_sorted.tolist()) if _p_matches(float(val), p_clamped)]
    idx = matches[-1] if matches else int(np.argmin(np.abs(p_sorted - p_clamped)))
    return int(m_total), float(q_sorted[idx])


def compute_design_collinearity(
    X_predictors: Any,
    *,
    feature_idx: int = 0,
) -> tuple[float, float]:
    """基于标准化预测变量矩阵（不含截距）计算条件数（奇异值比）与主特征 VIF，严禁删变量。

    - 非二维输入（0D/3D+）、空矩阵或越界索引返回 (inf, inf)；
    - 单特征非退化预测矩阵（n > 1）返回 (1.0, 1.0)；
    - 多特征欠定矩阵（n <= k）或相对奇异值退化（s_min <= 1e-12 * s_max）直接返回 inf，不误报有限值；
    - 常量特征或完全共线时返回 inf。
    """
    X_arr = np.asarray(X_predictors, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    if X_arr.ndim != 2:
        return float("inf"), float("inf")
    n, k = X_arr.shape
    if n == 0 or k == 0 or feature_idx < 0 or feature_idx >= k:
        return float("inf"), float("inf")
    if not np.all(np.isfinite(X_arr)):
        return float("inf"), float("inf")

    means = np.mean(X_arr, axis=0)
    stds = np.std(X_arr, axis=0)

    if k == 1:
        if n <= 1 or float(stds[0]) <= 1e-12:
            return float("inf"), float("inf")
        return 1.0, 1.0

    # 欠定设计矩阵（n <= k，中心化后秩至多 min(n - 1, k) < k）必然存在完全共线，直接置 inf
    if n <= k:
        return float("inf"), float("inf")

    safe_stds = np.where(stds > 1e-12, stds, 1.0)
    Z = np.where(stds[None, :] > 1e-12, (X_arr - means[None, :]) / safe_stds[None, :], 0.0)
    s_vals = np.linalg.svd(Z, compute_uv=False)
    if (
        s_vals.size == k
        and float(s_vals[0]) > 0.0
        and float(s_vals[-1]) > 1e-12 * float(s_vals[0])
    ):
        design_cond_number = float(s_vals[0] / s_vals[-1])
    else:
        design_cond_number = float("inf")

    if float(stds[feature_idx]) <= 1e-12:
        return design_cond_number, float("inf")

    z_target = Z[:, feature_idx]
    z_other = np.delete(Z, feature_idx, axis=1)
    A = np.column_stack([np.ones(n, dtype=np.float64), z_other])
    coef, _, _, _ = np.linalg.lstsq(A, z_target, rcond=None)
    resid = z_target - A @ coef
    tss = float(np.sum((z_target - float(np.mean(z_target))) ** 2))
    if tss <= 1e-15:
        return design_cond_number, float("inf")
    rss = float(np.dot(resid, resid))
    r2 = float(np.clip(1.0 - rss / tss, 0.0, 1.0))
    if 1.0 - r2 <= 1e-12:
        vif = float("inf")
    else:
        vif = float(1.0 / (1.0 - r2))
    return design_cond_number, vif


def roc_auc_and_curve(
    y_true: Any, y_score: Any
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """基于 scipy.stats.rankdata 的精确 Mann-Whitney U ROC-AUC 与唯一阈值 FPR/TPR 曲线。"""
    y_arr = np.asarray(y_true, dtype=np.float64).ravel()
    s_arr = np.asarray(y_score, dtype=np.float64).ravel()
    if y_arr.size != s_arr.size:
        raise ValueError("y_true 与 y_score 长度不一致")
    valid = np.isfinite(y_arr) & np.isfinite(s_arr)
    y_arr = y_arr[valid]
    s_arr = s_arr[valid]

    pos_mask = y_arr > 0.5
    n_pos = int(np.sum(pos_mask))
    n_neg = int(y_arr.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return (
            float("nan"),
            np.array([0.0, 1.0], dtype=np.float64),
            np.array([0.0, 1.0], dtype=np.float64),
            np.array([np.inf, -np.inf], dtype=np.float64),
        )

    ranks = stats.rankdata(s_arr, method="average")
    u_stat = float(np.sum(ranks[pos_mask]) - n_pos * (n_pos + 1) / 2.0)
    auc = float(np.clip(u_stat / float(n_pos * n_neg), 0.0, 1.0))

    desc_order = np.argsort(s_arr, kind="mergesort")[::-1]
    desc_scores = s_arr[desc_order]
    desc_y = pos_mask[desc_order].astype(np.float64)

    distinct_value_indices = np.where(np.diff(desc_scores))[0]
    threshold_idxs = np.r_[distinct_value_indices, desc_y.size - 1]

    tps = np.cumsum(desc_y)[threshold_idxs]
    fps = (1.0 + threshold_idxs) - tps
    thresholds = desc_scores[threshold_idxs]

    # 起点补 (0, 0) 确保 ROC 曲线从原点出发
    if tps.size == 0 or tps[0] != 0.0 or fps[0] != 0.0:
        tps = np.r_[0.0, tps]
        fps = np.r_[0.0, fps]
        thresholds = np.r_[np.inf, thresholds]

    tpr = tps / float(n_pos)
    fpr = fps / float(n_neg)
    return auc, fpr, tpr, thresholds


def fit_ols_with_hc3(
    y: Any,
    X: Any,
    *,
    feature_idx: int = 1,
    leverage_tol: float = 1e-8,
) -> dict[str, Any]:
    """完整病例后验秩的 OLS + HC3 稳健回归（秩亏或高杠杆 h_i >= 1-1e-8 时严格置 NaN 告警）。"""
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    if y_arr.size != X_arr.shape[0]:
        raise ValueError("y 与 X 行数不一致")

    valid = np.isfinite(y_arr) & np.all(np.isfinite(X_arr), axis=1)
    y_c = y_arr[valid]
    X_c = X_arr[valid]
    n, p = X_c.shape

    nan = float("nan")
    if n == 0 or p == 0 or feature_idx < 0 or feature_idx >= p:
        return {
            "n": int(n),
            "p": int(p),
            "design_rank": 0,
            "design_full_rank": False,
            "df_resid": 0,
            "max_leverage": nan,
            "cond_number": float("inf"),
            "design_cond_number": float("inf"),
            "vif": float("inf"),
            "beta": nan,
            "se": nan,
            "ci_lower": nan,
            "ci_upper": nan,
            "p_value": nan,
            "r_squared": nan,
            "hc3_valid": False,
            "hc3_se": nan,
            "hc3_ci_lower": nan,
            "hc3_ci_upper": nan,
            "hc3_p_value": nan,
            "hc3_invalid_reason": "empty_or_invalid_design",
            "estimable": False,
        }

    # 先按列 L2 范数归一化消除量纲差异，再用统计学标准容差（1e-7，同 R lm.fit）判定数值秩
    col_norms = np.linalg.norm(X_c, axis=0)
    safe_scale = np.where(col_norms > 1e-15, col_norms, 1.0)
    X_scaled = X_c / safe_scale[None, :]

    U, s, Vt = np.linalg.svd(X_scaled, full_matrices=False)
    s_max = float(s[0]) if s.size > 0 else 0.0
    rank_tol = 1e-7 * (s_max if s_max > 0.0 else 1.0)
    design_rank = int(np.sum(s > rank_tol))
    design_full_rank = bool(design_rank == p and np.all(col_norms > 1e-15))
    df_resid = int(n - design_rank)
    cond_number = float(s[0] / s[-1]) if (s.size > 0 and s[-1] > 0.0) else float("inf")

    # 复用当前设计矩阵计算标准化预测变量条件数与主特征 VIF（若第 0 列为全 1 截距列则排除截距）
    has_leading_intercept = bool(
        p >= 2 and feature_idx != 0 and np.allclose(X_c[:, 0], 1.0, atol=1e-12, rtol=0.0)
    )
    if has_leading_intercept:
        design_cond_number, vif = compute_design_collinearity(
            X_c[:, 1:], feature_idx=feature_idx - 1
        )
    else:
        design_cond_number, vif = compute_design_collinearity(X_c, feature_idx=feature_idx)

    if design_rank > 0:
        U_r = U[:, :design_rank]
        leverages = np.sum(U_r**2, axis=1)
        max_leverage = float(np.max(leverages))
    else:
        leverages = np.zeros(n, dtype=np.float64)
        max_leverage = nan

    s_inv = np.where(s > rank_tol, 1.0 / np.where(s > rank_tol, s, 1.0), 0.0)
    beta_scaled = (Vt.T * s_inv) @ (U.T @ y_c)
    beta_vec = np.where(col_norms > 1e-15, beta_scaled / safe_scale, 0.0)
    resid = y_c - X_c @ beta_vec
    rss = float(np.dot(resid, resid))
    tss = float(np.sum((y_c - float(np.mean(y_c))) ** 2))
    r_squared = float(1.0 - rss / tss) if tss > 1e-15 else nan

    # 判断目标特征列是否可估（Gauss-Markov 行空间投影恒等式：e_idx ∈ row(X) <=> ||V_r e_idx||^2 == 1，完整覆盖 n < p 瘦 SVD）
    if design_full_rank:
        estimable = True
    elif col_norms[feature_idx] <= 1e-15 or design_rank == 0:
        estimable = False
    else:
        row_proj_sq = float(np.sum(Vt[:design_rank, feature_idx] ** 2))
        estimable = bool((1.0 - row_proj_sq) <= 1e-12)

    beta = nan
    se = nan
    ci_lower = nan
    ci_upper = nan
    p_value = nan
    hc3_valid = False
    hc3_se = nan
    hc3_ci_lower = nan
    hc3_ci_upper = nan
    hc3_p_value = nan
    hc3_invalid_reason = ""

    if df_resid <= 0:
        hc3_invalid_reason = "non_positive_df_resid"
    elif not design_full_rank:
        hc3_invalid_reason = "rank_deficient_design"
        # 仅当目标特征正交于零空间时保留最小二乘点估计，秩亏时不可估系数/SE/P 全置 NaN
        if estimable:
            beta = float(beta_vec[feature_idx])
    else:
        xtx_inv_scaled = (Vt.T * (s_inv**2)) @ Vt
        xtx_inv = xtx_inv_scaled / np.outer(safe_scale, safe_scale)
        beta = float(beta_vec[feature_idx])
        y_sq_sum = float(np.dot(y_c, y_c))
        constant_outcome = bool(tss <= 1e-15 * max(1.0, y_sq_sum))

        if constant_outcome:
            # 常量结局（含非零常数如 y=5.0）：阻断浮点舍入残留触发 se>0 噪声除法或 HC3 伪显著
            se = 0.0
            hc3_valid = False
            hc3_invalid_reason = "constant_outcome"
        else:
            s2 = rss / float(df_resid)
            var_beta = float(s2 * xtx_inv[feature_idx, feature_idx])
            se = float(math.sqrt(max(var_beta, 0.0)))
            t_crit = float(stats.t.ppf(0.975, df_resid))
            if math.isfinite(se) and se > 0.0:
                t_stat = beta / se
                p_value = float(2.0 * stats.t.sf(abs(t_stat), df_resid))
                ci_lower = float(beta - t_crit * se)
                ci_upper = float(beta + t_crit * se)
            elif rss <= 1e-24 and math.isfinite(beta) and abs(beta) > 1e-12:
                p_value = 0.0
                ci_lower = beta
                ci_upper = beta

            # 严格高杠杆保护：若 max_leverage >= 1 - 1e-8，绝不夹断 (1 - h_i)，HC3 全置 NaN
            if not math.isfinite(max_leverage) or max_leverage >= 1.0 - leverage_tol:
                hc3_valid = False
                hc3_invalid_reason = "high_leverage_unit_hat"
            else:
                denom = 1.0 - leverages
                weights = (resid / denom) ** 2
                meat_scaled = (X_scaled.T * weights) @ X_scaled
                cov_hc3_scaled = xtx_inv_scaled @ meat_scaled @ xtx_inv_scaled
                cov_hc3 = cov_hc3_scaled / np.outer(safe_scale, safe_scale)
                hc3_var = float(cov_hc3[feature_idx, feature_idx])
                if math.isfinite(hc3_var) and hc3_var > 0.0:
                    hc3_valid = True
                    hc3_se = float(math.sqrt(hc3_var))
                    t_hc3 = beta / hc3_se
                    hc3_p_value = float(2.0 * stats.t.sf(abs(t_hc3), df_resid))
                    hc3_ci_lower = float(beta - t_crit * hc3_se)
                    hc3_ci_upper = float(beta + t_crit * hc3_se)
                else:
                    hc3_valid = False
                    hc3_invalid_reason = "degenerate_hc3_variance"

    return {
        "n": int(n),
        "p": int(p),
        "design_rank": int(design_rank),
        "design_full_rank": bool(design_full_rank),
        "df_resid": int(df_resid),
        "max_leverage": max_leverage,
        "cond_number": cond_number,
        "design_cond_number": design_cond_number,
        "vif": vif,
        "beta": beta,
        "se": se,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_value,
        "r_squared": r_squared,
        "hc3_valid": bool(hc3_valid),
        "hc3_se": hc3_se,
        "hc3_ci_lower": hc3_ci_lower,
        "hc3_ci_upper": hc3_ci_upper,
        "hc3_p_value": hc3_p_value,
        "hc3_invalid_reason": hc3_invalid_reason,
        "estimable": bool(estimable),
    }


def ols_prediction_band(
    x: Any,
    y: Any,
    x_grid: Any,
    *,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算简单线性回归拟合线与均值 (1-alpha) 置信带（纯 numpy + scipy）。"""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    xg = np.asarray(x_grid, dtype=np.float64).ravel()
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_c = x_arr[valid]
    y_c = y_arr[valid]
    n = x_c.size

    if n == 0:
        zeros = np.full_like(xg, np.nan, dtype=np.float64)
        return zeros, zeros, zeros

    x_mean = float(np.mean(x_c))
    y_mean = float(np.mean(y_c))
    sxx = float(np.sum((x_c - x_mean) ** 2))
    if n <= 2 or sxx <= 1e-15:
        mean_line = np.full_like(xg, y_mean, dtype=np.float64)
        return mean_line, mean_line.copy(), mean_line.copy()

    slope = float(np.sum((x_c - x_mean) * (y_c - y_mean)) / sxx)
    intercept = y_mean - slope * x_mean
    y_hat = intercept + slope * x_c
    rss = float(np.sum((y_c - y_hat) ** 2))
    s_err = math.sqrt(max(rss / float(n - 2), 0.0))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, n - 2))

    mean_pred = intercept + slope * xg
    se_mean = s_err * np.sqrt((1.0 / float(n)) + ((xg - x_mean) ** 2) / sxx)
    ci_lo = mean_pred - t_crit * se_mean
    ci_hi = mean_pred + t_crit * se_mean
    return mean_pred, ci_lo, ci_hi


def approx_partial_spearman(
    x: Any,
    y: Any,
    Z_cov: pd.DataFrame | np.ndarray | None,
) -> dict[str, Any]:
    """近似偏 Spearman 秩相关：分类协变量显式哑编码、连续协变量取平均秩，df = n - rank(Z) - 1。"""
    nan = float("nan")
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n_raw = x_arr.size
    if n_raw != y_arr.size or n_raw == 0:
        return {
            "rho": nan,
            "df": 0,
            "rank_z": 0,
            "ci_lower": nan,
            "ci_upper": nan,
            "p_value": nan,
            "valid": False,
            "note": "approximate_partial_spearman",
        }

    # 构建协变量块（分离连续与分类协变量）
    cov_blocks: list[np.ndarray] = []
    valid_mask = np.isfinite(x_arr) & np.isfinite(y_arr)

    if Z_cov is not None:
        if isinstance(Z_cov, pd.DataFrame):
            if Z_cov.shape[0] != n_raw:
                raise ValueError("Z_cov 行数与 x/y 不一致")
            # 先筛选所有列均为非空的完整病例
            parsed_cols: list[tuple[str, pd.Series]] = []
            for col in Z_cov.columns:
                ser = Z_cov[col].reset_index(drop=True)
                num = pd.to_numeric(ser, errors="coerce")
                non_missing_cnt = int(ser.map(lambda v: bool(_clean_cat_token(v))).sum())
                is_num = pd.api.types.is_numeric_dtype(ser) or (
                    non_missing_cnt >= 3
                    and int(num.notna().sum()) >= max(3, int(math.ceil(0.8 * non_missing_cnt)))
                )
                if is_num:
                    valid_mask &= np.isfinite(num.to_numpy(dtype=np.float64))
                    parsed_cols.append(("num", num))
                else:
                    clean_cat = ser.map(lambda v: _clean_cat_token(v) or np.nan)
                    valid_mask &= clean_cat.notna().to_numpy()
                    parsed_cols.append(("cat", clean_cat))

            x_c = x_arr[valid_mask]
            y_c = y_arr[valid_mask]
            for kind, ser in parsed_cols:
                sub = ser.loc[valid_mask]
                if kind == "num":
                    vals = sub.to_numpy(dtype=np.float64)
                    if vals.size > 0 and float(np.std(vals)) > 1e-12:
                        cov_blocks.append(stats.rankdata(vals, method="average")[:, None])
                else:
                    dummies = pd.get_dummies(sub, drop_first=True, dtype=float)
                    for dcol in dummies.columns:
                        dv = dummies[dcol].to_numpy(dtype=np.float64)
                        if dv.size > 0 and float(np.std(dv)) > 1e-12:
                            cov_blocks.append(dv[:, None])
        else:
            Z_arr = np.asarray(Z_cov, dtype=np.float64)
            if Z_arr.ndim == 1:
                Z_arr = Z_arr[:, None]
            if Z_arr.shape[0] != n_raw:
                raise ValueError("Z_cov 行数与 x/y 不一致")
            valid_mask &= np.all(np.isfinite(Z_arr), axis=1)
            x_c = x_arr[valid_mask]
            y_c = y_arr[valid_mask]
            Z_sub = Z_arr[valid_mask]
            for j in range(Z_sub.shape[1]):
                col_v = Z_sub[:, j]
                if col_v.size == 0 or float(np.std(col_v)) <= 1e-12:
                    continue
                uniq = np.unique(col_v)
                if uniq.size == 2 and set(uniq.tolist()).issubset({0.0, 1.0}):
                    cov_blocks.append(col_v[:, None])
                else:
                    cov_blocks.append(stats.rankdata(col_v, method="average")[:, None])
    else:
        x_c = x_arr[valid_mask]
        y_c = y_arr[valid_mask]

    n = int(x_c.size)
    if n < 4:
        return {
            "rho": nan,
            "df": 0,
            "rank_z": 0,
            "ci_lower": nan,
            "ci_upper": nan,
            "p_value": nan,
            "valid": False,
            "note": "approximate_partial_spearman",
        }

    ones = np.ones((n, 1), dtype=np.float64)
    Z_mat = np.hstack([ones, *cov_blocks]) if cov_blocks else ones
    rank_z = int(np.linalg.matrix_rank(Z_mat))
    df = int(n - rank_z - 1)
    fisher_denom = int(n - rank_z - 2)

    if df <= 2 or fisher_denom <= 0:
        return {
            "rho": nan,
            "df": df,
            "rank_z": rank_z,
            "ci_lower": nan,
            "ci_upper": nan,
            "p_value": nan,
            "valid": False,
            "note": "approximate_partial_spearman",
        }

    rx = stats.rankdata(x_c, method="average")
    ry = stats.rankdata(y_c, method="average")
    bx, _, _, _ = np.linalg.lstsq(Z_mat, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(Z_mat, ry, rcond=None)
    ex = rx - Z_mat @ bx
    ey = ry - Z_mat @ by

    var_x = float(np.var(ex))
    var_y = float(np.var(ey))
    if var_x <= 1e-12 or var_y <= 1e-12:
        return {
            "rho": nan,
            "df": df,
            "rank_z": rank_z,
            "ci_lower": nan,
            "ci_upper": nan,
            "p_value": nan,
            "valid": False,
            "note": "approximate_partial_spearman",
        }

    denom = math.sqrt(float(np.dot(ex, ex)) * float(np.dot(ey, ey)))
    if denom <= 1e-15:
        return {
            "rho": nan,
            "df": df,
            "rank_z": rank_z,
            "ci_lower": nan,
            "ci_upper": nan,
            "p_value": nan,
            "valid": False,
            "note": "approximate_partial_spearman",
        }

    rho = float(np.clip(float(np.dot(ex, ey)) / denom, -1.0, 1.0))
    if abs(rho) >= 1.0 - 1e-15:
        p_val = 0.0
        ci_lo = rho
        ci_hi = rho
    else:
        t_stat = rho * math.sqrt(float(df) / (1.0 - rho * rho))
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
        z_val = float(np.arctanh(rho))
        se_z = 1.0 / math.sqrt(float(fisher_denom))
        z_crit = float(stats.norm.ppf(0.975))
        ci_lo = float(np.tanh(z_val - z_crit * se_z))
        ci_hi = float(np.tanh(z_val + z_crit * se_z))

    return {
        "rho": rho,
        "df": df,
        "rank_z": rank_z,
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
        "p_value": p_val,
        "valid": True,
        "note": "approximate_partial_spearman",
    }


def detect_separation_lp(X: Any, y: Any) -> bool:
    """使用线性规划（Konis 2007 / Albert-Anderson 判定）检测逻辑回归完全或准完全分离。

    检查是否存在有界非零方向 w 使全部样本满足 (2*y_i - 1) * (x_i^T w) >= 0 且至少一项严格 > 0。
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if X_arr.shape[0] != y_arr.size or y_arr.size == 0:
        return False

    pos = y_arr > 0.5
    if np.all(pos) or not np.any(pos):
        return True

    # 对非常量列执行可逆线性标准化以提升 LP 数值条件，不改变分离性
    X_scaled = X_arr.copy()
    for j in range(X_scaled.shape[1]):
        col = X_scaled[:, j]
        std = float(np.std(col))
        if std > 1e-12:
            X_scaled[:, j] = (col - float(np.mean(col))) / std
        else:
            norm = float(np.max(np.abs(col)))
            if norm > 1e-12:
                X_scaled[:, j] = col / norm

    signs = np.where(pos, 1.0, -1.0)
    A = X_scaled * signs[:, None]  # 目标：A @ w >= 0 且 sum(A @ w) > 0
    c = -np.sum(A, axis=0)
    b_ub = np.zeros(A.shape[0], dtype=np.float64)
    bounds = [(-1.0, 1.0)] * A.shape[1]

    res = optimize.linprog(c=c, A_ub=-A, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        return False
    margins = A @ res.x
    return bool(
        float(np.min(margins)) >= -1e-7
        and float(np.max(margins)) > 1e-6
        and float(np.sum(margins)) > 1e-6
    )


def fit_logistic_analytic(
    y: Any,
    X_df: pd.DataFrame,
    *,
    score_col: str = "signature_score",
    l2_lambda: float = 0.05,
) -> dict[str, Any]:
    """标准化空间解析导数/Hessian 逻辑回归，含 LP 分离检测、L2 回退与完整 J Sigma J^T 协方差反算。"""
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    cols = list(X_df.columns)
    if score_col not in cols:
        raise ValueError(f"X_df 中缺少目标列 {score_col}")

    X_raw = X_df[cols].to_numpy(dtype=np.float64)
    n, p = X_raw.shape
    if n == 0 or y_arr.size != n:
        raise ValueError("fit_logistic_analytic 输入为空或 y 与 X_df 行数不一致")
    if not np.all(np.isfinite(y_arr)) or not np.all(np.isfinite(X_raw)):
        raise ValueError("fit_logistic_analytic 输入包含 NaN/Inf 非有限值，请先执行完整病例清洗")
    score_idx = cols.index(score_col) + 1  # 第 0 列为截距

    # 列标准化（仅平移与缩放，构造仿射反变换矩阵 J 使 beta_orig = J @ beta_std）
    means = np.mean(X_raw, axis=0)
    stds = np.std(X_raw, axis=0)
    safe_stds = np.where(stds > 1e-12, stds, 1.0)
    Z = np.where(stds[None, :] > 1e-12, (X_raw - means[None, :]) / safe_stds[None, :], 0.0)
    X_std = np.hstack([np.ones((n, 1), dtype=np.float64), Z])

    # J: (p+1) x (p+1), J[0, 0] = 1, J[0, j] = -mean_j / std_j, J[j, j] = 1 / std_j
    J = np.eye(p + 1, dtype=np.float64)
    for j in range(p):
        if stds[j] > 1e-12:
            J[0, j + 1] = -means[j] / safe_stds[j]
            J[j + 1, j + 1] = 1.0 / safe_stds[j]
        else:
            J[0, j + 1] = 0.0
            J[j + 1, j + 1] = 1.0

    separation_detected = detect_separation_lp(X_std, y_arr)
    design_rank = int(np.linalg.matrix_rank(X_std))
    design_full_rank = bool(design_rank == (p + 1))
    design_cond_number, vif = compute_design_collinearity(
        X_raw, feature_idx=cols.index(score_col)
    )

    def _make_objectives(lam: float):
        pen_diag = np.array([0.0] + [lam] * p, dtype=np.float64)

        def _nll(w: np.ndarray) -> float:
            eta = X_std @ w
            # 精确稳定对数似然：log(1 + exp(eta)) - y * eta，严禁截断 eta
            loss = float(np.sum(np.logaddexp(0.0, eta) - y_arr * eta))
            reg = 0.5 * lam * float(np.dot(w[1:], w[1:]))
            return loss + reg

        def _grad(w: np.ndarray) -> np.ndarray:
            eta = X_std @ w
            prob = special.expit(eta)
            g = X_std.T @ (prob - y_arr)
            if lam > 0.0:
                g = g + pen_diag * w
            return g

        def _hess(w: np.ndarray) -> np.ndarray:
            eta = X_std @ w
            prob = special.expit(eta)
            w_diag = prob * (1.0 - prob)
            H = (X_std.T * w_diag) @ X_std
            if lam > 0.0:
                H = H + np.diag(pen_diag)
            return H

        return _nll, _grad, _hess

    solver_diagnostics: list[str] = []

    def _solve(lam: float) -> tuple[np.ndarray, bool, float, np.ndarray]:
        nll, grad, hess = _make_objectives(lam)
        w0 = np.zeros(p + 1, dtype=np.float64)
        p_bar = float(np.clip(np.mean(y_arr), 1e-6, 1.0 - 1e-6))
        w0[0] = math.log(p_bar / (1.0 - p_bar))

        # 优先使用解析 Hessian 的 trust-ncg，未达精度再补充 L-BFGS-B
        best_w = w0
        best_conv = False
        best_gnorm = float("inf")

        for method, opts in (
            ("trust-ncg", {"gtol": 1e-8, "maxiter": 200}),
            ("L-BFGS-B", {"ftol": 1e-13, "gtol": 1e-8, "maxiter": 400}),
        ):
            try:
                if method == "trust-ncg":
                    res = optimize.minimize(
                        nll, best_w, method=method, jac=grad, hess=hess, options=opts
                    )
                else:
                    res = optimize.minimize(
                        nll, best_w, method=method, jac=grad, options=opts
                    )
                w_cand = np.asarray(res.x, dtype=np.float64)
                if not np.all(np.isfinite(w_cand)):
                    solver_diagnostics.append(f"{method}(lam={lam}): non_finite_params")
                    continue
                gnorm = float(np.max(np.abs(grad(w_cand))))
                if gnorm < best_gnorm:
                    best_w = w_cand
                    best_gnorm = gnorm
                    best_conv = bool(res.success or gnorm < 1e-5)
                if best_conv and best_gnorm < 1e-6:
                    break
            except Exception as exc:
                solver_diagnostics.append(f"{method}(lam={lam}): {type(exc).__name__}: {exc}")
                continue

        H_final = hess(best_w)
        return best_w, best_conv, best_gnorm, H_final

    used_l2_fallback = False
    penalizer_used = 0.0
    inference_note = "standard_mle_converged"

    w_std = np.zeros(p + 1, dtype=np.float64)
    converged = False
    grad_inf_norm = float("inf")
    H_std = np.eye(p + 1, dtype=np.float64)
    hessian_cond = float("inf")
    cov_std: np.ndarray | None = None

    if not separation_detected and design_full_rank:
        w_try, conv_try, gnorm_try, H_try = _solve(0.0)
        try:
            eigvals = np.linalg.eigvalsh(H_try)
            min_eig = float(np.min(eigvals))
            max_eig = float(np.max(eigvals))
            cond_try = float(max_eig / min_eig) if min_eig > 0.0 else float("inf")
        except Exception as exc:
            solver_diagnostics.append(f"mle_hessian_eigvalsh: {type(exc).__name__}: {exc}")
            min_eig = -1.0
            cond_try = float("inf")

        if conv_try and gnorm_try < 1e-4 and min_eig > 1e-10 and cond_try < 1e10:
            cov_try = np.linalg.inv(H_try)
            se_score_std = math.sqrt(max(float(cov_try[score_idx, score_idx]), 0.0))
            if (
                np.all(np.isfinite(w_try))
                and math.isfinite(se_score_std)
                and 0.0 < se_score_std < 50.0
            ):
                w_std = w_try
                converged = True
                grad_inf_norm = gnorm_try
                H_std = H_try
                hessian_cond = cond_try
                cov_std = cov_try
            else:
                used_l2_fallback = True
                inference_note = "l2_fallback_unstable_mle_se_penalized_hessian_approx"
        else:
            used_l2_fallback = True
            inference_note = "l2_fallback_mle_non_convergent_or_ill_conditioned"
    else:
        used_l2_fallback = True
        if separation_detected:
            inference_note = "l2_fallback_separation_detected_penalized_hessian_approx"
        else:
            inference_note = "l2_fallback_rank_deficient_design_penalized_hessian_approx"

    if used_l2_fallback or cov_std is None:
        used_l2_fallback = True
        penalizer_used = float(l2_lambda)
        w_std, converged, grad_inf_norm, H_std = _solve(penalizer_used)
        try:
            eigvals = np.linalg.eigvalsh(H_std)
            min_eig = float(np.min(eigvals))
            max_eig = float(np.max(eigvals))
            hessian_cond = float(max_eig / min_eig) if min_eig > 0.0 else float("inf")
        except Exception as exc:
            solver_diagnostics.append(f"l2_hessian_eigvalsh: {type(exc).__name__}: {exc}")
            hessian_cond = float("inf")
        cov_std = np.linalg.pinv(H_std)

    # 完整按 J Sigma J^T 反算原始尺度截距、斜率与协方差矩阵
    w_orig = J @ w_std
    cov_orig = J @ cov_std @ J.T

    beta_orig = float(w_orig[score_idx])
    var_orig = float(cov_orig[score_idx, score_idx])
    se_orig = float(math.sqrt(max(var_orig, 0.0)))

    z_crit = float(stats.norm.ppf(0.975))
    if math.isfinite(se_orig) and se_orig > 0.0:
        z_stat = beta_orig / se_orig
        pval = float(2.0 * stats.norm.sf(abs(z_stat)))
        ci_lo_log = float(beta_orig - z_crit * se_orig)
        ci_hi_log = float(beta_orig + z_crit * se_orig)
    else:
        pval = float("nan")
        ci_lo_log = float("nan")
        ci_hi_log = float("nan")

    pred_probs = np.asarray(special.expit(X_std @ w_std), dtype=np.float64)

    return {
        "beta": beta_orig,
        "se": se_orig,
        "log_ci_lower": ci_lo_log,
        "log_ci_upper": ci_hi_log,
        "p_value": pval,
        "pred_probs": pred_probs,
        "params_orig": w_orig,
        "cov_orig": cov_orig,
        "converged": bool(converged),
        "grad_inf_norm": float(grad_inf_norm),
        "hessian_cond": float(hessian_cond),
        "design_rank": int(design_rank),
        "design_full_rank": bool(design_full_rank),
        "design_cond_number": float(design_cond_number),
        "vif": float(vif),
        "separation_detected": bool(separation_detected),
        "used_l2_fallback": bool(used_l2_fallback),
        "penalizer_used": float(penalizer_used),
        "inference_note": inference_note,
        "solver_diagnostics": solver_diagnostics,
    }
