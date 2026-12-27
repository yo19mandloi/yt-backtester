"""
Strategy Lab Pro — Institutional Quant Validation & Strategy Vault
===================================================================
Includes:
- Expectancy, Payoff Ratio, Long/Short breakdown, Outlier-Stripped PF & Net PnL
- Probabilistic Sharpe Ratio (PSR) & Deflated Sharpe Ratio (DSR)
- Friction Decomposition & 1x / 1.5x / 2x / 3x Cost Stress Matrix
- MAE / MFE Exit Efficiency Scatter Plot (Plotly)
- Monthly Returns & IST Hour x Day-of-Week Attribution Heatmaps
- Monte Carlo Simulator (Trade-Order Shuffle & Block-Bootstrap)
- Multi-Fold Purged Walk-Forward Analysis (with Embargo Gap)
- JSON Strategy Vault persistence
"""

from __future__ import annotations

import json
import math
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import norm

BASE_DIR = Path(__file__).resolve().parent
VAULT_DIR = BASE_DIR / "vault"
VAULT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# CORE & INSTITUTIONAL QUANT METRICS
# ==========================================
def compute_probabilistic_sharpe(returns: pd.Series, sr_benchmark: float = 0.0, n_trials: int = 1) -> Tuple[float, float]:
    """
    Compute Probabilistic Sharpe Ratio (PSR) and Deflated Sharpe Ratio (DSR)
    following Bailey & Lopez de Prado (2014). Returns (PSR_%, DSR_%).
    """
    r = returns.dropna()
    n = len(r)
    if n < 10 or r.std() == 0:
        return 0.0, 0.0

    sr = float(r.mean() / r.std())  # per-period SR
    skew = float(r.skew()) if np.isfinite(r.skew()) else 0.0
    kurt = float(r.kurtosis() + 3.0) if np.isfinite(r.kurtosis()) else 3.0  # regular kurtosis

    denom = math.sqrt(max((1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2)) / max(n - 1, 1), 1e-12))
    psr = float(norm.cdf((sr - sr_benchmark) / denom)) * 100.0

    # Expected max SR under null for n_trials
    if n_trials > 1:
        euler_gamma = 0.5772156649
        z1 = norm.ppf(1.0 - 1.0 / n_trials)
        z2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        sr_star = math.sqrt(max(1.0 / max(n - 1, 1), 1e-12)) * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)
        dsr = float(norm.cdf((sr - sr_star) / denom)) * 100.0
    else:
        dsr = psr

    return round(psr, 1), round(dsr, 1)


def compute_quant_metrics(trades_df: pd.DataFrame, equity_curve: pd.Series | None = None, n_trials: int = 10) -> Dict[str, Any]:
    if trades_df is None or trades_df.empty:
        return {
            "expectancy": 0.0,
            "payoff_ratio": 0.0,
            "max_consec_losses": 0,
            "max_consec_wins": 0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "long_count": 0,
            "long_wr": 0.0,
            "long_pnl": 0.0,
            "short_count": 0,
            "short_wr": 0.0,
            "short_pnl": 0.0,
            "outlier_stripped_pnl": 0.0,
            "outlier_stripped_pf": 0.0,
            "gross_pnl": 0.0,
            "total_fees": 0.0,
            "total_slippage": 0.0,
            "total_funding": 0.0,
            "avg_mae": 0.0,
            "avg_mfe": 0.0,
            "psr_pct": 0.0,
            "dsr_pct": 0.0,
        }

    pnl = trades_df["PnL"].astype(float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]

    avg_win = float(wins.mean()) if not wins.empty else 0.0
    avg_loss = abs(float(losses.mean())) if not losses.empty else 0.0
    payoff = (avg_win / avg_loss) if avg_loss > 0 else 0.0
    expectancy = float(pnl.mean())

    # Consecutive streaks
    max_cl = cur_cl = max_cw = cur_cw = 0
    for v in pnl:
        if v <= 0:
            cur_cl += 1
            cur_cw = 0
            max_cl = max(max_cl, cur_cl)
        else:
            cur_cw += 1
            cur_cl = 0
            max_cw = max(max_cw, cur_cw)

    # Long vs Short split
    if "Side" in trades_df.columns:
        longs = trades_df[trades_df["Side"] == "Long"]
        shorts = trades_df[trades_df["Side"] == "Short"]
    else:
        longs = trades_df[trades_df["Size"] > 0]
        shorts = trades_df[trades_df["Size"] < 0]

    long_wr = round((longs["PnL"] > 0).mean() * 100.0, 1) if not longs.empty else 0.0
    short_wr = round((shorts["PnL"] > 0).mean() * 100.0, 1) if not shorts.empty else 0.0

    # Outlier-stripped metrics (drop top 5% winning trades to expose lottery-ticket edges)
    n_drop = max(1, int(math.ceil(len(pnl) * 0.05))) if len(pnl) >= 10 else 0
    if n_drop > 0:
        trimmed = pnl.sort_values().iloc[:-n_drop]
    else:
        trimmed = pnl
    t_win = float(trimmed[trimmed > 0].sum())
    t_loss = abs(float(trimmed[trimmed <= 0].sum()))
    outlier_pf = round(t_win / t_loss, 2) if t_loss > 0 else (99.0 if t_win > 0 else 0.0)

    # PSR & DSR from daily equity returns (or trade returns fallback)
    if equity_curve is not None and len(equity_curve) > 10:
        daily_rets = equity_curve.resample("1D").last().dropna().pct_change().dropna()
        psr, dsr = compute_probabilistic_sharpe(daily_rets, sr_benchmark=0.0, n_trials=n_trials)
    elif "ReturnPct" in trades_df.columns:
        psr, dsr = compute_probabilistic_sharpe(trades_df["ReturnPct"].astype(float), sr_benchmark=0.0, n_trials=n_trials)
    else:
        psr, dsr = 0.0, 0.0

    return {
        "expectancy": round(expectancy, 2),
        "payoff_ratio": round(payoff, 2),
        "max_consec_losses": max_cl,
        "max_consec_wins": max_cw,
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "long_count": len(longs),
        "long_wr": long_wr,
        "long_pnl": round(float(longs["PnL"].sum()), 2) if not longs.empty else 0.0,
        "short_count": len(shorts),
        "short_wr": short_wr,
        "short_pnl": round(float(shorts["PnL"].sum()), 2) if not shorts.empty else 0.0,
        "outlier_stripped_pnl": round(float(trimmed.sum()), 2),
        "outlier_stripped_pf": outlier_pf,
        "gross_pnl": round(float(trades_df["GrossPnL"].sum()), 2) if "GrossPnL" in trades_df.columns else round(float(pnl.sum()), 2),
        "total_fees": round(float(trades_df["Fees"].sum()), 2) if "Fees" in trades_df.columns else 0.0,
        "total_slippage": round(float(trades_df["Slippage"].sum()), 2) if "Slippage" in trades_df.columns else 0.0,
        "total_funding": round(float(trades_df["Funding"].sum()), 2) if "Funding" in trades_df.columns else 0.0,
        "avg_mae": round(float(trades_df["MAE_%"].mean()), 3) if "MAE_%" in trades_df.columns else 0.0,
        "avg_mfe": round(float(trades_df["MFE_%"].mean()), 3) if "MFE_%" in trades_df.columns else 0.0,
        "psr_pct": psr,
        "dsr_pct": dsr,
    }


def build_cost_stress_matrix(trades_df: pd.DataFrame, initial_cash: float) -> pd.DataFrame:
    """
    Evaluate strategy survival under 1.0x, 1.5x, 2.0x, and 3.0x total execution friction
    (Fees + Slippage + adverse Funding).
    """
    if trades_df is None or trades_df.empty:
        return pd.DataFrame()

    has_parts = all(c in trades_df.columns for c in ("GrossPnL", "Fees", "Slippage", "Funding"))
    if not has_parts:
        return pd.DataFrame()

    gross = trades_df["GrossPnL"].astype(float)
    fees = trades_df["Fees"].astype(float)
    slip = trades_df["Slippage"].astype(float)
    fund = trades_df["Funding"].astype(float)

    rows = []
    for mult in (1.0, 1.5, 2.0, 3.0):
        # GrossPnL already reflects entry/exit fill prices (which include 1x slippage),
        # so add (mult - 1) * slippage as incremental adverse drag.
        stressed_pnl = gross - (fees * mult) - (slip * (mult - 1.0)) + np.where(fund < 0, fund * mult, fund)
        wins = stressed_pnl[stressed_pnl > 0]
        losses = stressed_pnl[stressed_pnl <= 0]
        pf = float(wins.sum() / abs(losses.sum())) if abs(losses.sum()) > 0 else (99.0 if wins.sum() > 0 else 0.0)
        net = float(stressed_pnl.sum())
        rows.append({
            "Friction Multiplier": f"{mult:.1f}x",
            "Net PnL ($)": round(net, 2),
            "Return (%)": round((net / max(initial_cash, 1e-9)) * 100.0, 2),
            "Win Rate (%)": round((stressed_pnl > 0).mean() * 100.0, 1),
            "Profit Factor": round(pf, 2),
            "Status": "ROBUST" if pf >= 1.25 else ("MARGINAL" if pf >= 1.0 else "FAILS"),
        })
    return pd.DataFrame(rows)


# ==========================================
# PLOTLY VISUALIZATIONS
# ==========================================
def build_mae_mfe_figure(trades_df: pd.DataFrame) -> go.Figure:
    """Scatter plot of MAE % vs MFE % per trade to diagnose SL tightness & TP capture."""
    fig = go.Figure()
    if trades_df is None or trades_df.empty or "MAE_%" not in trades_df.columns:
        fig.update_layout(template="plotly_dark", title="MAE / MFE Analysis (No Data)")
        return fig

    wins = trades_df[trades_df["PnL"] > 0]
    losses = trades_df[trades_df["PnL"] <= 0]

    fig.add_trace(
        go.Scatter(
            x=wins["MAE_%"],
            y=wins["MFE_%"],
            mode="markers",
            name="Winning Trades",
            marker=dict(color="#10B981", size=8, opacity=0.75),
            hovertemplate="Win | MAE: %{x:.2f}% | MFE: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=losses["MAE_%"],
            y=losses["MFE_%"],
            mode="markers",
            name="Losing Trades",
            marker=dict(color="#F43F5E", size=8, opacity=0.75, symbol="x"),
            hovertemplate="Loss | MAE: %{x:.2f}% | MFE: %{y:.2f}%<extra></extra>",
        )
    )

    max_v = max(float(trades_df["MAE_%"].max()), float(trades_df["MFE_%"].max()), 1.0)
    fig.add_trace(
        go.Scatter(
            x=[0, max_v],
            y=[0, max_v],
            mode="lines",
            name="1:1 Diagonal",
            line=dict(color="#6B7280", dash="dot", width=1),
        )
    )

    fig.update_layout(
        template="plotly_dark",
        title="MAE vs. MFE Exit Efficiency (Intrabar 1m Excursion)",
        xaxis_title="Max Adverse Excursion (MAE %)",
        yaxis_title="Max Favorable Excursion (MFE %)",
        height=420,
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
    )
    return fig


def build_monthly_returns_figure(trades_df: pd.DataFrame, initial_cash: float) -> go.Figure:
    df = trades_df.copy()
    df["ExitTime"] = pd.to_datetime(df["ExitTime"])
    df["YM"] = df["ExitTime"].dt.strftime("%Y-%m")
    monthly = df.groupby("YM")["PnL"].sum().reset_index()
    monthly["Ret_%"] = (monthly["PnL"] / max(initial_cash, 1e-9)) * 100.0
    colors = ["#10B981" if v >= 0 else "#F43F5E" for v in monthly["PnL"]]

    fig = go.Figure(
        go.Bar(
            x=monthly["YM"],
            y=monthly["Ret_%"],
            marker_color=colors,
            text=[f"{v:+.1f}%" for v in monthly["Ret_%"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        title="Monthly Return Attribution (% of Initial Capital)",
        xaxis_title="Month",
        yaxis_title="Return (%)",
        height=360,
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
    )
    return fig


def build_ist_heatmap_figure(trades_df: pd.DataFrame, metric: str = "Total PnL") -> go.Figure:
    df = trades_df.copy()
    et = pd.to_datetime(df["EntryTime"])
    df["Hour"] = et.dt.hour
    df["DOW"] = et.dt.day_name()
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    if metric == "Win Rate (%)":
        piv = df.assign(Win=(df["PnL"] > 0).astype(float) * 100.0).pivot_table(
            index="DOW", columns="Hour", values="Win", aggfunc="mean"
        )
        colorscale = "RdYlGn"
        zmid = 50.0
    elif metric == "Trade Count":
        piv = df.pivot_table(index="DOW", columns="Hour", values="PnL", aggfunc="count")
        colorscale = "Blues"
        zmid = None
    elif metric == "Expectancy ($)":
        piv = df.pivot_table(index="DOW", columns="Hour", values="PnL", aggfunc="mean")
        colorscale = "RdYlGn"
        zmid = 0.0
    else:
        piv = df.pivot_table(index="DOW", columns="Hour", values="PnL", aggfunc="sum")
        colorscale = "RdYlGn"
        zmid = 0.0

    piv = piv.reindex(index=dow_order, columns=list(range(24)))

    fig = go.Figure(
        go.Heatmap(
            z=piv.values,
            x=[f"{h:02d}:00" for h in range(24)],
            y=dow_order,
            colorscale=colorscale,
            zmid=zmid,
            hoverongaps=False,
        )
    )
    fig.update_layout(
        template="plotly_dark",
        title=f"IST Entry Hour x Day-of-Week Heatmap ({metric})",
        xaxis_title="Entry Hour (IST)",
        yaxis_title="Day of Week",
        height=380,
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
    )
    return fig


# ==========================================
# MONTE CARLO SIMULATOR
# ==========================================
def run_monte_carlo(
    trades_df: pd.DataFrame,
    initial_cash: float,
    n_sims: int = 1000,
    mode: str = "Additive (PnL)",
    sampling: str = "Shuffle (Permutation)",
) -> Tuple[Dict[str, float], go.Figure]:
    rng = np.random.default_rng(42)
    n_trades = len(trades_df)
    if n_trades == 0:
        return {
            "median_equity": initial_cash,
            "p5_equity": initial_cash,
            "p95_equity": initial_cash,
            "median_dd_pct": 0.0,
            "p95_worst_dd_pct": 0.0,
            "risk_of_50_dd_pct": 0.0,
        }, go.Figure()

    use_comp = "Compounded" in mode
    vals = trades_df["ReturnPct"].to_numpy(dtype=np.float64) if use_comp else trades_df["PnL"].to_numpy(dtype=np.float64)

    paths = np.empty((n_sims, n_trades + 1), dtype=np.float64)
    paths[:, 0] = initial_cash
    max_dds = np.empty(n_sims, dtype=np.float64)

    for s in range(n_sims):
        if "Bootstrap" in sampling:
            sample = rng.choice(vals, size=n_trades, replace=True)
        else:
            sample = rng.permutation(vals)

        if use_comp:
            eq = initial_cash * np.cumprod(np.maximum(1.0 + sample, 0.01))
        else:
            eq = initial_cash + np.cumsum(sample)

        paths[s, 1:] = eq
        full_p = paths[s]
        peaks = np.maximum.accumulate(full_p)
        dds = np.where(peaks > 0, (full_p - peaks) / peaks * 100.0, 0.0)
        max_dds[s] = abs(float(dds.min()))

    final_eq = paths[:, -1]
    p5_curve = np.percentile(paths, 5, axis=0)
    p50_curve = np.percentile(paths, 50, axis=0)
    p95_curve = np.percentile(paths, 95, axis=0)
    x_axis = np.arange(n_trades + 1)

    fig = go.Figure()
    # Plot up to 40 faint sample paths
    for s in range(min(40, n_sims)):
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=paths[s],
                mode="lines",
                line=dict(color="rgba(148, 163, 184, 0.12)", width=1),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.add_trace(go.Scatter(x=x_axis, y=p95_curve, name="95th Percentile", line=dict(color="#38BDF8", width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=x_axis, y=p50_curve, name="Median (50th)", line=dict(color="#10B981", width=2.5)))
    fig.add_trace(go.Scatter(x=x_axis, y=p5_curve, name="Worst 5% (5th)", line=dict(color="#F43F5E", width=2, dash="dash")))

    fig.update_layout(
        template="plotly_dark",
        title=f"Monte Carlo Equity Cone ({n_sims:,} runs | {sampling} | {mode})",
        xaxis_title="Trade #",
        yaxis_title="Equity ($)",
        height=420,
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
    )

    summary = {
        "median_equity": float(np.median(final_eq)),
        "p5_equity": float(np.percentile(final_eq, 5)),
        "p95_equity": float(np.percentile(final_eq, 95)),
        "median_dd_pct": float(np.median(max_dds)),
        "p95_worst_dd_pct": float(np.percentile(max_dds, 95)),
        "risk_of_50_dd_pct": float((max_dds >= 50.0).mean() * 100.0),
    }
    return summary, fig


# ==========================================
# WALK-FORWARD HELPERS (SINGLE & MULTI-FOLD PURGED)
# ==========================================
def split_walk_forward_dates(full_df: pd.DataFrame, is_pct: int = 70) -> Tuple[date, date, date, date]:
    idx = full_df.index
    n = len(idx)
    split_pos = max(1, min(n - 2, int(n * (is_pct / 100.0))))
    is_start = idx[0].date()
    is_end = idx[split_pos - 1].date()
    oos_start = idx[split_pos].date()
    oos_end = idx[-1].date()
    return is_start, is_end, oos_start, oos_end


def build_rolling_wfo_folds(
    full_df: pd.DataFrame,
    n_folds: int = 4,
    is_ratio: float = 0.7,
    embargo_days: int = 2,
) -> List[Dict[str, Any]]:
    """Build rolling purged IS/OOS folds with an embargo gap to prevent boundary leakage."""
    d_min = full_df.index[0].date()
    d_max = full_df.index[-1].date()
    total_days = max((d_max - d_min).days, 1)
    fold_span = max(total_days // n_folds, 10)

    folds: List[Dict[str, Any]] = []
    for k in range(n_folds):
        f_start = d_min + pd.Timedelta(days=k * fold_span)
        f_end = d_max if k == n_folds - 1 else min(d_max, f_start + pd.Timedelta(days=fold_span - 1))
        span = max((f_end - f_start).days, 4)
        is_days = max(int(span * is_ratio), 2)
        is_end = f_start + pd.Timedelta(days=is_days)
        oos_start = min(f_end, is_end + pd.Timedelta(days=embargo_days + 1))
        if oos_start >= f_end:
            continue
        folds.append({
            "fold": k + 1,
            "is_start": f_start,
            "is_end": is_end,
            "oos_start": oos_start,
            "oos_end": f_end,
        })
    return folds


def build_walk_forward_table(is_stats: pd.Series, oos_stats: pd.Series) -> pd.DataFrame:
    metrics = [
        "Return [%]",
        "CAGR [%]",
        "Sharpe Ratio",
        "Profit Factor",
        "Win Rate [%]",
        "Max. Drawdown [%]",
        "# Trades",
        "Total Fees [$]",
        "Total Funding [$]",
    ]
    rows = []
    for m in metrics:
        iv = is_stats.get(m, "N/A")
        ov = oos_stats.get(m, "N/A")
        rows.append({"Metric": m, "In-Sample": str(iv), "Out-of-Sample": str(ov)})
    return pd.DataFrame(rows)


# ==========================================
# STRATEGY VAULT (JSON PERSISTENCE)
# ==========================================
def save_strategy_to_vault(name: str, payload: Dict[str, Any]) -> str:
    safe = re.sub(r"[^A-Za-z0-9_\-]+", "_", name.strip()).strip("_") or "strategy"
    fname = f"{safe}.json"
    record = dict(payload)
    record["name"] = name.strip()
    record["saved_at_ist"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    (VAULT_DIR / fname).write_text(json.dumps(record, indent=2), encoding="utf-8")
    return fname


def list_vault_strategies() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for f in sorted(VAULT_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            data["_filename"] = f.name
            items.append(data)
        except Exception:
            continue
    return items


def delete_strategy_from_vault(filename: str) -> None:
    (VAULT_DIR / filename).unlink(missing_ok=True)
