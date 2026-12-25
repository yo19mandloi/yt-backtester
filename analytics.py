import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

VAULT_DIR = Path("vault")
VAULT_DIR.mkdir(exist_ok=True)

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ==========================================
# QUANT METRICS
# ==========================================
def compute_quant_metrics(trades_df: pd.DataFrame) -> dict:
    """Computes expectancy, payoff ratio, max losing streak, and Long/Short split."""
    if trades_df is None or trades_df.empty:
        return {
            "expectancy": 0.0,
            "payoff_ratio": 0.0,
            "max_consec_losses": 0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "long_count": 0,
            "long_wr": 0.0,
            "long_pnl": 0.0,
            "short_count": 0,
            "short_wr": 0.0,
            "short_pnl": 0.0,
        }

    pnls = pd.to_numeric(trades_df["PnL"], errors="coerce").fillna(0.0).to_numpy()
    sizes = pd.to_numeric(trades_df["Size"], errors="coerce").fillna(0.0).to_numpy()

    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]

    win_rate = len(wins) / len(pnls) if len(pnls) > 0 else 0.0
    loss_rate = len(losses) / len(pnls) if len(pnls) > 0 else 0.0
    avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss = float(abs(losses.mean())) if len(losses) > 0 else 0.0

    expectancy = (win_rate * avg_win) - (loss_rate * avg_loss)
    payoff_ratio = (avg_win / avg_loss) if avg_loss > 0 else 0.0

    max_streak = 0
    cur_streak = 0
    for p in pnls:
        if p < 0:
            cur_streak += 1
            if cur_streak > max_streak:
                max_streak = cur_streak
        else:
            cur_streak = 0

    long_pnls = pnls[sizes > 0]
    short_pnls = pnls[sizes < 0]

    return {
        "expectancy": round(expectancy, 2),
        "payoff_ratio": round(payoff_ratio, 2),
        "max_consec_losses": int(max_streak),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "long_count": int(len(long_pnls)),
        "long_wr": round((long_pnls > 0).mean() * 100.0, 1) if len(long_pnls) > 0 else 0.0,
        "long_pnl": round(float(long_pnls.sum()), 2) if len(long_pnls) > 0 else 0.0,
        "short_count": int(len(short_pnls)),
        "short_wr": round((short_pnls > 0).mean() * 100.0, 1) if len(short_pnls) > 0 else 0.0,
        "short_pnl": round(float(short_pnls.sum()), 2) if len(short_pnls) > 0 else 0.0,
    }


# ==========================================
# MONTHLY RETURNS HEATMAP
# ==========================================
def build_monthly_returns_figure(trades_df: pd.DataFrame, initial_cash: float) -> go.Figure:
    """Builds a Year x Month heatmap of returns (% of initial capital) plus YTD."""
    df = trades_df.copy()
    df["ExitTime"] = pd.to_datetime(df["ExitTime"])
    df["Year"] = df["ExitTime"].dt.year
    df["Month"] = df["ExitTime"].dt.month
    df["RetPct"] = (pd.to_numeric(df["PnL"], errors="coerce").fillna(0.0) / float(initial_cash)) * 100.0

    pivot = df.pivot_table(index="Year", columns="Month", values="RetPct", aggfunc="sum")
    pivot = pivot.reindex(columns=range(1, 13))
    pivot["YTD"] = pivot.sum(axis=1, min_count=1)

    years = [str(y) for y in pivot.index]
    x_labels = MONTH_LABELS + ["YTD"]
    z_vals = pivot.to_numpy(dtype=float)

    text_vals = [
        [f"{v:+.1f}%" if np.isfinite(v) else "" for v in row]
        for row in z_vals
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=x_labels,
            y=years,
            text=text_vals,
            texttemplate="%{text}",
            colorscale="RdYlGn",
            zmid=0,
            hovertemplate="<b>%{y} %{x}</b><br>Return: %{z:.2f}%<extra></extra>",
            colorbar=dict(title="Return %"),
        )
    )
    fig.update_layout(
        title="Monthly Returns (% of Initial Capital)",
        xaxis_title="Month",
        yaxis_title="Year",
        yaxis=dict(autorange="reversed"),
        height=max(240, 90 * len(years) + 120),
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


# ==========================================
# IST HOUR & DAY HEATMAP
# ==========================================
def build_ist_heatmap_figure(trades_df: pd.DataFrame, metric: str = "Total PnL") -> go.Figure:
    """Builds a Day-of-Week x IST Entry Hour heatmap."""
    df = trades_df.copy()
    df["EntryTime"] = pd.to_datetime(df["EntryTime"])
    df["Day"] = df["EntryTime"].dt.day_name()
    df["Hour"] = df["EntryTime"].dt.hour
    df["PnL"] = pd.to_numeric(df["PnL"], errors="coerce").fillna(0.0)
    df["IsWin"] = (df["PnL"] > 0).astype(float) * 100.0

    if metric == "Win Rate (%)":
        pivot = df.pivot_table(index="Day", columns="Hour", values="IsWin", aggfunc="mean")
        colorscale, zmid, fmt, cb_title = "RdYlGn", 50, "{:.0f}%", "Win Rate %"
    elif metric == "Trade Count":
        pivot = df.pivot_table(index="Day", columns="Hour", values="PnL", aggfunc="count")
        colorscale, zmid, fmt, cb_title = "Blues", None, "{:.0f}", "Trades"
    else:
        pivot = df.pivot_table(index="Day", columns="Hour", values="PnL", aggfunc="sum")
        colorscale, zmid, fmt, cb_title = "RdYlGn", 0, "{:+.1f}", "PnL"

    pivot = pivot.reindex(index=DAY_ORDER, columns=range(24))
    z_vals = pivot.to_numpy(dtype=float)
    text_vals = [
        [fmt.format(v) if np.isfinite(v) else "" for v in row]
        for row in z_vals
    ]

    heatmap_kwargs = dict(
        z=z_vals,
        x=[f"{h:02d}" for h in range(24)],
        y=[d[:3] for d in DAY_ORDER],
        text=text_vals,
        texttemplate="%{text}",
        colorscale=colorscale,
        hovertemplate="<b>%{y} %{x}:00 IST</b><br>" + metric + ": %{z:.2f}<extra></extra>",
        colorbar=dict(title=cb_title),
    )
    if zmid is not None:
        heatmap_kwargs["zmid"] = zmid

    fig = go.Figure(data=go.Heatmap(**heatmap_kwargs))
    fig.update_layout(
        title=f"IST Entry Time Performance — {metric}",
        xaxis_title="Entry Hour (IST)",
        yaxis_title="Day of Week",
        yaxis=dict(autorange="reversed"),
        height=380,
        margin=dict(l=40, r=20, t=50, b=40),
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
    seed: int = 42,
) -> tuple[dict, go.Figure]:
    """Randomly reshuffles trade sequence to estimate realistic drawdown and equity bands."""
    rng = np.random.default_rng(seed)
    n_trades = len(trades_df)
    start_col = np.full((n_sims, 1), float(initial_cash))

    if mode == "Compounded (ReturnPct)" and "ReturnPct" in trades_df.columns:
        rets = pd.to_numeric(trades_df["ReturnPct"], errors="coerce").fillna(0.0).to_numpy()
        rets = np.clip(rets, -0.99, 5.0)
        shuffled = rng.permuted(np.tile(rets, (n_sims, 1)), axis=1)
        curves = np.hstack([start_col, float(initial_cash) * np.cumprod(1.0 + shuffled, axis=1)])
        actual_curve = np.concatenate([[float(initial_cash)], float(initial_cash) * np.cumprod(1.0 + rets)])
    else:
        pnls = pd.to_numeric(trades_df["PnL"], errors="coerce").fillna(0.0).to_numpy()
        shuffled = rng.permuted(np.tile(pnls, (n_sims, 1)), axis=1)
        curves = np.hstack([start_col, float(initial_cash) + np.cumsum(shuffled, axis=1)])
        actual_curve = np.concatenate([[float(initial_cash)], float(initial_cash) + np.cumsum(pnls)])

    curves = np.maximum(curves, 0.0)
    peaks = np.maximum.accumulate(curves, axis=1)
    dd_pct = np.where(peaks > 0, (curves - peaks) / peaks * 100.0, 0.0)
    max_dds = dd_pct.min(axis=1)  # negative percentages
    final_eq = curves[:, -1]

    summary = {
        "median_equity": round(float(np.percentile(final_eq, 50)), 2),
        "p5_equity": round(float(np.percentile(final_eq, 5)), 2),
        "p95_equity": round(float(np.percentile(final_eq, 95)), 2),
        "median_dd_pct": round(float(np.percentile(max_dds, 50)), 2),
        "p95_worst_dd_pct": round(float(np.percentile(max_dds, 5)), 2),
        "risk_of_50_dd_pct": round(float((max_dds <= -50.0).mean() * 100.0), 1),
        "profitable_sims_pct": round(float((final_eq > initial_cash).mean() * 100.0), 1),
    }

    x_axis = np.arange(n_trades + 1)
    fig = go.Figure()

    # Plot up to 80 sample faded paths
    sample_count = min(80, n_sims)
    for i in range(sample_count):
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=curves[i],
                mode="lines",
                line=dict(width=1, color="rgba(150, 150, 150, 0.15)"),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    p5 = np.percentile(curves, 5, axis=0)
    p50 = np.percentile(curves, 50, axis=0)
    p95 = np.percentile(curves, 95, axis=0)

    fig.add_trace(go.Scatter(x=x_axis, y=p95, name="95th Percentile (Best)", line=dict(color="#2ecc71", width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=x_axis, y=p50, name="50th Percentile (Median)", line=dict(color="#3498db", width=2.5)))
    fig.add_trace(go.Scatter(x=x_axis, y=p5, name="5th Percentile (Worst)", line=dict(color="#e74c3c", width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=x_axis, y=actual_curve, name="Actual Backtest", line=dict(color="#f39c12", width=2.5)))

    fig.update_layout(
        title=f"Monte Carlo Simulation ({n_sims:,} runs — {mode})",
        xaxis_title="Trade Number",
        yaxis_title="Equity",
        height=440,
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return summary, fig


# ==========================================
# WALK-FORWARD HELPERS
# ==========================================
def split_walk_forward_dates(full_df: pd.DataFrame, is_pct: int = 70):
    """Splits full_df index into (is_start, is_end, oos_start, oos_end) date objects."""
    n = len(full_df)
    split_idx = max(1, min(n - 2, int(n * (is_pct / 100.0))))
    is_start = full_df.index[0].date()
    is_end = full_df.index[split_idx].date()
    oos_start = (pd.Timestamp(is_end) + pd.Timedelta(days=1)).date()
    oos_end = full_df.index[-1].date()
    if oos_start > oos_end:
        oos_start = is_end
    return is_start, is_end, oos_start, oos_end


def build_walk_forward_table(is_stats, oos_stats) -> pd.DataFrame:
    metrics = [
        ("Return [%]", "{:.2f}%"),
        ("Win Rate [%]", "{:.1f}%"),
        ("Profit Factor", "{:.2f}"),
        ("Max. Drawdown [%]", "{:.2f}%"),
        ("Sharpe Ratio", "{:.2f}"),
        ("# Trades", "{:.0f}"),
    ]
    rows = []
    for key, fmt in metrics:
        iv = is_stats.get(key, np.nan)
        ov = oos_stats.get(key, np.nan)
        iv_str = fmt.format(float(iv)) if pd.notna(iv) else "N/A"
        ov_str = fmt.format(float(ov)) if pd.notna(ov) else "N/A"
        rows.append({"Metric": key, "In-Sample": iv_str, "Out-of-Sample": ov_str})
    return pd.DataFrame(rows)


# ==========================================
# FULL-CODE STRATEGY VAULT (JSON)
# ==========================================
def _slugify(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return clean or f"strategy_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def save_strategy_to_vault(name: str, payload: dict) -> str:
    filename = f"{_slugify(name)}.json"
    record = dict(payload)
    record["name"] = name.strip() or filename
    record["saved_at_ist"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    (VAULT_DIR / filename).write_text(json.dumps(record, indent=2), encoding="utf-8")
    return filename


def list_vault_strategies() -> list[dict]:
    items = []
    for path in sorted(VAULT_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            data["_filename"] = path.name
            items.append(data)
        except Exception:
            continue
    return items


def delete_strategy_from_vault(filename: str) -> None:
    (VAULT_DIR / filename).unlink(missing_ok=True)
