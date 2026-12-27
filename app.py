import json
import os
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from analytics import (
    build_cost_stress_matrix,
    build_ist_heatmap_figure,
    build_mae_mfe_figure,
    build_monthly_returns_figure,
    build_rolling_wfo_folds,
    build_walk_forward_table,
    compute_quant_metrics,
    delete_strategy_from_vault,
    list_vault_strategies,
    run_monte_carlo,
    save_strategy_to_vault,
    split_walk_forward_dates,
)
from engine import (
    DATA_DIR,
    ExecutionConfig,
    FractionalBacktest,
    HISTORY_FILE,
    SESSION_PRESETS,
    apply_warmup_and_date_filter,
    audit_strategy_code,
    compare_trades,
    execute_backtest,
    fetch_youtube_transcript,
    load_and_prepare_csv,
    parse_strategy_inputs,
    parse_tradingview_trades_csv,
    read_single_ohlcv,
    save_to_history,
)
from prompts import (
    ai_audit_results,
    ai_extract_rules,
    ai_fix_strategy_code,
    ai_generate_pinescript,
    ai_generate_strategy_code,
    get_gemini_client,
)

# ==========================================
# PAGE CONFIG & PASSWORD GATE
# ==========================================
st.set_page_config(page_title="Strategy Lab Pro | Sub-Bar Quant Backtester", layout="wide")

# ==========================================
# INSTITUTIONAL AI QUANT DASHBOARD THEME
# ==========================================
def inject_pro_dashboard_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        :root {
            --bg-canvas: #070B14;
            --bg-sidebar: #0B1120;
            --bg-surface: #0E1626;
            --bg-card: linear-gradient(180deg, rgba(17, 26, 46, 0.94) 0%, rgba(11, 17, 32, 0.98) 100%);
            --border-subtle: rgba(148, 163, 184, 0.14);
            --border-accent: rgba(16, 185, 129, 0.42);
            --text-primary: #E6EDF7;
            --text-muted: #94A3B8;
            --accent-emerald: #10B981;
            --accent-cyan: #38BDF8;
            --accent-rose: #F43F5E;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--text-primary);
        }

        .stApp {
            background-color: var(--bg-canvas);
            background-image:
                radial-gradient(ellipse 80% 35% at 50% -8%, rgba(16, 185, 129, 0.11), transparent 60%),
                radial-gradient(ellipse 50% 30% at 88% 0%, rgba(56, 189, 248, 0.08), transparent 55%);
        }

        .block-container {
            padding-top: 1.4rem !important;
            padding-bottom: 3rem !important;
            max-width: 1480px;
        }

        /* Sidebar terminal styling */
        section[data-testid="stSidebar"] {
            background: var(--bg-sidebar) !important;
            border-right: 1px solid var(--border-subtle) !important;
        }
        section[data-testid="stSidebar"] .stMarkdown h1,
        section[data-testid="stSidebar"] .stMarkdown h2,
        section[data-testid="stSidebar"] .stMarkdown h3 {
            color: #F1F5F9 !important;
            letter-spacing: -0.01em;
        }

        /* Pro Hero Banner */
        .pro-hero {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 1.05rem 1.35rem;
            margin-bottom: 1.1rem;
            border-radius: 14px;
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.96) 0%, rgba(11, 17, 32, 0.92) 60%, rgba(6, 78, 59, 0.22) 100%);
            border: 1px solid rgba(148, 163, 184, 0.16);
            box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
        }
        .pro-hero-left {
            display: flex;
            flex-direction: column;
            gap: 0.22rem;
        }
        .pro-brand-row {
            display: flex;
            align-items: center;
            gap: 0.65rem;
        }
        .pro-brand-title {
            font-size: 1.42rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: #F8FAFC;
            margin: 0;
        }
        .pro-badge {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.22rem 0.58rem;
            border-radius: 999px;
            color: #34D399;
            background: rgba(16, 185, 129, 0.13);
            border: 1px solid rgba(16, 185, 129, 0.35);
        }
        .pro-subtitle {
            font-size: 0.83rem;
            color: var(--text-muted);
            margin: 0;
        }
        .pro-telemetry-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
        }
        .pro-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            padding: 0.34rem 0.72rem;
            border-radius: 9px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            color: #CBD5E1;
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.16);
        }
        .pro-pill strong {
            color: #F8FAFC;
            font-weight: 600;
        }
        .pro-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #10B981;
            box-shadow: 0 0 8px rgba(16, 185, 129, 0.85);
        }

        /* Segmented Pill Navigation Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
            background: rgba(15, 23, 42, 0.85);
            padding: 0.35rem;
            border-radius: 12px;
            border: 1px solid var(--border-subtle);
            margin-bottom: 1rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 9px !important;
            padding: 0.5rem 1.05rem !important;
            color: #94A3B8 !important;
            font-weight: 500 !important;
            font-size: 0.88rem !important;
            border: 1px solid transparent !important;
            transition: all 0.16s ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            color: #E2E8F0 !important;
            background: rgba(30, 41, 59, 0.6) !important;
        }
        .stTabs [aria-selected="true"] {
            color: #ECFDF5 !important;
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.22), rgba(56, 189, 248, 0.12)) !important;
            border: 1px solid rgba(16, 185, 129, 0.45) !important;
            font-weight: 600 !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* Institutional Metric Cards */
        div[data-testid="stMetric"] {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 0.85rem 1rem !important;
            box-shadow: 0 4px 16px rgba(2, 6, 23, 0.35);
            transition: border-color 0.18s ease, transform 0.18s ease;
        }
        div[data-testid="stMetric"]:hover {
            border-color: var(--border-accent);
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.74rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.045em;
            color: #94A3B8 !important;
        }
        div[data-testid="stMetricValue"] {
            font-family: 'JetBrains Mono', monospace !important;
            font-variant-numeric: tabular-nums;
            font-size: 1.38rem !important;
            font-weight: 700 !important;
            color: #F8FAFC !important;
        }
        div[data-testid="stMetricDelta"] {
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.76rem !important;
        }

        /* Primary & Secondary Buttons */
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #059669 0%, #10B981 100%) !important;
            color: #02130D !important;
            font-weight: 700 !important;
            border: none !important;
            border-radius: 9px !important;
            letter-spacing: 0.01em;
            box-shadow: 0 4px 14px rgba(16, 185, 129, 0.28);
            transition: all 0.16s ease;
        }
        .stButton > button[kind="primary"]:hover {
            filter: brightness(1.08);
            box-shadow: 0 6px 20px rgba(16, 185, 129, 0.42);
        }
        .stButton > button[kind="secondary"], .stDownloadButton > button {
            background: rgba(15, 23, 42, 0.85) !important;
            color: #E2E8F0 !important;
            border: 1px solid rgba(148, 163, 184, 0.22) !important;
            border-radius: 9px !important;
            font-weight: 500 !important;
        }
        .stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {
            border-color: var(--border-accent) !important;
            color: #FFFFFF !important;
        }

        /* Inputs, Textareas, Expanders & DataFrames */
        .stTextInput input, .stNumberInput input, .stTextArea textarea, div[data-baseweb="select"] > div {
            background-color: #0B1221 !important;
            border: 1px solid rgba(148, 163, 184, 0.18) !important;
            border-radius: 9px !important;
            color: #F1F5F9 !important;
        }
        .stTextArea textarea {
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.82rem !important;
        }
        div[data-testid="stExpander"] {
            background: rgba(14, 22, 38, 0.72) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 12px !important;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            overflow: hidden;
        }
        hr {
            border-color: rgba(148, 163, 184, 0.12) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

inject_pro_dashboard_theme()


def get_secret(key: str, default: str = "") -> str:
    val = os.getenv(key)
    if val:
        return val
    try:
        return str(st.secrets.get(key, default))
    except Exception:
        return default


def check_password_gate() -> None:
    app_password = get_secret("APP_PASSWORD", "").strip()
    if not app_password or st.session_state.get("authenticated", False):
        return

    st.title("Strategy Lab Pro")
    st.caption("Protected workspace. Enter your app password to continue.")
    entered = st.text_input("App Password", type="password")
    if st.button("Unlock", type="primary"):
        if entered == app_password:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.stop()


check_password_gate()


@st.cache_resource(show_spinner=False)
def cached_load_csv(filepath, resample_tf, align_utc, use_session, sess_start, sess_end):
    return load_and_prepare_csv(filepath, resample_tf, align_utc, use_session, sess_start, sess_end)


# ==========================================
# SESSION STATE INIT
# ==========================================
for key, default in {
    "source_text": "",
    "extracted_rules": "",
    "strategy_code": "",
    "strategy_params": {},
    "pine_code": "",
    "last_stats": None,
    "last_trades": None,
    "last_funding": None,
    "last_plot_html": None,
    "ai_verdict": "",
    "last_props": {
        "trade_on_close": False,
        "leverage": 1,
        "hedging": False,
        "order_size_mode": "Strategy Default (Code)",
        "order_size_val": 1.0,
    },
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.title("Settings & Data Vault")

secret_api_key = get_secret("GEMINI_API_KEY", "").strip()
if secret_api_key:
    st.sidebar.caption("Gemini API key loaded securely from Secrets.")
    manual_api_key = st.sidebar.text_input(
        "Override API Key (optional)",
        value="",
        type="password",
        placeholder="Leave blank to use Secrets key",
    )
    api_key = manual_api_key.strip() or secret_api_key
else:
    api_key = st.sidebar.text_input(
        "Gemini API Key",
        value="",
        type="password",
        help="Add GEMINI_API_KEY to Streamlit Secrets so you do not have to paste it each time.",
    ).strip()

model_name = st.sidebar.selectbox(
    "Gemini Model",
    options=["gemini-helium", "gemini-4-neon", "gemini-3.5-flash-lite"],
    index=0,
)

st.sidebar.divider()
st.sidebar.subheader("1. Local CSV Data Vault")
uploaded_files = st.sidebar.file_uploader(
    "Upload 1 or multiple CSV / ZIP files",
    type=["csv", "zip"],
    accept_multiple_files=True,
    help="Select multiple Binance monthly .zip or TradingView .csv files at once to merge.",
)

if uploaded_files:
    default_name = (
        Path(uploaded_files[0].name).stem
        if len(uploaded_files) == 1
        else f"merged_{len(uploaded_files)}_files"
    )
    save_name = st.sidebar.text_input("Save dataset as", value=default_name)

    if st.sidebar.button("Merge & Save Dataset", use_container_width=True, type="primary"):
        try:
            with st.spinner("Merging, normalizing UTC timestamps, and saving..."):
                frames = [read_single_ohlcv(f) for f in uploaded_files]
                merged_df = pd.concat(frames, ignore_index=True)
                merged_df = merged_df.drop_duplicates(subset=["time"]).sort_values("time")

                clean_name = save_name.strip() or "merged_dataset"
                if not clean_name.lower().endswith(".csv"):
                    clean_name += ".csv"

                merged_df.to_csv(DATA_DIR / clean_name, index=False)
            st.sidebar.success(f"Saved: {clean_name} ({len(merged_df):,} bars)")
            st.rerun()
        except Exception as e:
            st.sidebar.error(f"Merge failed: {e}")

saved_csvs = sorted([f.name for f in DATA_DIR.glob("*.csv")])
selected_csv = st.sidebar.selectbox("Select Saved Dataset", saved_csvs) if saved_csvs else None

if selected_csv:
    st.sidebar.download_button(
        "Download Selected CSV",
        data=(DATA_DIR / selected_csv).read_bytes(),
        file_name=selected_csv,
        mime="text/csv",
        use_container_width=True,
    )
    if st.sidebar.button("Delete Selected CSV", use_container_width=True):
        (DATA_DIR / selected_csv).unlink(missing_ok=True)
        st.rerun()

resample_tf = st.sidebar.selectbox(
    "Resample Timeframe",
    ["Raw (No Resample)", "5min", "15min", "30min", "1h", "2h", "4h", "1D"],
    index=0,
)
align_utc = st.sidebar.checkbox(
    "Align Resample to UTC (TradingView)",
    value=True,
    help="Aligns 4H/1H/1D IST candles to UTC closes (e.g., 4H at 01:30, 05:30, 09:30, 13:30 IST).",
)

st.sidebar.divider()
st.sidebar.subheader("2. IST Session Filter")
preset_choice = st.sidebar.selectbox("Session Preset", options=list(SESSION_PRESETS.keys()), index=4)
preset_enabled, preset_start, preset_end = SESSION_PRESETS[preset_choice]

if preset_choice == "Custom":
    use_session = st.sidebar.checkbox("Filter Entries by IST Session", value=True)
    col_s1, col_s2 = st.sidebar.columns(2)
    sess_start = col_s1.time_input("Start (IST)", value=preset_start, disabled=not use_session)
    sess_end = col_s2.time_input("End (IST)", value=preset_end, disabled=not use_session)
else:
    use_session = preset_enabled
    sess_start = preset_start
    sess_end = preset_end

st.sidebar.divider()
st.sidebar.subheader("3. Pro Execution & Friction")
initial_cash = st.sidebar.number_input("Initial Capital ($)", min_value=10.0, value=1000.0, step=100.0)

use_subbar_replay = st.sidebar.checkbox(
    "1m Sub-Bar Replay (Pro)",
    value=True,
    help="Evaluates signals on the resampled TF, but executes SL/TP/Trailing/Liquidation on underlying 1m bars.",
)
tie_breaker = st.sidebar.selectbox(
    "Intrabar SL vs. TP Tie-Breaker",
    options=["Conservative (SL First)", "OHLC Path (TV-like)", "Optimistic (TP First)"],
    index=0,
    help="Conservative assumes Stop Loss hits first whenever both SL and TP fall inside the same bar.",
)
limit_trade_through = st.sidebar.checkbox(
    "Require Limit Trade-Through",
    value=True,
    help="Limit/TP orders only fill when price trades strictly past the level (prevents optimistic touch fills).",
)

c_f1, c_f2 = st.sidebar.columns(2)
maker_pct = c_f1.number_input("Maker Fee (%)", min_value=0.0, value=0.02, step=0.005, format="%.4f")
taker_pct = c_f2.number_input("Taker Fee (%)", min_value=0.0, value=0.05, step=0.005, format="%.4f")

c_f3, c_f4 = st.sidebar.columns(2)
fee_tax_pct = c_f3.number_input(
    "Fee Tax / GST (%)",
    min_value=0.0,
    max_value=50.0,
    value=0.0,
    step=1.0,
    format="%.1f",
    help="Set to 18.0 for Delta Exchange India (18% GST on trading fees).",
)
funding_8h_pct = c_f4.number_input(
    "8h Funding (%)",
    min_value=-1.0,
    max_value=1.0,
    value=0.01,
    step=0.005,
    format="%.4f",
    help="Applied directly to equity & trade PnL at 05:30 / 13:30 / 21:30 IST. Positive = longs pay shorts.",
)

c_s1, c_s2 = st.sidebar.columns(2)
half_spread_pct = c_s1.number_input("Half-Spread (%)", min_value=0.0, value=0.01, step=0.005, format="%.4f")
base_slippage_pct = c_s2.number_input("Base Slippage (%)", min_value=0.0, value=0.01, step=0.005, format="%.4f")

c_s3, c_s4 = st.sidebar.columns(2)
vol_slippage_k = c_s3.number_input(
    "Vol Slippage k",
    min_value=0.0,
    max_value=1.0,
    value=0.05,
    step=0.01,
    format="%.3f",
    help="Adds k * (bar_high - bar_low)/close adverse slippage on market/stop fills.",
)
maint_margin_pct = c_s4.number_input(
    "Maint. Margin (%)",
    min_value=0.1,
    max_value=10.0,
    value=0.5,
    step=0.1,
    format="%.2f",
)

exclusive_orders = st.sidebar.checkbox("Exclusive Orders (1 trade at a time)", value=True)
use_fractional = st.sidebar.checkbox(
    "Fractional Sizing (for BTC/Crypto)",
    value=True,
    disabled=(FractionalBacktest is None),
)
auto_fix = st.sidebar.checkbox("Auto-Fix Code Errors (up to 3x)", value=True)
render_plot = st.sidebar.checkbox("Render Interactive Equity Chart", value=True)

# Load dataset & apply warmup + date filter
full_df = None
df = None
actual_warmup = 0
warmup_bars = 300

if selected_csv:
    try:
        full_df = cached_load_csv(
            str(DATA_DIR / selected_csv),
            resample_tf,
            align_utc,
            use_session,
            sess_start,
            sess_end,
        )
        min_date = full_df.index.min().date()
        max_date = full_df.index.max().date()

        st.sidebar.divider()
        st.sidebar.subheader("4. Date Range & Warmup")
        use_date_filter = st.sidebar.checkbox("Filter by Date Range", value=False)
        warmup_bars = st.sidebar.number_input(
            "Warmup Buffer (bars)",
            min_value=0,
            max_value=2000,
            value=300,
            step=50,
            help="Extra bars loaded before Start Date so indicators warm up accurately (entries blocked during warmup).",
        )
        if use_date_filter:
            d_c1, d_c2 = st.sidebar.columns(2)
            start_d = d_c1.date_input("Start Date", value=min_date, min_value=min_date, max_value=max_date)
            end_d = d_c2.date_input("End Date", value=max_date, min_value=min_date, max_value=max_date)
            df, actual_warmup = apply_warmup_and_date_filter(full_df, start_d, end_d, warmup_bars)
        else:
            df = full_df
    except Exception as e:
        st.error(f"Error loading CSV: {e}")


def build_exec_config(props: dict) -> ExecutionConfig:
    return ExecutionConfig(
        initial_cash=float(initial_cash),
        maker_fee_pct=float(maker_pct),
        taker_fee_pct=float(taker_pct),
        fee_tax_pct=float(fee_tax_pct),
        half_spread_pct=float(half_spread_pct),
        base_slippage_pct=float(base_slippage_pct),
        vol_slippage_k=float(vol_slippage_k),
        funding_rate_8h_pct=float(funding_8h_pct),
        leverage=float(props.get("leverage", 1)),
        maint_margin_rate=float(maint_margin_pct) / 100.0,
        exclusive_orders=bool(exclusive_orders),
        trade_on_close=bool(props.get("trade_on_close", False)),
        hedging=bool(props.get("hedging", False)),
        use_fractional=bool(use_fractional),
        use_subbar_replay=bool(use_subbar_replay),
        tie_breaker=str(tie_breaker),
        limit_trade_through=bool(limit_trade_through),
        order_size_mode=str(props.get("order_size_mode", "Strategy Default (Code)")),
        order_size_val=float(props.get("order_size_val", 1.0)),
    )


eff_maker = float(maker_pct) * (1.0 + float(fee_tax_pct) / 100.0)
eff_taker = float(taker_pct) * (1.0 + float(fee_tax_pct) / 100.0)

# ==========================================
# MAIN INTERFACE
# ==========================================
# Institutional AI Dashboard Header Banner
if df is not None and not df.empty:
    _raw_sub = df.attrs.get("raw_subbars")
    _sub_n = len(_raw_sub["ns"]) if isinstance(_raw_sub, dict) else 0
    _sub_active = bool(use_subbar_replay and _sub_n > len(df))
    _engine_pill = f"1m Sub-Bar ({_sub_n:,})" if _sub_active else "Signal-Bar"
    _ds_pill = f"{selected_csv} · {int(df['InTestWindow'].sum()):,} bars"
else:
    _engine_pill = "Standby"
    _ds_pill = "No Dataset Loaded"

st.markdown(
    f"""
    <div class="pro-hero">
      <div class="pro-hero-left">
        <div class="pro-brand-row">
          <h1 class="pro-brand-title">Strategy Lab Pro</h1>
          <span class="pro-badge">AI Quant Terminal</span>
        </div>
        <p class="pro-subtitle">Sub-bar perpetuals execution simulator · Institutional walk-forward, friction &amp; Monte Carlo suite</p>
      </div>
      <div class="pro-telemetry-row">
        <div class="pro-pill"><span class="pro-dot"></span><strong>{_engine_pill}</strong></div>
        <div class="pro-pill">DATA <strong>{_ds_pill}</strong></div>
        <div class="pro-pill">FEES <strong>{eff_maker:.3f}% / {eff_taker:.3f}%</strong></div>
        <div class="pro-pill">TIE <strong>{tie_breaker.split(" ")[0]}</strong></div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
tab_lab, tab_quant, tab_pine, tab_parity, tab_vault = st.tabs(
    ["Strategy Lab", "Quant Validation", "Pine Script v6 Export", "TV & Live Parity", "Vault & History"]
)

# ------------------------------------------
# TAB 1: STRATEGY LAB
# ------------------------------------------
with tab_lab:
    if df is not None and not df.empty:
        test_bars = int(df["InTestWindow"].sum())
        raw_sub = df.attrs.get("raw_subbars")
        sub_label = (
            f"1m Sub-Bar Replay ({len(raw_sub['ns']):,} sub-bars)"
            if (use_subbar_replay and isinstance(raw_sub, dict) and len(raw_sub["ns"]) > len(df))
            else "Signal-Bar Replay"
        )
        st.caption(
            f"Active dataset: **{selected_csv}** | **{test_bars:,} test bars** "
            f"(+{actual_warmup:,} warmup) | {df.index.min()} to {df.index.max()} (IST) | "
            f"**{sub_label}** | Maker/Taker: **{eff_maker:.4f}% / {eff_taker:.4f}%** | Tie-breaker: **{tie_breaker}**"
        )
    elif selected_csv:
        st.warning("Selected date range has 0 bars. Widen Start/End Date in the sidebar.")
        df = None
    else:
        st.info("Upload a TradingView OHLCV CSV or Binance ZIP files in the sidebar to begin.")

    st.subheader("Step 1: Input Strategy Source")
    input_mode = st.radio(
        "Choose input type",
        ["YouTube URL", "Manual Transcript / Plain English", "Paste Pine Script"],
        horizontal=True,
    )

    yt_url = ""
    manual_text = ""
    if input_mode == "YouTube URL":
        yt_url = st.text_input("YouTube Video or Shorts URL", placeholder="https://www.youtube.com/shorts/...")
    elif input_mode == "Manual Transcript / Plain English":
        manual_text = st.text_area("Paste transcript or describe your strategy rules", height=140)
    else:
        manual_text = st.text_area("Paste your TradingView Pine Script strategy", height=200)

    if st.button("Extract Strategy Rules", type="primary", disabled=not api_key):
        if input_mode == "YouTube URL" and not yt_url.strip():
            st.warning("Please enter a YouTube URL.")
        elif input_mode != "YouTube URL" and not manual_text.strip():
            st.warning("Please paste your text or Pine Script.")
        else:
            try:
                if input_mode == "YouTube URL":
                    with st.spinner("Fetching transcript..."):
                        src = fetch_youtube_transcript(yt_url)
                    label = yt_url
                else:
                    src = manual_text.strip()
                    label = input_mode

                st.session_state["source_text"] = src
                with st.spinner("Extracting rules with Gemini..."):
                    client = get_gemini_client(api_key)
                    rules = ai_extract_rules(client, model_name, src, label)
                    st.session_state["extracted_rules"] = rules
                    st.session_state["strategy_code"] = ""
                    st.session_state["strategy_params"] = {}
                    st.session_state["pine_code"] = ""
                    st.session_state["last_stats"] = None
                    st.session_state["ai_verdict"] = ""
                st.success("Rules extracted! Review and approve them below.")
            except Exception as e:
                st.error(f"Extraction failed: {e}")

    if st.session_state["source_text"]:
        with st.expander("View Raw Source Text"):
            st.write(st.session_state["source_text"])

    if st.session_state["extracted_rules"]:
        st.divider()
        st.subheader("Step 2: Review & Approve Rules")
        edited_rules = st.text_area(
            "Edit any missing or ambiguous rules before generating code:",
            value=st.session_state["extracted_rules"],
            height=260,
        )
        st.session_state["extracted_rules"] = edited_rules

        if st.button("Generate Pro Strategy Code", type="primary", disabled=not api_key):
            try:
                with st.spinner("Writing Strategy Lab Pro Python code..."):
                    client = get_gemini_client(api_key)
                    code = ai_generate_strategy_code(client, model_name, edited_rules, use_session)
                    st.session_state["strategy_code"] = code
                    st.session_state["strategy_params"] = {}
                st.success("Strategy code generated! Inspect the Pre-Flight Audit below before running.")
            except Exception as e:
                st.error(f"Code generation failed: {e}")

    if st.session_state["strategy_code"]:
        st.divider()
        st.subheader("Step 3: Pre-Flight Audit, Settings & Run Backtest")
        edited_code = st.text_area(
            "Generated Strategy Class (Editable):",
            value=st.session_state["strategy_code"],
            height=300,
        )
        st.session_state["strategy_code"] = edited_code

        # Automated AST Pre-Flight Code Audit
        audit_findings = audit_strategy_code(edited_code)
        if audit_findings:
            for item in audit_findings:
                sev = item["severity"]
                msg = f"**{item['title']}** — {item['detail']}"
                if sev == "ERROR":
                    st.error(msg)
                elif sev == "WARNING":
                    st.warning(msg)
                else:
                    st.info(msg)

        strategy_params = {}
        with st.expander("Strategy Settings (Inputs & Properties)", expanded=True):
            t_in, t_pr = st.tabs(["Inputs", "Properties"])

            with t_in:
                detected_inputs = parse_strategy_inputs(edited_code)
                if not detected_inputs:
                    st.caption("No editable class-level inputs detected in `GeneratedStrategy`.")
                else:
                    cols = st.columns(3)
                    saved_params = st.session_state.get("strategy_params", {})
                    for idx, (p_name, default_val) in enumerate(detected_inputs.items()):
                        label = p_name.replace("_", " ").title()
                        init_val = saved_params.get(p_name, default_val)
                        wkey = f"tv_in_{p_name}_{repr(default_val)}"
                        with cols[idx % 3]:
                            if isinstance(default_val, bool):
                                strategy_params[p_name] = st.checkbox(label, value=bool(init_val), key=wkey)
                            elif isinstance(default_val, int):
                                strategy_params[p_name] = int(
                                    st.number_input(label, value=int(init_val), step=1, key=wkey)
                                )
                            elif isinstance(default_val, float):
                                step_val = 0.01 if abs(default_val) < 1 else 0.1
                                strategy_params[p_name] = float(
                                    st.number_input(label, value=float(init_val), step=step_val, format="%.4f", key=wkey)
                                )
                            elif isinstance(default_val, str):
                                strategy_params[p_name] = st.text_input(label, value=str(init_val), key=wkey)

                    if st.button("Reset Inputs to Default"):
                        st.session_state["strategy_params"] = {}
                        for k in list(st.session_state.keys()):
                            if k.startswith("tv_in_"):
                                del st.session_state[k]
                        st.rerun()

            with t_pr:
                p1, p2, p3 = st.columns(3)
                trade_on_close = p1.checkbox("Fill Market Orders on Bar Close", value=False)
                leverage = p2.number_input("Leverage (x)", min_value=1, max_value=100, value=1, step=1)
                hedging = p3.checkbox("Allow Hedging (Long & Short)", value=False)

                p4, p5 = st.columns(2)
                order_size_mode = p4.selectbox(
                    "Order Size Type",
                    options=[
                        "Strategy Default (Code)",
                        "% Risk per Trade (SL-based)",
                        "Fixed Lots / Units",
                        "% of Equity",
                        "Fixed USDT / Cash",
                    ],
                    index=0,
                )
                default_val_map = {
                    "Strategy Default (Code)": 1.0,
                    "% Risk per Trade (SL-based)": 1.0,
                    "Fixed Lots / Units": 0.01,
                    "% of Equity": 10.0,
                    "Fixed USDT / Cash": 100.0,
                }
                order_size_val = p5.number_input(
                    "Order Size / Risk Value",
                    min_value=0.0001,
                    value=default_val_map[order_size_mode],
                    step=0.01 if order_size_mode == "Fixed Lots / Units" else 0.5,
                    format="%.4f",
                    disabled=(order_size_mode == "Strategy Default (Code)"),
                )

        st.session_state["strategy_params"] = strategy_params
        props_now = {
            "trade_on_close": trade_on_close,
            "leverage": leverage,
            "hedging": hedging,
            "order_size_mode": order_size_mode,
            "order_size_val": order_size_val,
        }
        st.session_state["last_props"] = props_now

        if st.button("Run Pro Backtest", type="primary", disabled=(df is None)):
            max_attempts = 4 if (auto_fix and api_key) else 1
            current_code = edited_code
            status_box = st.empty()
            exec_cfg = build_exec_config(props_now)

            for attempt in range(1, max_attempts + 1):
                try:
                    with st.spinner(f"Running Pro Sub-Bar Backtest (attempt {attempt}/{max_attempts})..."):
                        stats, trades_df, cost_summary, plot_html = execute_backtest(
                            df=df,
                            code=current_code,
                            strategy_params=strategy_params,
                            render_plot=render_plot,
                            exec_config=exec_cfg,
                        )

                    st.session_state["strategy_code"] = current_code
                    st.session_state["last_stats"] = stats
                    st.session_state["last_trades"] = trades_df
                    st.session_state["last_funding"] = cost_summary
                    st.session_state["last_plot_html"] = plot_html
                    st.session_state.pop("mc_result", None)

                    save_to_history({
                        "Timestamp_IST": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "Dataset": selected_csv,
                        "Resample": resample_tf,
                        "IST_Session": f"{sess_start.strftime('%H:%M')}-{sess_end.strftime('%H:%M')}" if use_session else "24/7",
                        "Source": yt_url or input_mode,
                        "Return_%": round(float(stats["Return [%]"]), 2),
                        "Win_Rate_%": round(float(stats["Win Rate [%]"]), 2) if pd.notna(stats["Win Rate [%]"]) else 0.0,
                        "Profit_Factor": round(float(stats["Profit Factor"]), 2) if pd.notna(stats["Profit Factor"]) else 0.0,
                        "Max_DD_%": round(float(stats["Max. Drawdown [%]"]), 2),
                        "Trades": int(stats["# Trades"]),
                        "Fees_$": cost_summary["total_fees"],
                        "Slippage_$": cost_summary["total_slippage"],
                        "Funding_$": cost_summary["total_funding"],
                    })

                    status_box.empty()
                    if attempt > 1:
                        st.success(f"Auto-fixed after {attempt - 1} retry(s)! Pro backtest completed.")
                    else:
                        st.success("Pro backtest completed and saved to history!")
                    break
                except Exception as e:
                    err_trace = traceback.format_exc()
                    if attempt < max_attempts:
                        status_box.warning(
                            f"Attempt {attempt} failed: `{e}` — auto-fixing with Gemini ({attempt}/{max_attempts - 1})..."
                        )
                        try:
                            client = get_gemini_client(api_key)
                            current_code = ai_fix_strategy_code(
                                client,
                                model_name,
                                st.session_state["extracted_rules"],
                                current_code,
                                err_trace,
                                use_session,
                            )
                            st.session_state["strategy_code"] = current_code
                        except Exception as fix_err:
                            st.error(f"Auto-fix failed: {fix_err}")
                            break
                    else:
                        status_box.empty()
                        st.error(f"Backtest execution failed after {attempt} attempt(s): {e}")

    if st.session_state["last_stats"] is not None:
        stats = st.session_state["last_stats"]
        trades_df = st.session_state["last_trades"]
        costs = st.session_state["last_funding"] or {
            "total_funding": 0.0,
            "total_fees": 0.0,
            "total_slippage": 0.0,
            "liquidations": 0,
        }

        st.divider()
        st.subheader("Pro Backtest Results (Net of Fees, Slippage & 8h Funding)")

        c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
        c1.metric("Net Return", f"{stats['Return [%]']:.2f}%")
        c2.metric("Win Rate", f"{stats['Win Rate [%]']:.1f}%" if pd.notna(stats["Win Rate [%]"]) else "N/A")
        c3.metric("Profit Factor", f"{stats['Profit Factor']:.2f}" if pd.notna(stats["Profit Factor"]) else "N/A")
        c4.metric("Max Drawdown", f"{stats['Max. Drawdown [%]']:.2f}%")
        c5.metric("# Trades", f"{int(stats['# Trades'])}")
        c6.metric("Sharpe / Calmar", f"{stats.get('Sharpe Ratio', 0):.2f} / {stats.get('Calmar Ratio', 0):.2f}")
        c7.metric("Buy & Hold", f"{stats['Buy & Hold Return [%]']:.2f}%")

        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Fees Paid (Maker+Taker+Tax)", f"-${costs.get('total_fees', 0.0):.2f}")
        f2.metric("Slippage + Spread Cost", f"-${costs.get('total_slippage', 0.0):.2f}")
        f3.metric("8h Funding Net", f"{costs.get('total_funding', 0.0):+.2f}")
        f4.metric("Liquidations", f"{costs.get('liquidations', 0)}")

        with st.expander("Save Current Strategy to Vault"):
            v_col1, v_col2 = st.columns([3, 1])
            vault_name = v_col1.text_input("Strategy Name", placeholder="e.g., GOLD_ORB_15m_Pro_v1")
            if v_col2.button("Save to Vault", use_container_width=True, type="primary"):
                if not vault_name.strip():
                    st.warning("Enter a strategy name first.")
                else:
                    fname = save_strategy_to_vault(
                        vault_name,
                        {
                            "dataset": selected_csv or "",
                            "resample": resample_tf,
                            "rules": st.session_state["extracted_rules"],
                            "python_code": st.session_state["strategy_code"],
                            "pine_code": st.session_state["pine_code"],
                            "params": st.session_state["strategy_params"],
                            "metrics": {
                                "Return_%": round(float(stats["Return [%]"]), 2),
                                "Win_Rate_%": round(float(stats["Win Rate [%]"]), 2) if pd.notna(stats["Win Rate [%]"]) else 0.0,
                                "Profit_Factor": round(float(stats["Profit Factor"]), 2) if pd.notna(stats["Profit Factor"]) else 0.0,
                                "Max_DD_%": round(float(stats["Max. Drawdown [%]"]), 2),
                                "Trades": int(stats["# Trades"]),
                            },
                        },
                    )
                    st.success(f"Saved to Vault as `{fname}`!")

        if st.session_state["last_plot_html"]:
            components.html(st.session_state["last_plot_html"], height=580, scrolling=False)

        with st.expander("Full Stats Table"):
            display_stats = {k: str(v) for k, v in stats.items() if not k.startswith("_")}
            st.table(pd.DataFrame(display_stats.items(), columns=["Metric", "Value"]))

        with st.expander(f"Trade Log ({len(trades_df)} legs)"):
            st.dataframe(trades_df, use_container_width=True)
            st.download_button(
                "Download Trades CSV",
                data=trades_df.to_csv(index=False),
                file_name="backtest_trades_pro.csv",
                mime="text/csv",
            )

        st.subheader("AI Profitability Verdict & Suggestions")
        if st.button("Generate AI Audit", disabled=not api_key):
            with st.spinner("Analysing metrics, friction drag, and MAE/MFE..."):
                client = get_gemini_client(api_key)
                clean_stats = {
                    k: (round(float(v), 4) if isinstance(v, (int, float)) and pd.notna(v) else str(v))
                    for k, v in stats.items()
                    if not k.startswith("_")
                }
                qm_audit = compute_quant_metrics(trades_df, equity_curve=stats.get("_equity_curve"))
                sample_csv = trades_df.head(15).to_csv(index=False) if not trades_df.empty else "No trades executed."
                st.session_state["ai_verdict"] = ai_audit_results(
                    client, model_name, st.session_state["extracted_rules"], clean_stats, costs, sample_csv, qm_audit
                )

        if st.session_state["ai_verdict"]:
            st.markdown(st.session_state["ai_verdict"])

# ------------------------------------------
# TAB 2: INSTITUTIONAL QUANT VALIDATION
# ------------------------------------------
with tab_quant:
    st.subheader("Institutional Quant Validation & Stress Testing")

    if st.session_state["last_trades"] is None or st.session_state["last_trades"].empty:
        st.info("Run a backtest in the **Strategy Lab** tab first to unlock quant diagnostics.")
    else:
        trades_df = st.session_state["last_trades"]
        eq_curve = st.session_state["last_stats"].get("_equity_curve") if st.session_state["last_stats"] is not None else None
        n_trials_dsr = st.slider(
            "Assumed Parameter Trials (for Deflated Sharpe Ratio)",
            min_value=1,
            max_value=100,
            value=10,
            step=1,
            help="Adjusts Sharpe significance for multiple-testing / optimization bias.",
        )
        qm = compute_quant_metrics(trades_df, equity_curve=eq_curve, n_trials=n_trials_dsr)

        q1, q2, q3, q4, q5, q6 = st.columns(6)
        q1.metric("Expectancy / Trade", f"${qm['expectancy']:+.2f}")
        q2.metric("Payoff Ratio", f"{qm['payoff_ratio']:.2f}")
        q3.metric("Max Losing Streak", f"{qm['max_consec_losses']}")
        q4.metric("Outlier-Stripped PF", f"{qm['outlier_stripped_pf']:.2f}", f"Net ${qm['outlier_stripped_pnl']:+.1f}")
        q5.metric("PSR / DSR Confidence", f"{qm['psr_pct']}% / {qm['dsr_pct']}%")
        q6.metric("Avg MAE / MFE", f"{qm['avg_mae']:.2f}% / {qm['avg_mfe']:.2f}%")

        ls1, ls2, ls3 = st.columns(3)
        ls1.metric("Longs (Count | WR)", f"{qm['long_count']} | {qm['long_wr']}%", f"${qm['long_pnl']:+.2f}")
        ls2.metric("Shorts (Count | WR)", f"{qm['short_count']} | {qm['short_wr']}%", f"${qm['short_pnl']:+.2f}")
        ls3.metric("Gross vs Net PnL", f"${qm['gross_pnl']:+.2f}", f"Friction -${qm['total_fees'] + qm['total_slippage'] - qm['total_funding']:.2f}")

        st.divider()
        st.subheader("Execution Friction Stress Matrix (1x to 3x Costs)")
        stress_df = build_cost_stress_matrix(trades_df, initial_cash)
        if not stress_df.empty:
            st.dataframe(stress_df, use_container_width=True, hide_index=True)

        st.divider()
        st.plotly_chart(build_mae_mfe_figure(trades_df), use_container_width=True)

        st.divider()
        st.plotly_chart(build_monthly_returns_figure(trades_df, initial_cash), use_container_width=True)

        st.divider()
        hm_metric = st.radio(
            "IST Heatmap Metric",
            ["Total PnL", "Win Rate (%)", "Expectancy ($)", "Trade Count"],
            horizontal=True,
        )
        st.plotly_chart(build_ist_heatmap_figure(trades_df, metric=hm_metric), use_container_width=True)

        st.divider()
        st.subheader("Monte Carlo Stress Simulator")
        mc1, mc2, mc3, mc4 = st.columns([2, 2, 2, 1])
        n_sims = mc1.slider("Simulations", min_value=200, max_value=3000, value=1000, step=200)
        mc_mode = mc2.selectbox("Equity Mode", ["Additive (PnL)", "Compounded (ReturnPct)"])
        mc_sampling = mc3.selectbox("Sampling Method", ["Shuffle (Permutation)", "Block-Bootstrap (With Replacement)"])
        run_mc = mc4.button("Run MC", type="primary", use_container_width=True)

        if run_mc or "mc_result" in st.session_state:
            if run_mc:
                st.session_state["mc_result"] = run_monte_carlo(
                    trades_df, initial_cash, n_sims=n_sims, mode=mc_mode, sampling=mc_sampling
                )
            mc_sum, mc_fig = st.session_state["mc_result"]
            s1, s2, s3, s4, s5 = st.columns(5)
            s1.metric("Median Equity", f"${mc_sum['median_equity']:.2f}")
            s2.metric("Worst 5% Equity", f"${mc_sum['p5_equity']:.2f}")
            s3.metric("Median Max DD", f"{mc_sum['median_dd_pct']:.1f}%")
            s4.metric("Worst 5% Max DD", f"{mc_sum['p95_worst_dd_pct']:.1f}%")
            s5.metric("Risk of 50% DD", f"{mc_sum['risk_of_50_dd_pct']:.1f}%")
            st.plotly_chart(mc_fig, use_container_width=True)

        st.divider()
        st.subheader("Walk-Forward Analysis (Single Split & Multi-Fold Purged WFO)")
        if full_df is None or not st.session_state["strategy_code"]:
            st.caption("Load a dataset and generate strategy code to run Walk-Forward validation.")
        else:
            wfo_mode = st.radio(
                "Walk-Forward Mode",
                ["Single IS/OOS Split", "Rolling Multi-Fold Purged WFO (with Embargo)"],
                horizontal=True,
            )
            props = st.session_state["last_props"]
            exec_cfg = build_exec_config(props)

            if wfo_mode == "Single IS/OOS Split":
                wf1, wf2 = st.columns([3, 1])
                is_pct = wf1.slider("In-Sample Split (%)", min_value=50, max_value=85, value=70, step=5)
                is_start, is_end, oos_start, oos_end = split_walk_forward_dates(full_df, is_pct)
                st.caption(f"In-Sample: **{is_start} → {is_end}** | Out-of-Sample: **{oos_start} → {oos_end}**")
                if wf2.button("Run Split WFO", type="primary", use_container_width=True):
                    try:
                        with st.spinner("Running In-Sample and Out-of-Sample Pro backtests..."):
                            is_df, _ = apply_warmup_and_date_filter(full_df, is_start, is_end, warmup_bars)
                            oos_df, _ = apply_warmup_and_date_filter(full_df, oos_start, oos_end, warmup_bars)
                            is_stats, _, _, _ = execute_backtest(is_df, st.session_state["strategy_code"], st.session_state["strategy_params"], render_plot=False, exec_config=exec_cfg)
                            oos_stats, _, _, _ = execute_backtest(oos_df, st.session_state["strategy_code"], st.session_state["strategy_params"], render_plot=False, exec_config=exec_cfg)

                        st.table(build_walk_forward_table(is_stats, oos_stats))
                        is_pf = float(is_stats["Profit Factor"]) if pd.notna(is_stats["Profit Factor"]) else 0.0
                        oos_pf = float(oos_stats["Profit Factor"]) if pd.notna(oos_stats["Profit Factor"]) else 0.0
                        if oos_pf >= 1.2 and (is_pf == 0 or oos_pf >= is_pf * 0.7):
                            st.success("Out-of-sample performance holds up strongly relative to in-sample.")
                        elif oos_pf >= 1.0:
                            st.warning("Out-of-sample is marginally profitable but noticeably weaker than in-sample.")
                        else:
                            st.error("Out-of-sample is unprofitable — high risk of overfitting.")
                    except Exception as e:
                        st.error(f"Walk-forward failed: {e}")
            else:
                mf1, mf2, mf3 = st.columns([2, 2, 1])
                n_folds = mf1.slider("Number of Folds", min_value=2, max_value=6, value=4, step=1)
                embargo_days = mf2.slider("Purge Embargo Gap (days)", min_value=0, max_value=14, value=2, step=1)
                if mf3.button("Run Rolling WFO", type="primary", use_container_width=True):
                    try:
                        folds = build_rolling_wfo_folds(full_df, n_folds=n_folds, is_ratio=0.7, embargo_days=embargo_days)
                        fold_rows = []
                        with st.spinner(f"Running {len(folds)} purged rolling WFO folds..."):
                            for f in folds:
                                is_df, _ = apply_warmup_and_date_filter(full_df, f["is_start"], f["is_end"], warmup_bars)
                                oos_df, _ = apply_warmup_and_date_filter(full_df, f["oos_start"], f["oos_end"], warmup_bars)
                                if is_df.empty or oos_df.empty:
                                    continue
                                is_st, _, _, _ = execute_backtest(is_df, st.session_state["strategy_code"], st.session_state["strategy_params"], render_plot=False, exec_config=exec_cfg)
                                oos_st, _, _, _ = execute_backtest(oos_df, st.session_state["strategy_code"], st.session_state["strategy_params"], render_plot=False, exec_config=exec_cfg)
                                fold_rows.append({
                                    "Fold": f["fold"],
                                    "IS Window": f"{f['is_start']} → {f['is_end']}",
                                    "OOS Window": f"{f['oos_start']} → {f['oos_end']}",
                                    "IS Return %": is_st["Return [%]"],
                                    "OOS Return %": oos_st["Return [%]"],
                                    "IS PF": is_st["Profit Factor"],
                                    "OOS PF": oos_st["Profit Factor"],
                                    "OOS Trades": int(oos_st["# Trades"]),
                                })
                        if fold_rows:
                            res_df = pd.DataFrame(fold_rows)
                            st.dataframe(res_df, use_container_width=True, hide_index=True)
                            pass_folds = int((res_df["OOS PF"].fillna(0) >= 1.0).sum())
                            st.info(f"Profitable OOS Folds: **{pass_folds} / {len(res_df)}**")
                    except Exception as e:
                        st.error(f"Rolling WFO failed: {e}")

# ------------------------------------------
# TAB 3: PINE SCRIPT V6 EXPORT
# ------------------------------------------
with tab_pine:
    st.subheader("1-Click Non-Repainting Pine Script v6 Export")
    st.caption("Generate a TradingView Pine Script v6 version of your current strategy with webhook alert messages.")

    if not st.session_state["extracted_rules"]:
        st.info("Extract or enter a strategy in the **Strategy Lab** tab first.")
    else:
        if st.button("Generate Pine Script v6", type="primary", disabled=not api_key):
            with st.spinner("Writing Pine Script v6..."):
                client = get_gemini_client(api_key)
                st.session_state["pine_code"] = ai_generate_pinescript(
                    client=client,
                    model=model_name,
                    rules=st.session_state["extracted_rules"],
                    python_code=st.session_state["strategy_code"],
                    params=st.session_state["strategy_params"],
                    sess_start=sess_start.strftime("%H:%M"),
                    sess_end=sess_end.strftime("%H:%M"),
                    use_session=use_session,
                )

        if st.session_state["pine_code"]:
            st.code(st.session_state["pine_code"], language="javascript")
            st.download_button(
                "Download .pine File",
                data=st.session_state["pine_code"].encode("utf-8"),
                file_name="strategy_v6.pine",
                mime="text/plain",
            )

# ------------------------------------------
# TAB 4: TRADINGVIEW & LIVE EXECUTION PARITY CHECKER
# ------------------------------------------
with tab_parity:
    st.subheader("TradingView & Live Exchange Parity Checker")
    st.caption(
        "Upload TradingView's **List of Trades** CSV or a **Live Exchange Order History CSV** (Binance/Delta) "
        "to audit fill-price drift, slippage, and timestamp parity against Strategy Lab Pro."
    )

    if st.session_state["last_trades"] is None or st.session_state["last_trades"].empty:
        st.info("Run a backtest in the **Strategy Lab** tab first.")
    else:
        tv_file = st.file_uploader("Upload TradingView or Live Exchange CSV", type=["csv"], key="tv_diff_upload")
        p_c1, p_c2 = st.columns(2)
        tz_shift = p_c1.number_input(
            "Shift Uploaded Timestamps (hours)",
            min_value=-12.0,
            max_value=14.0,
            value=0.0,
            step=0.5,
            help="Use 0 if already in IST. Use 5.5 if exported in UTC.",
        )
        price_tol = p_c2.number_input("Price Tolerance (%)", min_value=0.0, value=0.05, step=0.01, format="%.3f")

        if tv_file is not None:
            try:
                tv_trades = parse_tradingview_trades_csv(tv_file, tz_offset_hours=tz_shift)
                diff_df = compare_trades(st.session_state["last_trades"], tv_trades, price_tol_pct=price_tol)

                matches = int((diff_df["Status"] == "MATCH").sum())
                total = len(diff_df)
                avg_drift = float(diff_df["Entry_Diff_%"].dropna().mean()) if not diff_df["Entry_Diff_%"].dropna().empty else 0.0

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Matched Entries", f"{matches} / {total}")
                m2.metric("Python Unique Trades", int(st.session_state["last_trades"]["PositionID"].nunique()) if "PositionID" in st.session_state["last_trades"].columns else len(st.session_state["last_trades"]))
                m3.metric("Uploaded Trades", len(tv_trades))
                m4.metric("Avg Entry Drift", f"{avg_drift:.4f}%")

                first_err = diff_df[diff_df["Status"] != "MATCH"]
                if not first_err.empty:
                    row = first_err.iloc[0]
                    st.warning(
                        f"First divergence at **Trade #{int(row['#'])}** — Status: **{row['Status']}** "
                        f"| Time diff: `{row['Time_Diff_Min']}` min | Entry diff: `{row['Entry_Diff_%']}`%"
                    )
                else:
                    st.success("All entries match within your tolerance!")

                st.dataframe(diff_df, use_container_width=True)
            except Exception as e:
                st.error(f"Could not parse uploaded CSV: {e}")

# ------------------------------------------
# TAB 5: FULL-CODE STRATEGY VAULT & HISTORY
# ------------------------------------------
with tab_vault:
    st.subheader("Full-Code Strategy Vault")
    st.caption(
        "Reload saved strategies (rules, Python code, inputs, and Pine Script) in one click. "
        "Download JSON backups or commit them to a `vault/` folder on GitHub so they survive Streamlit Cloud restarts."
    )

    import_file = st.file_uploader("Import Strategy Backup (.json)", type=["json"], key="vault_import")
    if import_file is not None:
        try:
            imported = json.loads(import_file.getvalue().decode("utf-8"))
            save_strategy_to_vault(imported.get("name", Path(import_file.name).stem), imported)
            st.success(f"Imported `{import_file.name}` into Vault!")
            st.rerun()
        except Exception as e:
            st.error(f"Invalid vault JSON: {e}")

    vault_items = list_vault_strategies()
    if not vault_items:
        st.info("No strategies saved in Vault yet. Run a backtest and click **Save Current Strategy to Vault**.")
    else:
        for item in vault_items:
            fname = item["_filename"]
            m = item.get("metrics", {})
            header = (
                f"**{item.get('name', fname)}** — "
                f"Return: `{m.get('Return_%', 'N/A')}%` | PF: `{m.get('Profit_Factor', 'N/A')}` | "
                f"WR: `{m.get('Win_Rate_%', 'N/A')}%` | Trades: `{m.get('Trades', 'N/A')}` | "
                f"Saved: {item.get('saved_at_ist', '')}"
            )
            with st.expander(header):
                st.caption(f"Dataset: `{item.get('dataset', 'N/A')}` | Resample: `{item.get('resample', 'N/A')}`")
                b1, b2, b3 = st.columns(3)
                if b1.button("Load into Lab", key=f"load_{fname}", type="primary", use_container_width=True):
                    st.session_state["extracted_rules"] = item.get("rules", "")
                    st.session_state["strategy_code"] = item.get("python_code", "")
                    st.session_state["pine_code"] = item.get("pine_code", "")
                    st.session_state["strategy_params"] = item.get("params", {})
                    st.session_state["last_stats"] = None
                    st.session_state["last_trades"] = None
                    st.session_state["last_plot_html"] = None
                    st.session_state["ai_verdict"] = ""
                    st.session_state.pop("mc_result", None)
                    for k in list(st.session_state.keys()):
                        if k.startswith("tv_in_"):
                            del st.session_state[k]
                    st.success(f"Loaded **{item.get('name', fname)}**! Switch to the **Strategy Lab** tab to run it.")
                    st.rerun()

                clean_json = {k: v for k, v in item.items() if k != "_filename"}
                b2.download_button(
                    "Download JSON",
                    data=json.dumps(clean_json, indent=2).encode("utf-8"),
                    file_name=fname,
                    mime="application/json",
                    key=f"dl_{fname}",
                    use_container_width=True,
                )
                if b3.button("Delete", key=f"del_{fname}", use_container_width=True):
                    delete_strategy_from_vault(fname)
                    st.rerun()

    st.divider()
    st.subheader("Saved Backtest Leaderboard")
    if HISTORY_FILE.exists():
        try:
            hist_df = pd.read_csv(HISTORY_FILE, on_bad_lines="skip")
            if not hist_df.empty and "Return_%" in hist_df.columns:
                hist_df = hist_df.sort_values(by="Return_%", ascending=False)
            st.dataframe(hist_df, use_container_width=True)
            h_c1, h_c2 = st.columns([3, 1])
            h_c1.download_button(
                "Download History CSV",
                data=hist_df.to_csv(index=False),
                file_name="backtest_history.csv",
                mime="text/csv",
            )
            if h_c2.button("Clear History", use_container_width=True):
                HISTORY_FILE.unlink(missing_ok=True)
                st.rerun()
        except Exception as e:
            st.warning(f"Old history file format is incompatible ({e}).")
            if st.button("Reset History File", type="primary"):
                HISTORY_FILE.unlink(missing_ok=True)
                st.rerun()
    else:
        st.info("No backtests saved yet. Run your first strategy in the Strategy Lab tab.")
