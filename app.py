import json
import os
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from analytics import (
    build_ist_heatmap_figure,
    build_monthly_returns_figure,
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
    FractionalBacktest,
    HISTORY_FILE,
    SESSION_PRESETS,
    apply_warmup_and_date_filter,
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
st.set_page_config(page_title="Strategy Lab | YouTube-to-Backtest", layout="wide")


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

    st.title("Strategy Lab")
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


@st.cache_data(show_spinner=False)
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
    help="Select multiple Binance monthly .zip or .csv files at once to merge.",
)

if uploaded_files:
    default_name = (
        Path(uploaded_files[0].name).stem
        if len(uploaded_files) == 1
        else f"merged_{len(uploaded_files)}_files"
    )
    save_name = st.sidebar.text_input("Save dataset as", value=default_name)

    if st.sidebar.button("Merge & Save Dataset", width="stretch", type="primary"):
        try:
            with st.spinner("Merging and cleaning files..."):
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
        width="stretch",
    )
    if st.sidebar.button("Delete Selected CSV", width="stretch"):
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
st.sidebar.subheader("3. Costs & Execution")
initial_cash = st.sidebar.number_input("Initial Capital", min_value=10.0, value=1000.0, step=100.0)
c_f1, c_f2 = st.sidebar.columns(2)
maker_pct = c_f1.number_input("Maker Fee (%)", min_value=0.0, value=0.02, step=0.01, format="%.3f")
taker_pct = c_f2.number_input("Taker Fee (%)", min_value=0.0, value=0.05, step=0.01, format="%.3f")
c_f3, c_f4 = st.sidebar.columns(2)
slippage_pct = c_f3.number_input("Slippage (%)", min_value=0.0, value=0.02, step=0.01, format="%.3f")
funding_8h_pct = c_f4.number_input(
    "8h Funding (%)",
    min_value=-1.0,
    max_value=1.0,
    value=0.01,
    step=0.005,
    format="%.4f",
    help="Positive = longs pay shorts every 8h held.",
)

exclusive_orders = st.sidebar.checkbox("Exclusive Orders (1 trade at a time)", value=True)
use_fractional = st.sidebar.checkbox(
    "Fractional Sizing (for BTC/Crypto)",
    value=True,
    disabled=(FractionalBacktest is None),
)
auto_fix = st.sidebar.checkbox("Auto-Fix Code Errors (up to 3x)", value=True)
render_plot = st.sidebar.checkbox("Render Interactive Bokeh Chart", value=True)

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

effective_comm = ((float(maker_pct) + float(taker_pct)) / 2.0 + float(slippage_pct)) / 100.0

# ==========================================
# MAIN INTERFACE
# ==========================================
st.title("Strategy Lab")
tab_lab, tab_quant, tab_pine, tab_parity, tab_vault = st.tabs(
    ["Strategy Lab", "Quant Validation", "Pine Script v6 Export", "TV Parity Checker", "Vault & History"]
)

# ------------------------------------------
# TAB 1: STRATEGY LAB
# ------------------------------------------
with tab_lab:
    if df is not None and not df.empty:
        test_bars = int(df["InTestWindow"].sum())
        st.caption(
            f"Active dataset: **{selected_csv}** | **{test_bars:,} test bars** "
            f"(+{actual_warmup:,} warmup bars) | {df.index.min()} to {df.index.max()} (IST) | "
            f"Effective blended fee/side: **{effective_comm * 100:.3f}%**"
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

        if st.button("Generate Backtesting.py Code", type="primary", disabled=not api_key):
            try:
                with st.spinner("Writing Python strategy code..."):
                    client = get_gemini_client(api_key)
                    code = ai_generate_strategy_code(client, model_name, edited_rules, use_session)
                    st.session_state["strategy_code"] = code
                    st.session_state["strategy_params"] = {}
                st.success("Strategy code generated! Inspect it below before running.")
            except Exception as e:
                st.error(f"Code generation failed: {e}")

    if st.session_state["strategy_code"]:
        st.divider()
        st.subheader("Step 3: Strategy Settings & Run Backtest")
        edited_code = st.text_area(
            "Generated Strategy Class (Editable):",
            value=st.session_state["strategy_code"],
            height=300,
        )
        st.session_state["strategy_code"] = edited_code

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
                trade_on_close = p1.checkbox("Fill Orders on Bar Close", value=False)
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
        st.session_state["last_props"] = {
            "trade_on_close": trade_on_close,
            "leverage": leverage,
            "hedging": hedging,
            "order_size_mode": order_size_mode,
            "order_size_val": order_size_val,
        }

        if st.button("Run Backtest", type="primary", disabled=(df is None)):
            max_attempts = 4 if (auto_fix and api_key) else 1
            current_code = edited_code
            status_box = st.empty()

            for attempt in range(1, max_attempts + 1):
                try:
                    with st.spinner(f"Running backtest (attempt {attempt}/{max_attempts})..."):
                        stats, trades_df, funding_summary, plot_html = execute_backtest(
                            df=df,
                            code=current_code,
                            strategy_params=strategy_params,
                            initial_cash=initial_cash,
                            effective_commission=effective_comm,
                            exclusive_orders=exclusive_orders,
                            trade_on_close=trade_on_close,
                            leverage=leverage,
                            hedging=hedging,
                            use_fractional=use_fractional,
                            order_size_mode=order_size_mode,
                            order_size_val=order_size_val,
                            funding_rate_8h_pct=funding_8h_pct,
                            render_plot=render_plot,
                        )

                    st.session_state["strategy_code"] = current_code
                    st.session_state["last_stats"] = stats
                    st.session_state["last_trades"] = trades_df
                    st.session_state["last_funding"] = funding_summary
                    st.session_state["last_plot_html"] = plot_html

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
                        "Funding_Est": funding_summary["total_funding"],
                    })

                    status_box.empty()
                    if attempt > 1:
                        st.success(f"Auto-fixed after {attempt - 1} retry(s)! Backtest completed.")
                    else:
                        st.success("Backtest completed and saved to history!")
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
        funding = st.session_state["last_funding"] or {"total_funding": 0.0, "funding_intervals": 0}

        st.divider()
        st.subheader("Backtest Results")

        c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
        c1.metric("Net Return", f"{stats['Return [%]']:.2f}%")
        c2.metric("Win Rate", f"{stats['Win Rate [%]']:.1f}%" if pd.notna(stats["Win Rate [%]"]) else "N/A")
        c3.metric("Profit Factor", f"{stats['Profit Factor']:.2f}" if pd.notna(stats["Profit Factor"]) else "N/A")
        c4.metric("Max Drawdown", f"{stats['Max. Drawdown [%]']:.2f}%")
        c5.metric("# Trades", f"{int(stats['# Trades'])}")
        c6.metric("Est. Funding", f"{funding['total_funding']:+.2f}")
        c7.metric("Buy & Hold", f"{stats['Buy & Hold Return [%]']:.2f}%")

        # Quick Save to Strategy Vault
        with st.expander("Save Current Strategy to Vault"):
            v_col1, v_col2 = st.columns([3, 1])
            vault_name = v_col1.text_input("Strategy Name", placeholder="e.g., BTC_4H_CRT_15m_v1")
            if v_col2.button("Save to Vault", width="stretch", type="primary"):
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
                    st.success(f"Saved to Vault as `{fname}`! Open the **Vault & History** tab to reload or export JSON.")

        if st.session_state["last_plot_html"]:
            components.html(st.session_state["last_plot_html"], height=620, scrolling=True)

        with st.expander("Full Stats Table"):
            display_stats = {k: str(v) for k, v in stats.items() if not k.startswith("_")}
            st.table(pd.DataFrame(display_stats.items(), columns=["Metric", "Value"]))

        with st.expander(f"Trade Log ({len(trades_df)} trades)"):
            st.dataframe(trades_df, width="stretch")
            st.download_button(
                "Download Trades CSV",
                data=trades_df.to_csv(index=False),
                file_name="backtest_trades.csv",
                mime="text/csv",
            )

        st.subheader("AI Profitability Verdict & Suggestions")
        if st.button("Generate AI Audit", disabled=not api_key):
            with st.spinner("Analysing metrics and trades..."):
                client = get_gemini_client(api_key)
                clean_stats = {
                    k: (round(float(v), 4) if isinstance(v, (int, float)) and pd.notna(v) else str(v))
                    for k, v in stats.items()
                    if not k.startswith("_")
                }
                sample_csv = trades_df.head(15).to_csv(index=False) if not trades_df.empty else "No trades executed."
                st.session_state["ai_verdict"] = ai_audit_results(
                    client, model_name, st.session_state["extracted_rules"], clean_stats, funding, sample_csv
                )

        if st.session_state["ai_verdict"]:
            st.markdown(st.session_state["ai_verdict"])

# ------------------------------------------
# TAB 2: QUANT VALIDATION (PHASE 2)
# ------------------------------------------
with tab_quant:
    st.subheader("Quant Validation & Stress Testing")

    if st.session_state["last_trades"] is None or st.session_state["last_trades"].empty:
        st.info("Run a backtest in the **Strategy Lab** tab first to unlock heatmaps and Monte Carlo validation.")
    else:
        trades_df = st.session_state["last_trades"]
        qm = compute_quant_metrics(trades_df)

        q1, q2, q3, q4, q5, q6 = st.columns(6)
        q1.metric("Expectancy / Trade", f"{qm['expectancy']:+.2f}")
        q2.metric("Payoff Ratio", f"{qm['payoff_ratio']:.2f}")
        q3.metric("Max Losing Streak", f"{qm['max_consec_losses']}")
        q4.metric("Avg Win / Loss", f"+{qm['avg_win']:.1f} / -{qm['avg_loss']:.1f}")
        q5.metric("Longs (WR / PnL)", f"{qm['long_count']} | {qm['long_wr']}%", f"{qm['long_pnl']:+.1f}")
        q6.metric("Shorts (WR / PnL)", f"{qm['short_count']} | {qm['short_wr']}%", f"{qm['short_pnl']:+.1f}")

        st.divider()
        st.plotly_chart(build_monthly_returns_figure(trades_df, initial_cash), width="stretch")

        st.divider()
        hm_metric = st.radio(
            "IST Heatmap Metric",
            ["Total PnL", "Win Rate (%)", "Trade Count"],
            horizontal=True,
        )
        st.plotly_chart(build_ist_heatmap_figure(trades_df, metric=hm_metric), width="stretch")

        st.divider()
        st.subheader("Monte Carlo Trade-Order Simulator")
        mc1, mc2, mc3 = st.columns([2, 2, 1])
        n_sims = mc1.slider("Number of Simulations", min_value=100, max_value=2000, value=1000, step=100)
        mc_mode = mc2.selectbox("Simulation Mode", ["Additive (PnL)", "Compounded (ReturnPct)"])
        run_mc = mc3.button("Run Monte Carlo", type="primary", width="stretch")

        if run_mc or "mc_result" in st.session_state:
            if run_mc:
                st.session_state["mc_result"] = run_monte_carlo(trades_df, initial_cash, n_sims=n_sims, mode=mc_mode)
            mc_sum, mc_fig = st.session_state["mc_result"]
            s1, s2, s3, s4, s5 = st.columns(5)
            s1.metric("Median Final Equity", f"{mc_sum['median_equity']:.2f}")
            s2.metric("Worst 5% Equity", f"{mc_sum['p5_equity']:.2f}")
            s3.metric("Median Max DD", f"{mc_sum['median_dd_pct']:.1f}%")
            s4.metric("Worst 5% Max DD", f"{mc_sum['p95_worst_dd_pct']:.1f}%")
            s5.metric("Risk of 50% DD", f"{mc_sum['risk_of_50_dd_pct']:.1f}%")
            st.plotly_chart(mc_fig, width="stretch")

        st.divider()
        st.subheader("Walk-Forward Split (In-Sample vs. Out-of-Sample)")
        if full_df is None or not st.session_state["strategy_code"]:
            st.caption("Load a dataset and generate strategy code to run a walk-forward split.")
        else:
            wf1, wf2 = st.columns([3, 1])
            is_pct = wf1.slider("In-Sample Split (%)", min_value=50, max_value=85, value=70, step=5)
            is_start, is_end, oos_start, oos_end = split_walk_forward_dates(full_df, is_pct)
            st.caption(
                f"In-Sample: **{is_start} → {is_end}** | Out-of-Sample: **{oos_start} → {oos_end}** "
                f"(Warmup buffer: {warmup_bars} bars each)"
            )
            if wf2.button("Run Walk-Forward", type="primary", width="stretch"):
                try:
                    props = st.session_state["last_props"]
                    with st.spinner("Running In-Sample and Out-of-Sample backtests..."):
                        is_df, _ = apply_warmup_and_date_filter(full_df, is_start, is_end, warmup_bars)
                        oos_df, _ = apply_warmup_and_date_filter(full_df, oos_start, oos_end, warmup_bars)

                        is_stats, _, _, _ = execute_backtest(
                            df=is_df,
                            code=st.session_state["strategy_code"],
                            strategy_params=st.session_state["strategy_params"],
                            initial_cash=initial_cash,
                            effective_commission=effective_comm,
                            exclusive_orders=exclusive_orders,
                            trade_on_close=props["trade_on_close"],
                            leverage=props["leverage"],
                            hedging=props["hedging"],
                            use_fractional=use_fractional,
                            order_size_mode=props["order_size_mode"],
                            order_size_val=props["order_size_val"],
                            funding_rate_8h_pct=funding_8h_pct,
                            render_plot=False,
                        )
                        oos_stats, _, _, _ = execute_backtest(
                            df=oos_df,
                            code=st.session_state["strategy_code"],
                            strategy_params=st.session_state["strategy_params"],
                            initial_cash=initial_cash,
                            effective_commission=effective_comm,
                            exclusive_orders=exclusive_orders,
                            trade_on_close=props["trade_on_close"],
                            leverage=props["leverage"],
                            hedging=props["hedging"],
                            use_fractional=use_fractional,
                            order_size_mode=props["order_size_mode"],
                            order_size_val=props["order_size_val"],
                            funding_rate_8h_pct=funding_8h_pct,
                            render_plot=False,
                        )

                    wf_table = build_walk_forward_table(is_stats, oos_stats)
                    st.table(wf_table)

                    is_pf = float(is_stats["Profit Factor"]) if pd.notna(is_stats["Profit Factor"]) else 0.0
                    oos_pf = float(oos_stats["Profit Factor"]) if pd.notna(oos_stats["Profit Factor"]) else 0.0
                    if oos_pf >= 1.2 and (is_pf == 0 or oos_pf >= is_pf * 0.7):
                        st.success("Out-of-sample performance holds up well relative to in-sample.")
                    elif oos_pf >= 1.0:
                        st.warning("Out-of-sample is marginally profitable but noticeably weaker than in-sample.")
                    else:
                        st.error("Out-of-sample is unprofitable — high risk of overfitting to historical data.")
                except Exception as e:
                    st.error(f"Walk-forward failed: {e}")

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
# TAB 4: TRADINGVIEW PARITY CHECKER
# ------------------------------------------
with tab_parity:
    st.subheader("TradingView Parity Checker (Trade-Diff)")
    st.caption(
        "Upload TradingView's **Strategy Tester → List of Trades → Export data** CSV to compare against your latest Python backtest."
    )

    if st.session_state["last_trades"] is None or st.session_state["last_trades"].empty:
        st.info("Run a backtest in the **Strategy Lab** tab first.")
    else:
        tv_file = st.file_uploader("Upload TradingView List of Trades CSV", type=["csv"], key="tv_diff_upload")
        p_c1, p_c2 = st.columns(2)
        tz_shift = p_c1.number_input(
            "Shift TV Timestamps (hours)",
            min_value=-12.0,
            max_value=14.0,
            value=0.0,
            step=0.5,
            help="Use 0 if your TradingView chart is already in IST. Use 5.5 if exported in UTC.",
        )
        price_tol = p_c2.number_input("Price Tolerance (%)", min_value=0.0, value=0.05, step=0.01, format="%.3f")

        if tv_file is not None:
            try:
                tv_trades = parse_tradingview_trades_csv(tv_file, tz_offset_hours=tz_shift)
                diff_df = compare_trades(st.session_state["last_trades"], tv_trades, price_tol_pct=price_tol)

                matches = int((diff_df["Status"] == "MATCH").sum())
                total = len(diff_df)
                m1, m2, m3 = st.columns(3)
                m1.metric("Matched Trades", f"{matches} / {total}")
                m2.metric("Python Trades", len(st.session_state["last_trades"]))
                m3.metric("TradingView Trades", len(tv_trades))

                first_err = diff_df[diff_df["Status"] != "MATCH"]
                if not first_err.empty:
                    row = first_err.iloc[0]
                    st.warning(
                        f"First divergence at **Trade #{int(row['#'])}** — Status: **{row['Status']}** "
                        f"| Time diff: `{row['Time_Diff_Min']}` min | Entry diff: `{row['Entry_Diff_%']}`%"
                    )
                else:
                    st.success("All trades match within your tolerance!")

                st.dataframe(diff_df, width="stretch")
            except Exception as e:
                st.error(f"Could not parse TradingView CSV: {e}")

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
                if b1.button("Load into Lab", key=f"load_{fname}", type="primary", width="stretch"):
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
                    width="stretch",
                )
                if b3.button("Delete", key=f"del_{fname}", width="stretch"):
                    delete_strategy_from_vault(fname)
                    st.rerun()

    st.divider()
    st.subheader("Saved Backtest Leaderboard")
    if HISTORY_FILE.exists():
        try:
            hist_df = pd.read_csv(HISTORY_FILE, on_bad_lines="skip")
            if not hist_df.empty and "Return_%" in hist_df.columns:
                hist_df = hist_df.sort_values(by="Return_%", ascending=False)
            st.dataframe(hist_df, width="stretch")
            h_c1, h_c2 = st.columns([3, 1])
            h_c1.download_button(
                "Download History CSV",
                data=hist_df.to_csv(index=False),
                file_name="backtest_history.csv",
                mime="text/csv",
            )
            if h_c2.button("Clear History", width="stretch"):
                HISTORY_FILE.unlink(missing_ok=True)
                st.rerun()
        except Exception as e:
            st.warning(f"Old history file format is incompatible ({e}).")
            if st.button("Reset History File", type="primary"):
                HISTORY_FILE.unlink(missing_ok=True)
                st.rerun()
    else:
        st.info("No backtests saved yet. Run your first strategy in the Strategy Lab tab.")
