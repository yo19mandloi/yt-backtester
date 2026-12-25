import ast
import io
import os
import re
import tempfile
import traceback
import zipfile
from datetime import datetime, time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from backtesting import Backtest, Strategy
from backtesting.lib import crossover
from google import genai
from youtube_transcript_api import YouTubeTranscriptApi

try:
    from backtesting.lib import FractionalBacktest
except ImportError:
    FractionalBacktest = None

# ==========================================
# CONFIG & DIRECTORIES
# ==========================================
st.set_page_config(page_title="YouTube-to-Backtest Studio", layout="wide")

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
HISTORY_FILE = Path("backtest_history.csv")

# ==========================================
# HELPER FUNCTIONS
# ==========================================
def get_gemini_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def extract_video_id(url: str) -> str | None:
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"youtu\.be\/([0-9A-Za-z_-]{11})",
        r"youtube\.com\/shorts\/([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url.strip())
        if match:
            return match.group(1)
    return None


def fetch_youtube_transcript(url: str) -> str:
    video_id = extract_video_id(url)
    if not video_id:
        raise ValueError("Could not extract a valid 11-character YouTube video ID.")

    ytt_api = YouTubeTranscriptApi()
    try:
        fetched = ytt_api.fetch(video_id, languages=["en", "hi"])
    except Exception:
        transcript_list = ytt_api.list(video_id)
        first_track = next(iter(transcript_list))
        fetched = first_track.fetch()

    raw = fetched.to_raw_data()
    return " ".join(item["text"].replace("\n", " ").strip() for item in raw)


def extract_python_code(text: str) -> str:
    fence = "`" * 3
    match = re.search(rf"{fence}python\s*(.*?){fence}", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(rf"{fence}\s*(.*?){fence}", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def parse_strategy_inputs(code: str) -> dict:
    """Safely extracts class-level inputs (bool, int, float, str) from GeneratedStrategy."""
    params = {}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return params

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "GeneratedStrategy":
            for item in node.body:
                target_name = None
                value_node = None

                if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
                    target_name = item.targets[0].id
                    value_node = item.value
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.value is not None:
                    target_name = item.target.id
                    value_node = item.value

                if target_name and not target_name.startswith("_") and value_node is not None:
                    try:
                        val = ast.literal_eval(value_node)
                        if isinstance(val, (bool, int, float, str)):
                            params[target_name] = val
                    except (ValueError, SyntaxError):
                        pass
            break
    return params


def read_single_ohlcv(file_obj) -> pd.DataFrame:
    name = file_obj.name.lower()
    raw_bytes = file_obj.getvalue()

    if name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError(f"No CSV file found inside {file_obj.name}.")
            raw_bytes = zf.read(csv_names[0])

    df = pd.read_csv(io.BytesIO(raw_bytes))

    # Handle older headerless Binance CSVs
    if str(df.columns[0]).strip().isdigit():
        df = pd.read_csv(io.BytesIO(raw_bytes), header=None).iloc[:, :6]
        df.columns = ["time", "Open", "High", "Low", "Close", "Volume"]
        return df

    df.columns = [c.strip() for c in df.columns]
    rename_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl in ("time", "open_time", "date", "datetime", "timestamp"):
            rename_map[c] = "time"
        elif cl == "open":
            rename_map[c] = "Open"
        elif cl == "high":
            rename_map[c] = "High"
        elif cl == "low":
            rename_map[c] = "Low"
        elif cl == "close":
            rename_map[c] = "Close"
        elif cl == "volume":
            rename_map[c] = "Volume"

    df = df.rename(columns=rename_map)
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    return df[["time", "Open", "High", "Low", "Close", "Volume"]]


@st.cache_data(show_spinner=False)
def load_and_prepare_csv(
    filepath: str,
    resample_tf: str,
    use_session: bool,
    sess_start: dt_time,
    sess_end: dt_time,
) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df.columns = [c.strip() for c in df.columns]

    time_col = next(
        (c for c in df.columns if c.lower() in ("time", "open_time", "date", "datetime", "timestamp")),
        None,
    )
    if time_col is None:
        raise ValueError("CSV must contain a 'time', 'open_time', 'date', 'datetime', or 'timestamp' column.")

    if pd.api.types.is_numeric_dtype(df[time_col]):
        unit = "ms" if df[time_col].iloc[0] > 1e11 else "s"
        dt_index = pd.to_datetime(df[time_col], unit=unit, utc=True)
    else:
        dt_index = pd.to_datetime(df[time_col], utc=True, errors="coerce")

    if dt_index.isna().all():
        raise ValueError(f"Could not parse timestamps in column '{time_col}'.")

    df.index = dt_index.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df = df[~df.index.isna()].sort_index()

    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl == "open":
            col_map[c] = "Open"
        elif cl == "high":
            col_map[c] = "High"
        elif cl == "low":
            col_map[c] = "Low"
        elif cl == "close":
            col_map[c] = "Close"
        elif cl == "volume":
            col_map[c] = "Volume"

    df = df.rename(columns=col_map)
    required = ["Open", "High", "Low", "Close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    df = df[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce").dropna()

    if resample_tf != "Raw (No Resample)":
        df = (
            df.resample(resample_tf)
            .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
            .dropna()
        )

    if use_session:
        bar_times = df.index.time
        if sess_start <= sess_end:
            mask = (bar_times >= sess_start) & (bar_times <= sess_end)
        else:
            mask = (bar_times >= sess_start) | (bar_times <= sess_end)
        df["InSession"] = mask.astype(int)
    else:
        df["InSession"] = 1

    return df


def save_to_history(record: dict) -> None:
    row_df = pd.DataFrame([record])
    if HISTORY_FILE.exists():
        row_df.to_csv(HISTORY_FILE, mode="a", header=False, index=False)
    else:
        row_df.to_csv(HISTORY_FILE, index=False)


# ==========================================
# GEMINI PROMPTS
# ==========================================
def ai_extract_rules(client: genai.Client, model: str, transcript: str, url: str) -> str:
    prompt = f"""
You are a quantitative trading analyst. Read the following YouTube video transcript and extract the trading strategy into a strict, objective, backtestable specification.

Video URL: {url}

Transcript:
\"\"\"{transcript}\"\"\"

Output in clean Markdown with these exact sections:
- **Strategy Name:**
- **Recommended Timeframe(s):**
- **Indicators / Price Action Concepts:**
- **Long Entry Rules:** (step-by-step)
- **Short Entry Rules:** (step-by-step)
- **Stop Loss (SL):**
- **Take Profit (TP) / Exit Rules:**
- **Filters / Edge Cases:** (e.g., session, trend filter, expiry)
- **Missing or Ambiguous Details:** (flag anything the creator left out and suggest a sensible default so the user can approve or edit it)

If the transcript is in Hindi or Hinglish, translate and present the rules clearly in English.
"""
    resp = client.models.generate_content(model=model, contents=prompt)
    return resp.text


def ai_generate_strategy_code(client: genai.Client, model: str, rules: str, use_session: bool) -> str:
    fence = "`" * 3
    session_instruction = (
        "6. IST Session Filter: The DataFrame contains a column `InSession` (1 = inside active IST session, 0 = outside). "
        "Check `if self.data.InSession[-1] == 1:` before opening any new trade. Existing trades may still hit SL/TP outside the session."
        if use_session
        else "6. Trade 24/7 (no session filter required)."
    )

    prompt = (
        "You are an expert Python quantitative developer specialising in the `backtesting` (Backtesting.py) library.\n"
        "Convert the approved trading rules below into a single, clean, runnable Python `Strategy` subclass named `GeneratedStrategy`.\n\n"
        f"Approved Rules:\n{rules}\n\n"
        "STRICT TECHNICAL REQUIREMENTS:\n"
        f"1. Output ONLY valid Python code inside a single {fence}python ... {fence} block. Do NOT include example `Backtest(...)` runner code or `print()` statements.\n"
        "2. The class MUST be named `GeneratedStrategy` and inherit from `Strategy`.\n"
        "3. Already imported in scope: `Strategy`, `crossover`, `pd` (pandas), `np` (numpy). Do NOT import `talib`, `pandas_ta`, or any external library. Write indicator calculations directly using `pandas` or `numpy`.\n"
        "4. All indicators registered with `self.I(...)` must return a 1D numpy array or pandas Series of the exact same length as `self.data`.\n"
        "5. Avoid lookahead bias: only reference closed/current bar values (`[-1]`, `[-2]`, etc.). If the strategy uses a higher timeframe (e.g., 4H on a 15m chart), resample `self.data.df` cleanly inside `init()`, shift by 1 completed bar so there is NO repainting, and `.reindex(self.data.df.index, method='ffill')`.\n"
        f"{session_instruction}\n"
        "7. For `self.buy(...)` and `self.sell(...)`, ensure `sl` and `tp` are strictly valid floats:\n"
        "   - For `buy`: `sl < current_close < tp`\n"
        "   - For `sell`: `tp < current_close < sl`\n"
        "   Guard against invalid/NaN prices before placing orders.\n"
        "8. Keep position sizing simple (omit `size` to use default, or use a class parameter `size = 0.1` only if appropriate).\n"
        "9. Expose key numeric inputs (like `rr_ratio`, `atr_period`, `ema_len`) as class attributes on `GeneratedStrategy` for easy tweaking.\n"
        "10. When resampling with pandas, always use lowercase frequency strings (e.g., '4h', '1h', '15min', '5min') — NEVER uppercase 'H', 'T', or 'S'.\n"
        "11. NEVER pass Pine Script arguments like 'comment', 'id', or 'qty' to `self.buy()` or `self.sell()`. Only use valid Backtesting.py parameters: `size`, `limit`, `stop`, `sl`, `tp`, `tag`.\n"
    )
    resp = client.models.generate_content(model=model, contents=prompt)
    return extract_python_code(resp.text)


def ai_fix_strategy_code(
    client: genai.Client,
    model: str,
    rules: str,
    broken_code: str,
    error_msg: str,
    use_session: bool,
) -> str:
    fence = "`" * 3
    session_note = (
        "Keep the `if self.data.InSession[-1] == 1:` check before opening new trades."
        if use_session
        else "No session filter required."
    )
    prompt = (
        "The following Backtesting.py `GeneratedStrategy` class threw an error during execution. "
        "Fix the bug while strictly preserving the trading rules.\n\n"
        f"Trading Rules:\n{rules}\n\n"
        f"Broken Code:\n{fence}python\n{broken_code}\n{fence}\n\n"
        f"Exact Error Traceback:\n{error_msg}\n\n"
        "STRICT RULES:\n"
        f"1. Return ONLY the complete, fixed Python code inside a single {fence}python ... {fence} block.\n"
        "2. Keep the class name `GeneratedStrategy(Strategy)`.\n"
        "3. Do NOT import external libraries (`talib`, `pandas_ta`, etc.). Only `Strategy`, `crossover`, `pd`, `np` are in scope.\n"
        "4. Use lowercase pandas resample frequencies ('4h', '1h', '15min', '5min') — NEVER uppercase 'H', 'T', or 'S'.\n"
        "5. NEVER pass Pine Script arguments like `comment`, `id`, or `qty` to `self.buy()` or `self.sell()`. Only use `size`, `limit`, `stop`, `sl`, `tp`, `tag`.\n"
        "6. Ensure `sl` and `tp` are valid floats (buy: `sl < close < tp`; sell: `tp < close < sl`) and guard against `NaN`.\n"
        f"7. {session_note}\n"
        "12. `self.position` has NO `entry_price`, `sl`, or `tp` attributes (only `size`, `pl`, `pl_pct`, `is_long`, `is_short`, `close()`). To read entry price or modify SL/TP, use `self.trades[-1].entry_price`, `self.trades[-1].sl`, and `self.trades[-1].tp` after checking `if self.trades:`.\n"
    )
    resp = client.models.generate_content(model=model, contents=prompt)
    return extract_python_code(resp.text)


def ai_audit_results(client: genai.Client, model: str, rules: str, stats_dict: dict, trades_sample: str) -> str:
    prompt = f"""
You are a candid quantitative trading reviewer. Analyse the backtest results below and give a practical profitability verdict and concrete improvement suggestions.

Strategy Rules:
\"\"\"{rules}\"\"\"

Backtest Metrics:
{stats_dict}

Sample of First 15 Trades (CSV):
{trades_sample}

Provide:
1. **Verdict:** (e.g., Promising, Needs Filtering, Unprofitable, or Insufficient Sample Size)
2. **Key Strengths & Red Flags:** (comment on Profit Factor, Win Rate vs. Avg R:R, Max Drawdown, and trade count)
3. **3 Specific Optimization Ideas:** (e.g., IST session tweaks, ATR volatility filter, HTF bias, RR adjustment, trailing stop)
4. **Next Parameter Test:** (one concrete change to try next)

Keep it concise, direct, and grounded in the numbers.
"""
    resp = client.models.generate_content(model=model, contents=prompt)
    return resp.text


# ==========================================
# SESSION STATE INIT
# ==========================================
for key, default in {
    "transcript": "",
    "extracted_rules": "",
    "strategy_code": "",
    "last_stats": None,
    "last_trades": None,
    "last_plot_html": None,
    "ai_verdict": "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ==========================================
# SIDEBAR: API, DATA VAULT & SETTINGS
# ==========================================
st.sidebar.title("Settings & Data Vault")

api_key = st.sidebar.text_input(
    "Gemini API Key",
    value=os.getenv("GEMINI_API_KEY", ""),
    type="password",
    help="Reads GEMINI_API_KEY automatically if set.",
)
model_name = st.sidebar.selectbox(
    "Gemini Model",
    options=["gemini-helium", "gemini-4-neon", "gemini-3.5-flash-lite"],
    index=0,
    help="gemini-helium: balanced & fast | gemini-4-neon: deeper coding logic | gemini-3.5-flash-lite: lowest cost",
)

st.sidebar.divider()
st.sidebar.subheader("1. Local CSV Data Vault")
uploaded_files = st.sidebar.file_uploader(
    "Upload 1 or multiple CSV / ZIP files",
    type=["csv", "zip"],
    accept_multiple_files=True,
    help="You can select multiple Binance monthly .zip or .csv files at once.",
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
            with st.spinner("Merging and cleaning files..."):
                frames = [read_single_ohlcv(f) for f in uploaded_files]
                merged_df = pd.concat(frames, ignore_index=True)
                merged_df = merged_df.drop_duplicates(subset=["time"]).sort_values("time")

                clean_name = save_name.strip() or "merged_dataset"
                if not clean_name.lower().endswith(".csv"):
                    clean_name += ".csv"

                save_path = DATA_DIR / clean_name
                merged_df.to_csv(save_path, index=False)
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
    ["Raw (No Resample)", "5min", "15min", "30min", "1h", "4h", "1D"],
    index=0,
)

st.sidebar.divider()
st.sidebar.subheader("2. IST Session Filter")
use_session = st.sidebar.checkbox("Filter Entries by IST Session", value=True)
col_s1, col_s2 = st.sidebar.columns(2)
sess_start = col_s1.time_input("Start (IST)", value=dt_time(13, 30), disabled=not use_session)
sess_end = col_s2.time_input("End (IST)", value=dt_time(23, 30), disabled=not use_session)

st.sidebar.divider()
st.sidebar.subheader("3. Backtest Parameters")
initial_cash = st.sidebar.number_input(
    "Initial Capital",
    min_value=10.0,
    value=1000.0,
    step=100.0,
    help="With Fractional Sizing enabled, you can test BTC with realistic capital like $500–$1,000.",
)
commission_pct = st.sidebar.number_input("Commission (%)", min_value=0.0, value=0.06, step=0.01, format="%.3f")
exclusive_orders = st.sidebar.checkbox("Exclusive Orders (1 trade at a time)", value=True)
use_fractional = st.sidebar.checkbox(
    "Fractional Sizing (for BTC/Crypto)",
    value=True,
    disabled=(FractionalBacktest is None),
    help="Allows testing BTC with small capital instead of needing $100k+ for 1 whole unit.",
)
auto_fix = st.sidebar.checkbox(
    "Auto-Fix Code Errors (up to 3x)",
    value=True,
    help="Automatically sends Backtesting.py errors back to Gemini to repair and re-run.",
)
render_plot = st.sidebar.checkbox(
    "Render Interactive Bokeh Chart",
    value=True,
    help="Uncheck for very large datasets (>50k bars) to speed up loading.",
)

# ==========================================
# MAIN INTERFACE
# ==========================================
st.title("YouTube-to-Backtest Studio")
tab_lab, tab_history = st.tabs(["Strategy Lab", "Saved History"])

with tab_lab:
    df = None
    if selected_csv:
        try:
            df = load_and_prepare_csv(
                str(DATA_DIR / selected_csv),
                resample_tf,
                use_session,
                sess_start,
                sess_end,
            )
            st.caption(
                f"Active dataset: **{selected_csv}** | **{len(df):,} bars** | "
                f"{df.index.min()} to {df.index.max()} (IST) | "
                f"In-session bars: **{int(df['InSession'].sum()):,}**"
            )
        except Exception as e:
            st.error(f"Error loading CSV: {e}")
    else:
        st.info("Upload a TradingView OHLCV CSV or Binance ZIP files in the sidebar to begin.")

    # --- STEP 1: YOUTUBE URL ---
    st.subheader("Step 1: Fetch YouTube Strategy")
    yt_url = st.text_input("YouTube Video or Shorts URL", placeholder="https://www.youtube.com/shorts/...")

    with st.expander("Or paste transcript manually (if captions are disabled/blocked)"):
        manual_transcript = st.text_area("Manual Transcript", height=120)

    if st.button("Extract Strategy Rules", type="primary", disabled=not api_key):
        if not yt_url and not manual_transcript.strip():
            st.warning("Please enter a YouTube URL or paste a transcript.")
        else:
            try:
                with st.spinner("Fetching transcript..."):
                    if manual_transcript.strip():
                        transcript = manual_transcript.strip()
                    else:
                        transcript = fetch_youtube_transcript(yt_url)
                    st.session_state["transcript"] = transcript

                with st.spinner("Extracting rules with Gemini..."):
                    client = get_gemini_client(api_key)
                    rules = ai_extract_rules(client, model_name, transcript, yt_url or "Manual Transcript")
                    st.session_state["extracted_rules"] = rules
                    st.session_state["strategy_code"] = ""
                    st.session_state["last_stats"] = None
                    st.session_state["ai_verdict"] = ""
                st.success("Rules extracted! Review and approve them below.")
            except Exception as e:
                st.error(f"Extraction failed: {e}")

    if st.session_state["transcript"]:
        with st.expander("View Raw Transcript"):
            st.write(st.session_state["transcript"])

    # --- STEP 2: REVIEW & GENERATE CODE ---
    if st.session_state["extracted_rules"]:
        st.divider()
        st.subheader("Step 2: Review & Approve Rules")
        edited_rules = st.text_area(
            "Edit any missing or ambiguous rules before generating code:",
            value=st.session_state["extracted_rules"],
            height=280,
        )
        st.session_state["extracted_rules"] = edited_rules

        if st.button("Generate Backtesting.py Code", type="primary", disabled=not api_key):
            try:
                with st.spinner("Writing Python strategy code..."):
                    client = get_gemini_client(api_key)
                    code = ai_generate_strategy_code(client, model_name, edited_rules, use_session)
                    st.session_state["strategy_code"] = code
                st.success("Strategy code generated! Inspect it below before running.")
            except Exception as e:
                st.error(f"Code generation failed: {e}")

    # --- STEP 3: INSPECT & RUN BACKTEST ---
    if st.session_state["strategy_code"]:
        st.divider()
        st.subheader("Step 3: Inspect Code & Run Backtest")
        st.caption("Security note: This executes AI-generated Python code locally. Always glance through it before running.")
        edited_code = st.text_area(
            "Generated Strategy Class (Editable):",
            value=st.session_state["strategy_code"],
            height=340,
        )
        st.session_state["strategy_code"] = edited_code

        # --- TRADINGVIEW-STYLE STRATEGY SETTINGS ---
        strategy_params = {}
        with st.expander("Strategy Settings (Inputs & Properties)", expanded=True):
            tab_inputs, tab_props = st.tabs(["Inputs", "Properties"])

            with tab_inputs:
                detected_inputs = parse_strategy_inputs(edited_code)
                if not detected_inputs:
                    st.caption("No editable class-level inputs detected in `GeneratedStrategy`.")
                else:
                    cols = st.columns(3)
                    for idx, (p_name, default_val) in enumerate(detected_inputs.items()):
                        label = p_name.replace("_", " ").title()
                        widget_key = f"tv_in_{p_name}_{repr(default_val)}"
                        with cols[idx % 3]:
                            if isinstance(default_val, bool):
                                strategy_params[p_name] = st.checkbox(label, value=default_val, key=widget_key)
                            elif isinstance(default_val, int):
                                strategy_params[p_name] = int(
                                    st.number_input(label, value=default_val, step=1, key=widget_key)
                                )
                            elif isinstance(default_val, float):
                                step_val = 0.01 if abs(default_val) < 1 else 0.1
                                strategy_params[p_name] = float(
                                    st.number_input(label, value=default_val, step=step_val, format="%.4f", key=widget_key)
                                )
                            elif isinstance(default_val, str):
                                strategy_params[p_name] = st.text_input(label, value=default_val, key=widget_key)

                    if st.button("Reset Inputs to Default"):
                        for k in list(st.session_state.keys()):
                            if k.startswith("tv_in_"):
                                del st.session_state[k]
                        st.rerun()

            with tab_props:
                p_col1, p_col2, p_col3 = st.columns(3)
                trade_on_close = p_col1.checkbox(
                    "Fill Orders on Bar Close",
                    value=False,
                    help="Matches TradingView's `process_orders_on_close=true`. Leave unchecked for next-bar open.",
                )
                leverage = p_col2.number_input(
                    "Leverage (x)",
                    min_value=1,
                    max_value=100,
                    value=1,
                    step=1,
                    help="Converted to Backtesting.py margin (e.g., 10x = 0.10 margin).",
                )
                hedging = p_col3.checkbox(
                    "Allow Hedging (Long & Short)",
                    value=False,
                    help="Allows simultaneous long and short positions if Exclusive Orders is off.",
                )

        if st.button("Run Backtest", type="primary", disabled=(df is None)):
            max_attempts = 4 if (auto_fix and api_key) else 1
            current_code = edited_code
            status_box = st.empty()

            for attempt in range(1, max_attempts + 1):
                try:
                    namespace = {
                        "Strategy": Strategy,
                        "crossover": crossover,
                        "pd": pd,
                        "np": np,
                    }
                    exec(current_code, namespace)

                    if "GeneratedStrategy" not in namespace:
                        raise ValueError("Code must define a class named 'GeneratedStrategy'.")

                    strat_cls = namespace["GeneratedStrategy"]
                    bt_cls = FractionalBacktest if (use_fractional and FractionalBacktest is not None) else Backtest
                    bt_kwargs = dict(
                        cash=float(initial_cash),
                        commission=float(commission_pct) / 100.0,
                        exclusive_orders=exclusive_orders,
                        trade_on_close=trade_on_close,
                        margin=1.0 / float(leverage),
                        hedging=hedging,
                    )
                    if bt_cls is FractionalBacktest:
                        bt_kwargs["fractional_unit"] = 1 / 1e8

                    with st.spinner(f"Running backtest (attempt {attempt}/{max_attempts})..."):
                        bt = bt_cls(df, strat_cls, **bt_kwargs)
                        stats = bt.run(**strategy_params)

                    st.session_state["strategy_code"] = current_code
                    st.session_state["last_stats"] = stats
                    st.session_state["last_trades"] = stats["_trades"].copy()
                    st.session_state["last_plot_html"] = None

                    if render_plot:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as tmp:
                            tmp_path = tmp.name
                        try:
                            bt.plot(filename=tmp_path, open_browser=False)
                            st.session_state["last_plot_html"] = Path(tmp_path).read_text(encoding="utf-8")
                        finally:
                            Path(tmp_path).unlink(missing_ok=True)

                    save_to_history({
                        "Timestamp_IST": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "Dataset": selected_csv,
                        "Resample": resample_tf,
                        "IST_Session": f"{sess_start.strftime('%H:%M')}-{sess_end.strftime('%H:%M')}" if use_session else "24/7",
                        "YouTube_URL": yt_url or "Manual",
                        "Return_%": round(float(stats["Return [%]"]), 2),
                        "Win_Rate_%": round(float(stats["Win Rate [%]"]), 2) if pd.notna(stats["Win Rate [%]"]) else 0.0,
                        "Profit_Factor": round(float(stats["Profit Factor"]), 2) if pd.notna(stats["Profit Factor"]) else 0.0,
                        "Max_DD_%": round(float(stats["Max. Drawdown [%]"]), 2),
                        "Trades": int(stats["# Trades"]),
                    })

                    status_box.empty()
                    if attempt > 1:
                        st.success(f"Auto-fixed after {attempt - 1} retry(s)! Backtest completed and saved.")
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

    # --- RESULTS & AI AUDIT ---
    if st.session_state["last_stats"] is not None:
        stats = st.session_state["last_stats"]
        trades_df = st.session_state["last_trades"]

        st.divider()
        st.subheader("Backtest Results")

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Net Return", f"{stats['Return [%]']:.2f}%")
        c2.metric("Buy & Hold", f"{stats['Buy & Hold Return [%]']:.2f}%")
        c3.metric("Win Rate", f"{stats['Win Rate [%]']:.1f}%" if pd.notna(stats["Win Rate [%]"]) else "N/A")
        c4.metric("Profit Factor", f"{stats['Profit Factor']:.2f}" if pd.notna(stats["Profit Factor"]) else "N/A")
        c5.metric("Max Drawdown", f"{stats['Max. Drawdown [%]']:.2f}%")
        c6.metric("# Trades", f"{int(stats['# Trades'])}")

        if st.session_state["last_plot_html"]:
            components.html(st.session_state["last_plot_html"], height=650, scrolling=True)

        with st.expander("Full Stats Table"):
            display_stats = {k: str(v) for k, v in stats.items() if not k.startswith("_")}
            st.table(pd.DataFrame(display_stats.items(), columns=["Metric", "Value"]))

        with st.expander(f"Trade Log ({len(trades_df)} trades)"):
            st.dataframe(trades_df, use_container_width=True)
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
                    k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) and pd.notna(v) else str(v))
                    for k, v in stats.items()
                    if not k.startswith("_")
                }
                sample_csv = trades_df.head(15).to_csv(index=False) if not trades_df.empty else "No trades executed."
                verdict = ai_audit_results(client, model_name, st.session_state["extracted_rules"], clean_stats, sample_csv)
                st.session_state["ai_verdict"] = verdict

        if st.session_state["ai_verdict"]:
            st.markdown(st.session_state["ai_verdict"])

with tab_history:
    st.subheader("Saved Backtest Leaderboard")
    if HISTORY_FILE.exists():
        hist_df = pd.read_csv(HISTORY_FILE)
        st.dataframe(hist_df.sort_values(by="Return_%", ascending=False), use_container_width=True)
        st.download_button(
            "Download History CSV",
            data=hist_df.to_csv(index=False),
            file_name="backtest_history.csv",
            mime="text/csv",
        )
    else:
        st.info("No backtests saved yet. Run your first strategy in the Strategy Lab tab.")
