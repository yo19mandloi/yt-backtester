import ast
import io
import re
import tempfile
import zipfile
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd
from backtesting import Backtest, Strategy
from backtesting.lib import crossover
from youtube_transcript_api import YouTubeTranscriptApi

try:
    from backtesting.lib import FractionalBacktest
except ImportError:
    FractionalBacktest = None

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
HISTORY_FILE = Path("backtest_history.csv")

SESSION_PRESETS = {
    "24/7 (No Filter)": (False, dt_time(0, 0), dt_time(23, 59)),
    "Asian (05:30–11:30 IST)": (True, dt_time(5, 30), dt_time(11, 30)),
    "London (13:30–17:30 IST)": (True, dt_time(13, 30), dt_time(17, 30)),
    "NY (18:30–23:30 IST)": (True, dt_time(18, 30), dt_time(23, 30)),
    "London + NY (13:30–23:30 IST)": (True, dt_time(13, 30), dt_time(23, 30)),
    "Nifty (09:15–15:15 IST)": (True, dt_time(9, 15), dt_time(15, 15)),
    "Custom": (True, dt_time(13, 30), dt_time(23, 30)),
}


# ==========================================
# YOUTUBE TRANSCRIPT
# ==========================================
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


# ==========================================
# DATA LOADING & WARMUP
# ==========================================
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


def get_utc_ist_offset(tf: str) -> str:
    """Aligns IST-naive resampled candles to UTC/TradingView closes."""
    tf_map = {
        "1h": "30min",
        "2h": "30min",
        "4h": "90min",
        "1D": "330min",
    }
    return tf_map.get(tf, "0min")


def load_and_prepare_csv(
    filepath: str,
    resample_tf: str,
    align_utc: bool,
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
        offset = get_utc_ist_offset(resample_tf) if align_utc else "0min"
        df = (
            df.resample(resample_tf, offset=offset)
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

    df["InTestWindow"] = 1
    return df


def apply_warmup_and_date_filter(
    full_df: pd.DataFrame,
    start_date,
    end_date,
    warmup_bars: int = 300,
) -> tuple[pd.DataFrame, int]:
    """
    Keeps up to `warmup_bars` before `start_date` so indicators initialise accurately,
    while marking `InTestWindow = 0` on those warmup bars to block entries.
    """
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    in_window_mask = (full_df.index >= start_ts) & (full_df.index <= end_ts)
    if not in_window_mask.any():
        return full_df.iloc[0:0].copy(), 0

    first_idx = int(np.argmax(in_window_mask))
    slice_start = max(0, first_idx - int(warmup_bars))
    actual_warmup = first_idx - slice_start

    sliced = full_df.iloc[slice_start:].copy()
    sliced = sliced[sliced.index <= end_ts]
    sliced["InTestWindow"] = ((sliced.index >= start_ts) & (sliced.index <= end_ts)).astype(int)
    return sliced, actual_warmup


# ==========================================
# STRATEGY INPUT PARSER & EXECUTION WRAPPER
# ==========================================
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


def build_wrapped_strategy(
    strat_cls: type,
    order_size_mode: str,
    order_size_val: float,
    frac_unit: float,
    leverage: float,
) -> type:
    """Wraps GeneratedStrategy to enforce the warmup gate and custom position sizing."""
    _mode = order_size_mode
    _val = float(order_size_val)
    _unit = float(frac_unit)
    _lev = max(1.0, float(leverage))

    class LabStrategy(strat_cls):
        def _in_test_window(self) -> bool:
            try:
                return int(self.data.InTestWindow[-1]) == 1
            except Exception:
                return True

        def _calc_size(self, kwargs: dict):
            if _mode == "Strategy Default (Code)":
                return kwargs.get("size", None)

            if _mode == "% of Equity":
                return min(0.9999, max(0.0001, _val / 100.0))

            if _mode == "Fixed Lots / Units":
                return max(1, int(round(_val / _unit)))

            price = float(kwargs.get("limit") or kwargs.get("stop") or self.data.Close[-1])
            if price <= 0 or np.isnan(price):
                return None

            if _mode == "Fixed USDT / Cash":
                return max(1, int(_val / price))

            if _mode == "% Risk per Trade (SL-based)":
                sl = kwargs.get("sl", None)
                if sl is None or np.isnan(float(sl)):
                    return min(0.9999, max(0.0001, _val / 100.0))
                sl_dist = abs(price - float(sl))
                if sl_dist <= 0:
                    return None
                risk_cash = float(self.equity) * (_val / 100.0)
                raw_units = int(risk_cash / sl_dist)
                max_units = int((float(self.equity) * _lev * 0.98) / price)
                return max(1, min(raw_units, max(1, max_units)))

            return kwargs.get("size", None)

        def buy(self, **kwargs):
            if not self._in_test_window():
                return None
            sized = self._calc_size(kwargs)
            if sized is not None:
                kwargs["size"] = sized
            return super().buy(**kwargs)

        def sell(self, **kwargs):
            if not self._in_test_window():
                return None
            sized = self._calc_size(kwargs)
            if sized is not None:
                kwargs["size"] = sized
            return super().sell(**kwargs)

    return LabStrategy


# ==========================================
# FUNDING DRAG & BACKTEST RUNNER
# ==========================================
def calculate_funding_drag(trades_df: pd.DataFrame, funding_rate_8h_pct: float, frac_unit: float) -> dict:
    """
    Estimates total perpetual funding drag assuming `funding_rate_8h_pct` per 8 hours
    applied to trade notional value (positive rate = cost for longs, credit for shorts).
    """
    if trades_df.empty or funding_rate_8h_pct == 0.0:
        return {"total_funding": 0.0, "funding_intervals": 0, "net_pnl_after_funding": float(trades_df["PnL"].sum()) if not trades_df.empty else 0.0}

    rate = float(funding_rate_8h_pct) / 100.0
    total_funding = 0.0
    total_intervals = 0

    for _, row in trades_df.iterrows():
        entry_t = pd.Timestamp(row["EntryTime"])
        exit_t = pd.Timestamp(row["ExitTime"])
        hours_held = max(0.0, (exit_t - entry_t).total_seconds() / 3600.0)
        intervals = int(hours_held // 8)
        if intervals == 0:
            continue

        # Size and EntryPrice in Backtesting.py are already in matching scaled units
        notional = abs(float(row["Size"]) * float(row["EntryPrice"]))
        is_long = float(row["Size"]) > 0
        # Long pays positive funding; short receives positive funding
        trade_funding = -notional * rate * intervals if is_long else notional * rate * intervals
        total_funding += trade_funding
        total_intervals += intervals

    raw_pnl = float(trades_df["PnL"].sum())
    return {
        "total_funding": round(total_funding, 2),
        "funding_intervals": total_intervals,
        "net_pnl_after_funding": round(raw_pnl + total_funding, 2),
    }


def execute_backtest(
    df: pd.DataFrame,
    code: str,
    strategy_params: dict,
    initial_cash: float,
    effective_commission: float,
    exclusive_orders: bool,
    trade_on_close: bool,
    leverage: float,
    hedging: bool,
    use_fractional: bool,
    order_size_mode: str,
    order_size_val: float,
    funding_rate_8h_pct: float,
    render_plot: bool,
):
    namespace = {
        "Strategy": Strategy,
        "crossover": crossover,
        "pd": pd,
        "np": np,
    }
    exec(code, namespace)

    if "GeneratedStrategy" not in namespace:
        raise ValueError("Code must define a class named 'GeneratedStrategy'.")

    strat_cls = namespace["GeneratedStrategy"]
    bt_cls = FractionalBacktest if (use_fractional and FractionalBacktest is not None) else Backtest
    frac_unit = 1 / 1e8 if (bt_cls is FractionalBacktest) else 1.0

    bt_kwargs = dict(
        cash=float(initial_cash),
        commission=float(effective_commission),
        exclusive_orders=exclusive_orders,
        trade_on_close=trade_on_close,
        margin=1.0 / float(leverage),
        hedging=hedging,
    )
    if bt_cls is FractionalBacktest:
        bt_kwargs["fractional_unit"] = frac_unit

    run_strat_cls = build_wrapped_strategy(
        strat_cls=strat_cls,
        order_size_mode=order_size_mode,
        order_size_val=order_size_val,
        frac_unit=frac_unit,
        leverage=leverage,
    )

    valid_params = {k: v for k, v in strategy_params.items() if hasattr(run_strat_cls, k)}
    bt = bt_cls(df, run_strat_cls, **bt_kwargs)
    stats = bt.run(**valid_params)
    trades_df = stats["_trades"].copy()
    funding_summary = calculate_funding_drag(trades_df, funding_rate_8h_pct, frac_unit)

    plot_html = None
    if render_plot:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as tmp:
            tmp_path = tmp.name
        try:
            bt.plot(filename=tmp_path, open_browser=False)
            plot_html = Path(tmp_path).read_text(encoding="utf-8")
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    return stats, trades_df, funding_summary, plot_html


# ==========================================
# TRADINGVIEW PARITY CHECKER (TRADE-DIFF)
# ==========================================
def parse_tradingview_trades_csv(file_obj, tz_offset_hours: float = 0.0) -> pd.DataFrame:
    """
    Parses TradingView Strategy Tester 'List of Trades' CSV export.
    Supports both legacy ('Trade #', 'Date/Time') and newer ('Trade number', 'Date and time') headers.
    """
    tv_df = pd.read_csv(file_obj, encoding="utf-8-sig")
    tv_df.columns = [c.strip().lstrip("\ufeff") for c in tv_df.columns]

    trade_col = next(
        (
            c for c in tv_df.columns
            if c.lower() in ("trade #", "trade number", "trade no", "trade id")
            or "trade #" in c.lower()
        ),
        None,
    )
    type_col = next((c for c in tv_df.columns if c.lower() == "type"), None)
    dt_col = next((c for c in tv_df.columns if "date" in c.lower() and "time" in c.lower()), None)
    price_col = next((c for c in tv_df.columns if c.lower().startswith("price")), None)

    if not all([trade_col, type_col, dt_col, price_col]):
        raise ValueError(
            f"Could not detect standard TradingView columns. Found: {list(tv_df.columns)}"
        )

    tv_df[dt_col] = pd.to_datetime(tv_df[dt_col], errors="coerce") + pd.Timedelta(hours=tz_offset_hours)
    tv_df[price_col] = pd.to_numeric(tv_df[price_col].astype(str).str.replace(",", ""), errors="coerce")

    rows = []
    for trade_num, grp in tv_df.groupby(trade_col, sort=True):
        entry_rows = grp[grp[type_col].astype(str).str.lower().str.contains("entry")]
        exit_rows = grp[grp[type_col].astype(str).str.lower().str.contains("exit")]
        if entry_rows.empty:
            continue
        er = entry_rows.iloc[0]
        xr = exit_rows.iloc[0] if not exit_rows.empty else None
        direction = "Long" if "long" in str(er[type_col]).lower() else "Short"
        rows.append({
            "TV_Trade": trade_num,
            "TV_Dir": direction,
            "TV_EntryTime": er[dt_col],
            "TV_EntryPrice": er[price_col],
            "TV_ExitTime": xr[dt_col] if xr is not None else pd.NaT,
            "TV_ExitPrice": xr[price_col] if xr is not None else np.nan,
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["TV_EntryTime", "TV_Trade"]).reset_index(drop=True)
    return out

def compare_trades(py_trades: pd.DataFrame, tv_trades: pd.DataFrame, price_tol_pct: float = 0.05) -> pd.DataFrame:
    """
    Collapses partial TP1/TP2 legs into unique entries and aligns Python vs TradingView
    trades by EntryTime (outer merge) so a single extra trade does not shift all later rows.
    """
    py = py_trades.copy()
    py["Py_EntryTime"] = pd.to_datetime(py["EntryTime"])
    py["Py_Dir"] = np.where(pd.to_numeric(py["Size"], errors="coerce") > 0, "Long", "Short")
    py["Py_EntryPrice"] = pd.to_numeric(py["EntryPrice"], errors="coerce")
    py_grouped = (
        py.groupby("Py_EntryTime", as_index=False)
        .agg({"Py_Dir": "first", "Py_EntryPrice": "mean"})
        .sort_values("Py_EntryTime")
    )

    tv = tv_trades.copy()
    tv["TV_EntryTime"] = pd.to_datetime(tv["TV_EntryTime"])
    tv_grouped = (
        tv.groupby("TV_EntryTime", as_index=False)
        .agg({"TV_Dir": "first", "TV_EntryPrice": "mean"})
        .sort_values("TV_EntryTime")
    )

    merged = pd.merge(
        tv_grouped,
        py_grouped,
        left_on="TV_EntryTime",
        right_on="Py_EntryTime",
        how="outer",
    )
    merged["_sort_time"] = merged["TV_EntryTime"].fillna(merged["Py_EntryTime"])
    merged = merged.sort_values("_sort_time").reset_index(drop=True)

    records = []
    for i, row in merged.iterrows():
        has_tv = pd.notna(row["TV_EntryTime"])
        has_py = pd.notna(row["Py_EntryTime"])
        rec = {
            "#": i + 1,
            "TV_Dir": row["TV_Dir"] if has_tv else None,
            "TV_EntryTime": row["TV_EntryTime"] if has_tv else pd.NaT,
            "TV_EntryPrice": round(float(row["TV_EntryPrice"]), 2) if has_tv and pd.notna(row["TV_EntryPrice"]) else np.nan,
            "Py_Dir": row["Py_Dir"] if has_py else None,
            "Py_EntryTime": row["Py_EntryTime"] if has_py else pd.NaT,
            "Py_EntryPrice": round(float(row["Py_EntryPrice"]), 2) if has_py and pd.notna(row["Py_EntryPrice"]) else np.nan,
        }

        if has_tv and has_py:
            time_diff_min = round((rec["Py_EntryTime"] - rec["TV_EntryTime"]).total_seconds() / 60.0, 1)
            price_diff_pct = (
                round(((rec["Py_EntryPrice"] - rec["TV_EntryPrice"]) / rec["TV_EntryPrice"]) * 100.0, 4)
                if rec["TV_EntryPrice"] and pd.notna(rec["TV_EntryPrice"])
                else np.nan
            )
            dir_match = rec["Py_Dir"] == rec["TV_Dir"]
            is_match = dir_match and abs(time_diff_min) <= 1.0 and (pd.notna(price_diff_pct) and abs(price_diff_pct) <= price_tol_pct)
            rec["Time_Diff_Min"] = time_diff_min
            rec["Entry_Diff_%"] = price_diff_pct
            rec["Status"] = "MATCH" if is_match else "MISMATCH"
        else:
            rec["Time_Diff_Min"] = np.nan
            rec["Entry_Diff_%"] = np.nan
            rec["Status"] = "MISSING IN PY" if has_tv else "MISSING IN TV"

        records.append(rec)

    return pd.DataFrame(records)


# ==========================================
# HISTORY
# ==========================================
def save_to_history(record: dict) -> None:
    row_df = pd.DataFrame([record])
    if HISTORY_FILE.exists():
        try:
            existing_df = pd.read_csv(HISTORY_FILE, on_bad_lines="skip")
            combined = pd.concat([existing_df, row_df], ignore_index=True)
            combined.to_csv(HISTORY_FILE, index=False)
            return
        except Exception:
            pass
    row_df.to_csv(HISTORY_FILE, index=False)
