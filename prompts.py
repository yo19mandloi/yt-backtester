"""
Strategy Lab Pro — Gemini AI Prompts & Code Generation
======================================================
Generates clean, non-repainting Python strategies targeting Strategy Lab Pro's
Sub-Bar Execution Engine (with native multi-TP, step-up BE, trailing SL,
and strict Asia/Kolkata IST timestamps) plus matching Pine Script v6 exports.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict

from google import genai


def get_gemini_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def _strip_code_fences(text: str) -> str:
    m = re.search(r"```(?:python|pine|pinescript|javascript)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def ai_extract_rules(client: genai.Client, model_name: str, source_text: str, source_label: str) -> str:
    prompt = f"""You are a quantitative trading researcher.
Extract a precise, unambiguous, non-repainting trading strategy specification from the source below ({source_label}).

Output structured Markdown with these exact sections:
1. **Market & Timeframe** (signal timeframe, session timezone — default Asia/Kolkata IST if intraday)
2. **Indicators & Non-Repainting Rules** (specify exact periods and whether higher-TF values must be shifted by 1 completed bar)
3. **Long Entry Conditions** (exact trigger: confirmed candle close, stop breakout, or limit retest)
4. **Short Entry Conditions**
5. **Risk Management & Multi-TP Exits** (SL %, ADR/ATR mult, TP1/TP2/TP3 splits, Breakeven / Trailing SL, daily time exits, max trades per day)
6. **Filters & Ambiguities** (list any missing parameters with sensible defaults clearly marked)

SOURCE:
{source_text[:18000]}
"""
    resp = client.models.generate_content(model=model_name, contents=prompt)
    return (resp.text or "").strip()


def ai_generate_strategy_code(
    client: genai.Client,
    model_name: str,
    rules: str,
    use_session: bool,
) -> str:
    session_note = (
        "Check `self.in_session` before opening new trades."
        if use_session
        else "Trade 24/7 unless the rules specify an explicit IST time window."
    )
    prompt = f"""Write a clean, bug-free Python class `GeneratedStrategy(Strategy)` for **Strategy Lab Pro**.

STRICT ENGINE API & ANTI-REPAINTING RULES:
1. Imports: `import numpy as np`, `import pandas as pd`, `from engine import Strategy`.
2. Expose all tunable parameters as simple class-level scalars (int, float, bool, str) on `GeneratedStrategy` so the UI auto-generates inputs.
3. Timestamps: `self.data.df.index` and `self.bar_time_ist` are ALWAYS timezone-aware `Asia/Kolkata` (IST). NEVER write naive `tz is None` fallbacks.
4. Higher-TF / Daily indicators (e.g. Daily ADR, Prev Day High/Low): MUST use `.shift(1)` after daily aggregation before mapping back to intraday bars so there is ZERO same-day lookahead.
5. Register indicators in `init(self)` via `self.I(lambda: arr, name='...')`.
6. Use native Pro execution methods in `next(self)`:
   - `self.open_long(sl=sl_px, tp_levels=[(tp1_px, 0.5), (tp2_px, 0.5)], breakeven_after_tp1=True, breakeven_buffer_pct=0.0, lock_tp1_after_tp2=False, trail_pct=None, limit=None, stop=None, tag='Long')`
   - `self.open_short(sl=sl_px, tp_levels=[(tp1_px, 0.5), (tp2_px, 0.5)], breakeven_after_tp1=True, ...)`
   - Single TP can pass `tp=tp_px` instead of `tp_levels`.
   - To exit all open positions & cancel pending orders (e.g. daily time exit): `self.close_all(reason='Daily Exit')`.
   - NEVER manually compute `int(self.position.size / 2)` for partial exits — always use `tp_levels`!
7. Warmup & Session: Check `if not self.in_test_window: return` before submitting entries. {session_note}
8. Validate prices before ordering: for Long ensure `sl < entry < tp`, for Short ensure `tp < entry < sl`, and guard against `np.isnan(...)`.
9. Output ONLY valid Python code with no markdown explanation outside the code block.

STRATEGY RULES:
{rules}
"""
    resp = client.models.generate_content(model=model_name, contents=prompt)
    return _strip_code_fences(resp.text or "")


def ai_fix_strategy_code(
    client: genai.Client,
    model_name: str,
    rules: str,
    broken_code: str,
    error_trace: str,
    use_session: bool,
) -> str:
    prompt = f"""Fix the Python `GeneratedStrategy(Strategy)` code below based on the traceback.
Keep all Strategy Lab Pro rules (timezone-aware IST index, `.shift(1)` on HTF indicators, native `open_long`/`open_short` with `tp_levels`, no `int(self.position.size / 2)`).
Return ONLY the complete fixed Python code.

TRACEBACK:
{error_trace[-4000:]}

RULES:
{rules[:6000]}

BROKEN CODE:
{broken_code}
"""
    resp = client.models.generate_content(model=model_name, contents=prompt)
    return _strip_code_fences(resp.text or "")


def ai_generate_pinescript(
    client: genai.Client,
    model_name: str,
    rules: str,
    python_code: str,
    params: Dict[str, Any],
    sess_start: str,
    sess_end: str,
    use_session: bool,
) -> str:
    prompt = f"""Convert this Strategy Lab Pro Python strategy into clean, non-repainting **TradingView Pine Script v6** (`//@version=6`).

REQUIREMENTS:
1. Exact logic parity with the Python code and active parameter overrides: {json.dumps(params)}
2. Use `barstate.isconfirmed` for close-based triggers, `request.security(..., lookahead=barmerge.lookahead_off)` with `[1]` shift for HTF/Daily indicators.
3. Anchor session/day resets explicitly to `"Asia/Kolkata"` (IST). Session filter enabled={use_session} ({sess_start}–{sess_end} IST).
4. For multi-TP exits, set the final TP leg to `qty_percent=100` so no dust remains, and guard `entryDayId` for gap-proof daily time exits.
5. Include JSON webhook alert messages (`BUY`, `SELL`, `EXIT`) compatible with automated execution.
6. Output ONLY valid Pine Script v6 code.

RULES:
{rules[:6000]}

PYTHON CODE:
{python_code[:12000]}
"""
    resp = client.models.generate_content(model=model_name, contents=prompt)
    return _strip_code_fences(resp.text or "")


def ai_audit_results(
    client: genai.Client,
    model_name: str,
    rules: str,
    clean_stats: Dict[str, Any],
    cost_summary: Dict[str, Any],
    sample_trades_csv: str,
    quant_metrics: Dict[str, Any] | None = None,
) -> str:
    prompt = f"""You are a senior quantitative portfolio manager auditing a Strategy Lab Pro backtest.
Give a direct, honest, numbers-first verdict (no fluff) covering:
1. **Verdict (Deployable / Needs Work / Overfit or No Edge)** — cite Return, Profit Factor, Max DD, Sharpe/DSR, and Outlier-Stripped PF.
2. **Execution Friction Check** — analyze Fees, Slippage, 8h Funding drag, and Liquidations.
3. **Exit & Asymmetric Edge Diagnosis** — evaluate Long vs Short performance and MAE vs MFE efficiency.
4. **Top 3 Concrete Improvements** — specific parameter or structural changes to test next.

STRATEGY RULES:
{rules[:4000]}

SUMMARY STATS:
{json.dumps(clean_stats, indent=2)}

COST SUMMARY:
{json.dumps(cost_summary, indent=2)}

QUANT METRICS:
{json.dumps(quant_metrics or {}, indent=2)}

SAMPLE TRADES:
{sample_trades_csv[:4000]}
"""
    resp = client.models.generate_content(model=model_name, contents=prompt)
    return (resp.text or "").strip()
