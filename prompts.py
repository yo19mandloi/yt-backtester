import re
from google import genai


def get_gemini_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def extract_code_block(text: str, lang: str = "python") -> str:
    fence = "`" * 3
    match = re.search(rf"{fence}{lang}\s*(.*?){fence}", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(rf"{fence}\s*(.*?){fence}", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def ai_extract_rules(client: genai.Client, model: str, source_text: str, source_label: str) -> str:
    prompt = (
        "You are a quantitative trading analyst. Read the following trading content (YouTube transcript, "
        "plain-English notes, or Pine Script) and extract the strategy into a strict, objective, backtestable specification.\n\n"
        f"Source: {source_label}\n\n"
        f"Content:\n\"\"\"{source_text}\"\"\"\n\n"
        "Output in clean Markdown with these exact sections:\n"
        "- **Strategy Name:**\n"
        "- **Recommended Timeframe(s):**\n"
        "- **Indicators / Price Action Concepts:**\n"
        "- **Long Entry Rules:** (step-by-step)\n"
        "- **Short Entry Rules:** (step-by-step)\n"
        "- **Stop Loss (SL):**\n"
        "- **Take Profit (TP) / Exit Rules:**\n"
        "- **Filters / Edge Cases:** (e.g., session, trend filter, expiry)\n"
        "- **Missing or Ambiguous Details:** (flag anything missing and suggest a sensible default)\n\n"
        "If the content is in Hindi or Hinglish, translate and present the rules clearly in English.\n"
    )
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
        "5. Avoid lookahead bias: only reference closed/current bar values (`[-1]`, `[-2]`, etc.). If resampling to a higher timeframe on this IST-naive DataFrame, use TradingView UTC-aligned offsets: `resample('4h', offset='90min')`, `resample('1h', offset='30min')`, `resample('1D', offset='330min')`, shift by 1 completed bar so there is NO repainting, and `.reindex(self.data.df.index, method='ffill')`.\n"
        f"{session_instruction}\n"
        "7. For `self.buy(...)` and `self.sell(...)`, ensure `sl` and `tp` are strictly valid floats:\n"
        "   - For `buy`: `sl < current_close < tp`\n"
        "   - For `sell`: `tp < current_close < sl`\n"
        "   Guard against invalid/NaN prices before placing orders.\n"
        "8. Keep position sizing simple (omit `size` to use default; the user overrides sizing from the UI).\n"
        "9. Expose key numeric/boolean inputs (like `rr_ratio`, `atr_period`, `ema_len`) as simple class attributes on `GeneratedStrategy` for the Settings UI.\n"
        "10. When resampling with pandas, always use lowercase frequency strings ('4h', '1h', '15min', '5min') — NEVER uppercase 'H', 'T', or 'S'.\n"
        "11. NEVER pass Pine Script arguments like 'comment', 'id', or 'qty' to `self.buy()` or `self.sell()`. Only use valid Backtesting.py parameters: `size`, `limit`, `stop`, `sl`, `tp`, `tag`.\n"
        "12. `self.position` has NO `entry_price`, `sl`, or `tp` attributes (only `size`, `pl`, `pl_pct`, `is_long`, `is_short`, `close()`). To read entry price or modify SL/TP, use `self.trades[-1].entry_price`, `self.trades[-1].sl`, and `self.trades[-1].tp` after checking `if self.trades:`.\n"
        "13. To match TradingView Pine Script math, always compute ATR and RSI using Wilder's RMA (`ewm(alpha=1/n, adjust=False)`), NOT SMA or standard EMA.\n"
    )
    resp = client.models.generate_content(model=model, contents=prompt)
    return extract_code_block(resp.text, "python")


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
        "2. Keep the class name `GeneratedStrategy(Strategy)` and preserve its existing class-level input attributes.\n"
        "3. Do NOT import external libraries (`talib`, `pandas_ta`, etc.). Only `Strategy`, `crossover`, `pd`, `np` are in scope.\n"
        "4. Use lowercase pandas resample frequencies ('4h', '1h', '15min', '5min') with UTC-aligned offsets on IST data (`offset='90min'` for '4h', `offset='30min'` for '1h') — NEVER uppercase 'H', 'T', or 'S'.\n"
        "5. NEVER pass Pine Script arguments like `comment`, `id`, or `qty` to `self.buy()` or `self.sell()`. Only use `size`, `limit`, `stop`, `sl`, `tp`, `tag`.\n"
        "6. Ensure `sl` and `tp` are valid floats (buy: `sl < close < tp`; sell: `tp < close < sl`) and guard against `NaN`.\n"
        f"7. {session_note}\n"
        "8. `self.position` has NO `entry_price`, `sl`, or `tp` attributes. Use `self.trades[-1].entry_price`, `self.trades[-1].sl`, and `self.trades[-1].tp` after checking `if self.trades:`.\n"
        "9. Use Wilder's RMA (`ewm(alpha=1/n, adjust=False)`) for ATR and RSI to match TradingView.\n"
    )
    resp = client.models.generate_content(model=model, contents=prompt)
    return extract_code_block(resp.text, "python")


def ai_generate_pinescript(
    client: genai.Client,
    model: str,
    rules: str,
    python_code: str,
    params: dict,
    sess_start: str,
    sess_end: str,
    use_session: bool,
) -> str:
    fence = "`" * 3
    sess_str = f"{sess_start.replace(':', '')}-{sess_end.replace(':', '')}"
    prompt = (
        "You are an expert TradingView Pine Script v6 developer.\n"
        "Convert the strategy below into a clean, compilable, strictly NON-REPAINTING Pine Script v6 `strategy()`.\n\n"
        f"Strategy Rules:\n{rules}\n\n"
        f"Reference Python Code:\n{fence}python\n{python_code}\n{fence}\n\n"
        f"Active Parameter Values: {params}\n"
        f"IST Session Filter Enabled: {use_session} (Window: {sess_str} Asia/Kolkata)\n\n"
        "STRICT REQUIREMENTS:\n"
        f"1. Output ONLY valid Pine Script v6 code inside a single {fence}pinescript ... {fence} block.\n"
        "2. Start with `//@version=6` and `strategy(..., overlay=true, process_orders_on_close=false)`.\n"
        "3. Use `input.int`, `input.float`, `input.bool`, `input.string` with clear groups for all strategy parameters.\n"
        "4. Include an optional IST session filter using `not na(time(timeframe.period, i_session, \"Asia/Kolkata\"))`.\n"
        "5. If using higher-timeframe data via `request.security()`, ALWAYS use `[1]` with `lookahead=barmerge.lookahead_on` (or `barstate.isconfirmed` equivalent) so there is ZERO repainting.\n"
        "6. Plot SL/TP levels when in a trade and include clean JSON webhook `alert_message` strings on `strategy.entry` / `strategy.exit`.\n"
        "7. Ensure valid Pine Script v6 syntax (no deprecated v4/v5 functions, no multi-line ternary indentation bugs).\n"
    )
    resp = client.models.generate_content(model=model, contents=prompt)
    return extract_code_block(resp.text, "pinescript")


def ai_audit_results(
    client: genai.Client,
    model: str,
    rules: str,
    stats_dict: dict,
    funding_summary: dict,
    trades_sample: str,
) -> str:
    prompt = (
        "You are a candid quantitative trading reviewer. Analyse the backtest results below and give a practical "
        "profitability verdict and concrete improvement suggestions.\n\n"
        f"Strategy Rules:\n\"\"\"{rules}\"\"\"\n\n"
        f"Backtest Metrics:\n{stats_dict}\n\n"
        f"Perpetual Funding Drag Estimate:\n{funding_summary}\n\n"
        f"Sample of First 15 Trades (CSV):\n{trades_sample}\n\n"
        "Provide:\n"
        "1. **Verdict:** (Promising, Needs Filtering, Unprofitable, or Insufficient Sample Size)\n"
        "2. **Key Strengths & Red Flags:** (Profit Factor, Win Rate vs. Avg R:R, Max Drawdown, trade count, funding drag)\n"
        "3. **3 Specific Optimization Ideas:** (IST session tweaks, ATR volatility filter, HTF bias, RR adjustment, trailing stop)\n"
        "4. **Next Parameter Test:** (one concrete change to try next)\n\n"
        "Keep it concise, direct, and grounded in the numbers.\n"
    )
    resp = client.models.generate_content(model=model, contents=prompt)
    return resp.text
