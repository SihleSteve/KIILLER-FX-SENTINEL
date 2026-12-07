
import os
import json
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Body
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types

load_dotenv()

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

app = FastAPI(title="FX Sentinel AI Highs & Lows Scalper")
client = genai.Client(api_key=API_KEY) if API_KEY else None

if STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.get("/")
async def home():
    page = STATIC / "index.html"
    if not page.exists():
        raise HTTPException(
            status_code=500,
            detail="static/index.html is missing"
        )
    return FileResponse(page)


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "ai_configured": client is not None,
        "model": MODEL,
        "analysis_mode": "M15 Highs & Lows context + M5 scalping",
        "strategy": "Highs and Lows + Liquidity + Rejection + Retests"
    }


def parse_json_response(raw: str) -> dict[str, Any]:
    value = (raw or "").strip()

    value = re.sub(
        r"^```(?:json)?\s*",
        "",
        value,
        flags=re.IGNORECASE
    )
    value = re.sub(r"\s*```$", "", value)

    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start = value.find("{")
        end = value.rfind("}")

        if start < 0 or end <= start:
            raise ValueError("AI response did not contain valid JSON.")

        parsed = json.loads(value[start:end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("AI response was not a JSON object.")

    return parsed


@app.post("/api/analyze")
async def analyze(
    m15_image: UploadFile = File(...),
    m5_image: UploadFile = File(...),
    symbol: str = Form("Unknown")
):
    if client is None:
        raise HTTPException(
            status_code=503,
            detail="AI is not configured. Check GEMINI_API_KEY in Render Environment."
        )

    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/webp"
    }

    if (
        m15_image.content_type not in allowed_types
        or m5_image.content_type not in allowed_types
    ):
        raise HTTPException(
            status_code=400,
            detail="Upload both screenshots as JPG, PNG or WEBP."
        )

    m15_data = await m15_image.read()
    m5_data = await m5_image.read()

    max_bytes = 12 * 1024 * 1024

    if not m15_data or not m5_data:
        raise HTTPException(
            status_code=400,
            detail="Both M15 and M5 screenshots are required."
        )

    if len(m15_data) > max_bytes or len(m5_data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail="Each screenshot must be 12 MB or smaller."
        )

    prompt = f"""
You are FX SENTINEL AI, a professional price-action
and Highs & Lows scalping analysis assistant.

YOUR STRATEGY IS STRICTLY:

HIGHER HIGHS AND LOWER HIGHS.
HIGHER LOWS AND LOWER LOWS.
PREVIOUS DAY HIGH AND LOW.
PREVIOUS SESSION HIGH AND LOW.
SWING HIGH AND SWING LOW.
LIQUIDITY SWEEPS.
CANDLE REJECTION.
ENGULFING CANDLES.
BREAKOUT AND RETEST.
SUPPORT AND RESISTANCE.

DO NOT USE CHOCH OR BOS.
DO NOT REQUEST OR REQUIRE THEM.
DO NOT INCLUDE THEM IN YOUR ANALYSIS.

You receive TWO screenshots of the SAME intended instrument:

1. M15 = market context and important price levels.
2. M5 = entry confirmation and scalping execution.

User-entered instrument: {symbol or "Unknown"}.

IMPORTANT CHART RULES:

- Read chart labels when visible.
- If labels clearly show different instruments,
  set pair_match=false and direction=WAIT.
- If labels are unreadable, set pair_match="uncertain".
- Do not automatically force WAIT just because a label
  is unreadable.
- Warn the user to verify both instruments.
- Never invent prices, candles, levels or chart evidence.
- If a level cannot be read, describe it without inventing
  an exact price.
- Analyse only what is actually visible.
- Do not assume that previous-day or session levels
  are visible if the screenshot does not show them.

--------------------------------------------------
1. MARKET DIRECTION AND HIGH/LOW STRUCTURE
--------------------------------------------------

Analyse M15:

- Identify whether price is making higher highs
  and higher lows.
- Identify whether price is making lower highs
  and lower lows.
- Identify sideways or ranging conditions.
- Identify the latest important swing high.
- Identify the latest important swing low.
- Identify whether price is approaching an important
  high or low.
- Determine whether price is trending, ranging,
  reversing or consolidating.

Do not assume every broken high or low means
a valid trading opportunity.

--------------------------------------------------
2. IMPORTANT PRICE LEVELS
--------------------------------------------------

Identify when visible:

- Previous Day High (PDH).
- Previous Day Low (PDL).
- Previous session high.
- Previous session low.
- Recent M15 swing highs.
- Recent M15 swing lows.
- Recent M5 swing highs.
- Recent M5 swing lows.
- Equal highs.
- Equal lows.
- Clear support and resistance.

Explain which levels are most important
and why price may react there.

Do not invent levels that are not visible.

--------------------------------------------------
3. LIQUIDITY SWEEP DETECTION
--------------------------------------------------

BUY REVERSAL:

Look for:
- Price moving below an important previous low.
- Price rejecting that lower level.
- Price closing back above the swept level.
- Bullish rejection or engulfing confirmation.
- A sensible stop loss below the sweep low.

SELL REVERSAL:

Look for:
- Price moving above an important previous high.
- Price rejecting that higher level.
- Price closing back below the swept level.
- Bearish rejection or engulfing confirmation.
- A sensible stop loss above the sweep high.

IMPORTANT:

A wick alone is not enough to confirm a sweep.
Look for evidence that price rejected the level.

Distinguish a genuine rejection from a candle
that simply breaks through and continues.

--------------------------------------------------
4. CANDLE CONFIRMATION
--------------------------------------------------

Analyse M5 candles for:

- Strong bullish rejection.
- Strong bearish rejection.
- Bullish engulfing candles.
- Bearish engulfing candles.
- Long upper wicks.
- Long lower wicks.
- Strong bullish closes.
- Strong bearish closes.
- Weak candles and indecision.
- Whether the candle closed beyond or back inside
  an important price level.

A candle pattern by itself is not a guaranteed signal.

--------------------------------------------------
5. BREAKOUT AND RETEST
--------------------------------------------------

BUY CONTINUATION:

Look for:
- Price closing above an important resistance
  or previous swing high.
- A genuine candle close, not just a wick.
- Price returning to test the broken level.
- The old resistance holding as support.
- Bullish rejection or continuation confirmation.

SELL CONTINUATION:

Look for:
- Price closing below important support
  or a previous swing low.
- A genuine candle close, not just a wick.
- Price returning to test the broken level.
- The old support holding as resistance.
- Bearish rejection or continuation confirmation.

Avoid chasing a breakout after price has already
moved too far from the level.

--------------------------------------------------
6. SCALPING SIGNAL LOGIC
--------------------------------------------------

BUY SETUPS:

A BUY can qualify through either:

A. LIQUIDITY REVERSAL:
- Price sweeps an important low.
- Price reclaims the level.
- M5 shows credible bullish rejection or engulfing.
- Entry has a logical invalidation level.
- Target offers a sensible reward relative to risk.

B. BREAKOUT CONTINUATION:
- Price closes convincingly above an important high.
- Price retests the broken level.
- The level holds as support.
- M5 confirms bullish continuation.
- Entry has a logical invalidation level.

SELL SETUPS:

A SELL can qualify through either:

A. LIQUIDITY REVERSAL:
- Price sweeps an important high.
- Price reclaims the level from below.
- M5 shows credible bearish rejection or engulfing.
- Entry has a logical invalidation level.
- Target offers a sensible reward relative to risk.

B. BREAKOUT CONTINUATION:
- Price closes convincingly below an important low.
- Price retests the broken level.
- The level holds as resistance.
- M5 confirms bearish continuation.
- Entry has a logical invalidation level.

A valid setup does not need all four entry
conditions to occur simultaneously.

Do not force every trade to be a reversal.
Do not force every trade to be a breakout.

--------------------------------------------------
7. ENTRY AND RISK MANAGEMENT
--------------------------------------------------

ENTRY:
- Prefer entry after a confirmed rejection
  or successful breakout retest.
- Do not chase candles that have already travelled
  too far.
- Provide an entry zone only when supported
  by visible price action.

STOP LOSS:
- BUY: below the relevant sweep low or retest
  invalidation level.
- SELL: above the relevant sweep high or retest
  invalidation level.
- Do not place stops at arbitrary distances.

TAKE PROFIT:
- Use the next visible opposing swing high or low.
- Consider previous session and previous day levels.
- Do not invent a target price.

RISK/REWARD:
- Prefer at least 1:2.
- If a sensible 1:2 setup is not visible,
  explain the limitation.
- Never promise guaranteed profit.

--------------------------------------------------
8. WHEN TO RETURN WAIT
--------------------------------------------------

Use WAIT when:

- Price action is genuinely unclear.
- No meaningful high or low can be identified.
- A breakout has no convincing close or retest.
- A sweep has no credible rejection.
- M5 contradicts the proposed entry.
- Price is moving sideways without a clear setup.
- The entry is too late or the risk is unreasonable.
- There is no logical stop loss.
- The screenshots are incomplete or unreadable.

IMPORTANT:

Do not use WAIT merely because a sweep has not occurred
if a valid breakout-and-retest setup exists.

Do not require every setup to have every confirmation.

Do not manufacture BUY or SELL signals just to avoid WAIT.

--------------------------------------------------
9. CONFIDENCE SCORING
--------------------------------------------------

Confidence is an evidence score, not win probability.

Consider:
- Quality of important high/low levels.
- Quality of the liquidity sweep or breakout.
- Strength of candle confirmation.
- M15 and M5 agreement.
- Entry location.
- Stop-loss quality.
- Available reward relative to risk.

Do not give high confidence to weak or incomplete
chart evidence.

--------------------------------------------------
RETURN ONLY VALID JSON:

{{
  "direction": "BUY, SELL, or WAIT",
  "confidence": 0,
  "setup_type": "LIQUIDITY_REVERSAL, BREAKOUT_RETEST, or NONE",
  "pair_match": true,
  "symbol_detected_m15": "text",
  "symbol_detected_m5": "text",
  "m15_trend": "text",
  "m15_structure": "text",
  "m5_structure": "text",
  "high_low_levels": "text",
  "previous_day_levels": "text",
  "session_levels": "text",
  "liquidity_sweep": "text",
  "candle_confirmation": "text",
  "breakout_retest": "text",
  "support_resistance": "text",
  "entry_zone": "text",
  "stop_loss": "text",
  "take_profit": "text",
  "risk_reward": "text",
  "entry_trigger": "text",
  "key_levels": "text",
  "setup_checks": [
    {{
      "name": "text",
      "status": "PASS, FAIL, or UNCLEAR",
      "detail": "text"
    }}
  ],
  "reasoning": ["short explanation"],
  "invalid_if": "text",
  "limitations": ["short limitation"]
}}

RULES FOR JSON:

- Confidence must be an integer from 0 to 100.
- Include 5 to 8 setup_checks.
- Use concise, specific explanations.
- Do not include CHOCH, BOS, OB or FVG fields.
- Never invent prices.
- Use WAIT if there is no defensible setup.
"""

    try:
        m15_part = types.Part.from_bytes(
            data=m15_data,
            mime_type=m15_image.content_type
        )

        m5_part = types.Part.from_bytes(
            data=m5_data,
            mime_type=m5_image.content_type
        )

        response = client.models.generate_content(
            model=MODEL,
            contents=[
                prompt,
                "M15 market context chart:",
                m15_part,
                "M5 scalping entry chart:",
                m5_part
            ],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json"
            )
        )

        result = parse_json_response(response.text or "")

    except Exception as exc:
        message = str(exc)
        upper = message.upper()

        if (
            "503" in message
            or "UNAVAILABLE" in upper
            or "HIGH DEMAND" in upper
        ):
            raise HTTPException(
                status_code=503,
                detail="Gemini is temporarily busy. Wait and try again."
            )

        raise HTTPException(
            status_code=502,
            detail=f"Chart analysis failed: {message[:300]}"
        )

    direction = str(result.get("direction", "WAIT")).upper()

    if direction not in {"BUY", "SELL", "WAIT"}:
        direction = "WAIT"

    try:
        confidence = max(
            0,
            min(100, int(result.get("confidence", 0)))
        )
    except (TypeError, ValueError):
        confidence = 0

    pair_match = result.get("pair_match", "uncertain")

    if pair_match not in {True, False, "uncertain"}:
        pair_match = "uncertain"

    if pair_match is False:
        direction = "WAIT"

    setup_type = str(
        result.get("setup_type", "NONE")
    ).upper()

    if setup_type not in {
        "LIQUIDITY_REVERSAL",
        "BREAKOUT_RETEST",
        "NONE"
    }:
        setup_type = "NONE"

    if direction == "WAIT":
        setup_type = "NONE"

    text_fields = [
        "m15_trend",
        "m15_structure",
        "m5_structure",
        "high_low_levels",
        "previous_day_levels",
        "session_levels",
        "liquidity_sweep",
        "candle_confirmation",
        "breakout_retest",
        "support_resistance",
        "entry_zone",
        "stop_loss",
        "take_profit",
        "risk_reward",
        "entry_trigger",
        "key_levels",
        "invalid_if"
    ]

    for field in text_fields:
        value = result.get(field)

        if not isinstance(value, str):
            result[field] = "Not clearly identified from screenshots."

    for field in ["reasoning", "limitations"]:
        if not isinstance(result.get(field), list):
            result[field] = []

    checks = result.get("setup_checks")

    if not isinstance(checks, list):
        checks = []

    result["setup_checks"] = checks[:8]

    result["direction"] = direction
    result["confidence"] = confidence
    result["pair_match"] = pair_match
    result["setup_type"] = setup_type

    result["disclaimer"] = (
        "AI chart analysis can be wrong. Verify the instrument, "
        "entry, stop loss and risk independently. Confidence is "
        "an evidence score, not win probability. This is analysis, "
        "not a guarantee."
    )

    return result


# Risk-budget preview only.
# This endpoint does not calculate broker lot sizes
# or place trades.

@app.post("/api/risk/preview")
async def risk_preview(payload: dict = Body(...)):
    try:
        equity = float(payload.get("equity", 0))
        risk_percent = float(
            payload.get("risk_percent", 0.75)
        )
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Enter valid numeric equity and risk percentage."
        )

    if equity <= 0:
        raise HTTPException(
            status_code=400,
            detail="Account equity must be greater than zero."
        )

    if risk_percent <= 0 or risk_percent > 5:
        raise HTTPException(
            status_code=400,
            detail="Risk must be greater than 0 and no more than 5."
        )

    risk_amount = equity * (risk_percent / 100.0)

    return {
        "status": "preview_only",
        "equity": round(equity, 2),
        "risk_percent": round(risk_percent, 3),
        "maximum_planned_loss": round(risk_amount, 2),
        "currency": str(
            payload.get("currency", "account currency")
        )[:12],
        "note": (
            "Risk budget only. Not a lot-size calculation or an order. "
            "Actual loss can differ due to slippage, gaps and fees."
        )
    }
