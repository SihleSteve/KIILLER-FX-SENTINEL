
import os
import json
import re
import asyncio
from pathlib import Path
from typing import Any

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types

# ==========================================
# FX SENTINEL AI - LIQUIDITY HUNTER
# EARLY ENTRY EDITION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

MAX_IMAGE_SIZE = 12 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}

app = FastAPI(title="FX Sentinel AI Liquidity Hunter")

client = genai.Client(api_key=API_KEY) if API_KEY else None

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def home():
    page = STATIC_DIR / "index.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html missing")
    return FileResponse(str(page))


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "ai_configured": bool(API_KEY),
        "model": MODEL,
        "strategy": "Liquidity Hunter - Early Entry",
        "entry_mode": "Sweep + Displacement Confirmation",
        "timeframes": ["M15", "M5"],
        "sessions": "All day"
    }


async def read_chart(file: UploadFile):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Upload PNG, JPG or WEBP chart images."
        )

    data = await file.read()

    if not data:
        raise HTTPException(status_code=400, detail="Image is empty.")

    if len(data) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Each image must be 12 MB or smaller."
        )

    return data, file.content_type


# ==========================================
# LIQUIDITY HUNTER AI INSTRUCTIONS
# ==========================================

def build_prompt(symbol: str) -> str:
    return f"""
You are FX SENTINEL AI, an advanced multi-asset
LIQUIDITY HUNTER scalping analyst.

SELECTED INSTRUMENT: {symbol}

CHARTS:
IMAGE 1 = M15 market context.
IMAGE 2 = M5 entry chart.

PRIMARY STRATEGY:
LIQUIDITY SWEEP + DISPLACEMENT + EARLY ENTRY.

Your job is to actively identify valid BUY and SELL
scalping opportunities, not to wait unnecessarily.

IMPORTANT:
Do not use CHOCH or BOS as mandatory conditions.
Do not require a pullback or retest before every entry.
Do not restrict analysis to London, New York or Asian sessions.
Do not invent prices, candles, volume or indicator readings.
Do not pretend to have live market data.

A. M15 MARKET CONTEXT

Identify:
- Recent swing highs and lows.
- Higher highs and higher lows.
- Lower highs and lower lows.
- Equal highs and equal lows.
- Important support and resistance.
- Nearby liquidity pools.
- Supply and demand areas.
- Whether price is trending or ranging.

B. LIQUIDITY SWEEP

Look for:
- Price moving below a previous swing low.
- Price moving above a previous swing high.
- Equal-high or equal-low liquidity being taken.
- A false breakout followed by rejection.
- A candle closing back inside the previous range.

A wick alone is NOT sufficient confirmation.

C. DISPLACEMENT

Look for:
- Strong bullish or bearish candle bodies.
- Strong closes away from the swept level.
- Momentum expansion.
- Consecutive directional candles.
- Rejection of the opposite direction.

Compare candle size with nearby candles where visible.

D. EARLY ENTRY RULES

BUY SETUP:
1. Price takes sell-side liquidity below a relevant low.
2. Price rejects the lower level.
3. A completed M5 candle closes back above the swept level
   or shows clear bullish displacement away from it.
4. There is room toward a realistic upside target.
5. Enter after the confirmation candle closes.
6. Do NOT wait for a full demand-zone retest.

SELL SETUP:
1. Price takes buy-side liquidity above a relevant high.
2. Price rejects the upper level.
3. A completed M5 candle closes back below the swept level
   or shows clear bearish displacement away from it.
4. There is room toward a realistic downside target.
5. Enter after the confirmation candle closes.
6. Do NOT wait for a full supply-zone retest.

E. CONTINUATION OPPORTUNITIES

Do not only look for reversals.

A continuation setup may qualify when:
- M15 direction is clear.
- M5 shows a pullback toward a visible level.
- Price rejects that level.
- A strong candle resumes the directional move.
- There is enough space to the next liquidity target.

F. ENTRY DECISION

Use exactly one direction:
BUY, SELL or WAIT.

Prefer an early confirmed entry over a late retest entry.

A BUY or SELL is allowed when the chart shows a defensible
completed-candle trigger.

Do not require every condition to be present.

Use WAIT only when:
- No reliable trigger is visible.
- Price is moving without a defensible entry.
- Evidence conflicts materially.
- Instrument identity is mismatched.
- Stop loss or target cannot be reasonably identified.

Do not force signals just to increase signal count.

G. STOP LOSS AND TARGET

For BUY:
- Stop below the sweep extreme or logical invalidation level.

For SELL:
- Stop above the sweep extreme or logical invalidation level.

Target the next opposing liquidity pool, swing high/low,
support or resistance.

Aim for approximately 1.5R or better where the chart allows.
A scalp target of 20 pips or equivalent is a preference,
NOT a forced target.

Do not assume all instruments use the same pip size.
Do not invent exact prices.
If a level is unreadable, say Unavailable.

H. CONFIDENCE

Give an evidence score from 0 to 100.
This is NOT the probability of winning.

Base it on:
- Liquidity evidence.
- Rejection quality.
- Displacement strength.
- M15 context.
- M5 confirmation.
- Available target space.
- Stop-loss clarity.

Do not inflate scores.

I. INSTRUMENT VALIDATION

Check that both charts show the selected instrument.
If they clearly show different instruments:
direction = WAIT
pair_match = false
all trade levels = Unavailable.

If instrument labels are unreadable, report uncertain.
Do not invent the instrument.

Return ONLY valid JSON with this structure:

{{
  "direction": "WAIT",
  "confidence": 0,
  "pair_match": "uncertain",
  "symbol_detected_m15": "Unknown",
  "symbol_detected_m5": "Unknown",
  "setup_type": "NONE",
  "entry_mode": "EARLY_CONFIRMATION",
  "entry_timing": "Not triggered",
  "m15_trend": "Analysis",
  "m15_structure": "Analysis",
  "m5_structure": "Analysis",
  "high_low_levels": "Analysis",
  "previous_day_levels": "Not visible",
  "session_levels": "Not visible",
  "liquidity_sweep": "Analysis",
  "candle_confirmation": "Analysis",
  "displacement": "Analysis",
  "breaker_supply_demand": "Analysis",
  "breakout_retest": "Analysis",
  "support_resistance": "Analysis",
  "entry_zone": "Unavailable",
  "stop_loss": "Unavailable",
  "take_profit": "Unavailable",
  "risk_reward": "Unavailable",
  "entry_trigger": "Explanation",
  "key_levels": "Analysis",
  "setup_checks": [
    {{
      "name": "Liquidity sweep",
      "status": "UNCLEAR",
      "detail": "Explanation"
    }}
  ],
  "reasoning": ["Explanation"],
  "invalid_if": "Invalidation conditions",
  "limitations": ["Chart limitations"],
  "disclaimer": "AI analysis is not financial advice. Verify all levels."
}}

JSON RULES:
- direction: BUY, SELL or WAIT.
- confidence: integer 0-100.
- pair_match: true, false or "uncertain".
- setup_type: LIQUIDITY_REVERSAL, BREAKOUT_RETEST,
  CONTINUATION or NONE.
- setup_checks: list of name, status and detail objects.
- status: PASS, FAIL or UNCLEAR.
- reasoning and limitations: lists of strings.
- Never return invented prices.
- Never return actionable trade levels for WAIT.
- Do not claim a candle has closed if the screenshot
  does not establish that fact.
"""


# ==========================================
# RESPONSE VALIDATION
# ==========================================

def extract_json(raw: str) -> dict:
    if not raw:
        raise ValueError("Gemini returned an empty response.")

    cleaned = raw.strip()
    cleaned = re.sub(
        r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE
    )
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start < 0 or end <= start:
        raise ValueError("No valid JSON object returned.")

    result = json.loads(cleaned[start:end + 1])

    if not isinstance(result, dict):
        raise ValueError("Invalid AI response structure.")

    return result


def safe_text(value: Any, default="Not clearly identified"):
    if value is None or value == "":
        return default
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)[:2000]


def clean_result(data: dict, symbol: str) -> dict:

    direction = str(data.get("direction", "WAIT")).upper()

    if direction not in {"BUY", "SELL", "WAIT"}:
        direction = "WAIT"

    try:
        confidence = int(data.get("confidence", 0))
    except (ValueError, TypeError):
        confidence = 0

    confidence = max(0, min(100, confidence))

    pair_match = data.get("pair_match", "uncertain")
    if pair_match not in (True, False, "uncertain"):
        pair_match = "uncertain"

    setup_type = str(data.get("setup_type", "NONE")).upper()

    allowed_setups = {
        "LIQUIDITY_REVERSAL",
        "BREAKOUT_RETEST",
        "CONTINUATION",
        "NONE"
    }

    if setup_type not in allowed_setups:
        setup_type = "NONE"

    if pair_match is False:
        direction = "WAIT"
        confidence = min(confidence, 25)
        setup_type = "NONE"

    result = {
        "direction": direction,
        "confidence": confidence,
        "pair_match": pair_match,
        "symbol_selected": symbol,
        "symbol_detected_m15": safe_text(
            data.get("symbol_detected_m15")
        ),
        "symbol_detected_m5": safe_text(
            data.get("symbol_detected_m5")
        ),
        "setup_type": setup_type,
        "entry_mode": safe_text(
            data.get("entry_mode"), "EARLY_CONFIRMATION"
        ),
        "entry_timing": safe_text(data.get("entry_timing")),
        "m15_trend": safe_text(data.get("m15_trend")),
        "m15_structure": safe_text(data.get("m15_structure")),
        "m5_structure": safe_text(data.get("m5_structure")),
        "high_low_levels": safe_text(data.get("high_low_levels")),
        "previous_day_levels": safe_text(data.get("previous_day_levels")),
        "session_levels": safe_text(data.get("session_levels")),
        "liquidity_sweep": safe_text(data.get("liquidity_sweep")),
        "candle_confirmation": safe_text(
            data.get("candle_confirmation")
        ),
        "displacement": safe_text(data.get("displacement")),
        "breaker_supply_demand": safe_text(
            data.get("breaker_supply_demand")
        ),
        "breakout_retest": safe_text(data.get("breakout_retest")),
        "support_resistance": safe_text(data.get("support_resistance")),
        "entry_zone": safe_text(data.get("entry_zone"), "Unavailable"),
        "stop_loss": safe_text(data.get("stop_loss"), "Unavailable"),
        "take_profit": safe_text(data.get("take_profit"), "Unavailable"),
        "risk_reward": safe_text(data.get("risk_reward"), "Unavailable"),
        "entry_trigger": safe_text(data.get("entry_trigger")),
        "key_levels": safe_text(data.get("key_levels")),
        "invalid_if": safe_text(data.get("invalid_if")),
        "disclaimer": safe_text(
            data.get("disclaimer"),
            "AI analysis is not financial advice. Verify all levels."
        ),
        "setup_checks": [],
        "reasoning": [],
        "limitations": []
    }

    for item in data.get("setup_checks", [])[:8]:
        if not isinstance(item, dict):
            continue

        status = str(item.get("status", "UNCLEAR")).upper()
        if status not in {"PASS", "FAIL", "UNCLEAR"}:
            status = "UNCLEAR"

        result["setup_checks"].append({
            "name": safe_text(item.get("name"), "Setup check"),
            "status": status,
            "detail": safe_text(item.get("detail"))
        })

    for field in ("reasoning", "limitations"):
        value = data.get(field, [])
        if isinstance(value, list):
            result[field] = [safe_text(x) for x in value[:8]]
        elif isinstance(value, str):
            result[field] = [value[:1000]]

    if direction == "WAIT":
        result["entry_zone"] = "Unavailable"
        result["stop_loss"] = "Unavailable"
        result["take_profit"] = "Unavailable"
        result["risk_reward"] = "Unavailable"

    return result


# ==========================================
# MAIN SCANNER
# ==========================================

@app.post("/api/analyze")
async def analyze(
    m15_image: UploadFile = File(...),
    m5_image: UploadFile = File(...),
    symbol: str = Form("Unknown")
):

    if client is None:
        raise HTTPException(
            status_code=503,
            detail="Gemini is not configured. Check GEMINI_API_KEY in Render."
        )

    m15_data, m15_type = await read_chart(m15_image)
    m5_data, m5_type = await read_chart(m5_image)

    selected_symbol = (symbol or "Unknown").strip()[:40]

    prompt = build_prompt(selected_symbol)

    try:
        def run_gemini():
            return client.models.generate_content(
                model=MODEL,
                contents=[
                    prompt,
                    types.Part.from_bytes(
                        data=m15_data,
                        mime_type=m15_type
                    ),
                    types.Part.from_bytes(
                        data=m5_data,
                        mime_type=m5_type
                    )
                ],
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    response_mime_type="application/json"
                )
            )

        response = await asyncio.to_thread(run_gemini)

        raw = response.text or ""
        parsed = extract_json(raw)
        result = clean_result(parsed, selected_symbol)

        result["timeframes_selected"] = ["M15", "M5"]

        return result

    except HTTPException:
        raise

    except Exception as error:
        print("LIQUIDITY HUNTER ERROR:", repr(error))
        raise HTTPException(
            status_code=502,
            detail="Gemini analysis failed. Check Render logs and model settings, then try again."
        )


# ==========================================
# RISK PREVIEW - NO LIVE ORDERS
# ==========================================

@app.post("/api/risk/preview")
async def risk_preview(
    equity: float = Form(...),
    risk_percent: float = Form(0.75)
):
    if equity <= 0:
        raise HTTPException(
            status_code=400,
            detail="Equity must be greater than zero."
        )

    if risk_percent <= 0 or risk_percent > 5:
        raise HTTPException(
            status_code=400,
            detail="Risk must be above 0 and no more than 5%."
        )

    risk_amount = equity * risk_percent / 100

    return {
        "equity": round(equity, 2),
        "risk_percent": risk_percent,
        "maximum_planned_loss": round(risk_amount, 2),
        "note": "Risk preview only. No orders are placed."
    }
