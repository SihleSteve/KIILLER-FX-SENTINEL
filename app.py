
import os
import json
import base64
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types


# --------------------------------------------------
# FX SENTINEL AI - HIGHS & LOWS SCANNER
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="FX Sentinel AI Highs and Lows Scanner")

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

client = genai.Client(api_key=API_KEY) if API_KEY else None

MAX_IMAGE_SIZE = 12 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}


@app.get("/")
async def home():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(str(index_file))


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "ai_configured": bool(API_KEY),
        "model": MODEL,
        "strategy": "Highs and Lows + Liquidity + Rejection + Retest"
    }


# --------------------------------------------------
# IMAGE VALIDATION
# --------------------------------------------------

async def read_chart(file: UploadFile):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Upload a PNG, JPG or WEBP chart image."
        )

    data = await file.read()

    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    if len(data) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=400,
            detail="Each chart image must be smaller than 12 MB."
        )

    return data, file.content_type


# --------------------------------------------------
# AI PROMPT
# --------------------------------------------------

def build_prompt(symbol: str) -> str:
    return f"""
You are FX SENTINEL AI, a disciplined multi-asset scalping analyst.

STRATEGY:
HIGHS & LOWS + LIQUIDITY + REJECTION + BREAKOUT/RETEST.

The user supplies:
- M15 chart: market context and important levels.
- M5 chart: entry confirmation.

SELECTED INSTRUMENT: {symbol}

IMPORTANT STRATEGY RULES:
1. Do NOT use CHOCH or BOS.
2. Do NOT use order blocks or fair value gaps.
3. Do NOT mention these concepts in your analysis.
4. Focus on price highs, lows, liquidity, candle rejection,
   support, resistance, breakouts and retests.
5. Never invent prices or levels that cannot be read from the charts.
6. If a level cannot be identified, say "Not clearly visible".
7. Do not force BUY or SELL signals.
8. WAIT is correct when there is no defensible setup.
9. Do not treat a wick alone as confirmation of a trade.
10. Do not assume a breakout is valid until price has shown
    a convincing close and, where appropriate, a retest.

ANALYSIS PROCESS:

A. M15 MARKET CONTEXT
- Identify the general trend or range.
- Identify recent swing highs and swing lows.
- Identify visible support and resistance.
- Identify previous-day high and low only if visible or clearly
  inferable from the chart.
- Identify session highs and lows only if visible.
- Explain whether price is approaching an important level.

B. LIQUIDITY
- Look for price moving above a previous high and rejecting.
- Look for price moving below a previous low and rejecting.
- Distinguish a confirmed sweep/rejection from an ordinary breakout.
- State whether liquidity has been taken, not taken, or is unclear.

C. M5 ENTRY CONFIRMATION
- Look for a clear rejection candle.
- Look for a bullish or bearish engulfing candle where visible.
- Look for a breakout followed by a retest.
- Explain whether the entry trigger has actually occurred.
- Do not claim confirmation from an incomplete candle.

D. SETUP TYPES
Choose exactly one:
- LIQUIDITY_REVERSAL
- BREAKOUT_RETEST
- NONE

E. SIGNAL
BUY:
Only when the M15 context and M5 entry evidence support a bullish
setup with a clear entry trigger.

SELL:
Only when the M15 context and M5 entry evidence support a bearish
setup with a clear entry trigger.

WAIT:
When evidence is mixed, the entry is premature, the market is ranging
without a clear setup, or the chart does not provide enough information.

F. TRADE LEVELS
- Provide an entry zone only if a valid setup exists.
- Stop loss must be beyond a logical invalidation level.
- Take profit should target a realistic opposing high, low,
  support or resistance level.
- Never invent exact prices.
- If a valid level cannot be determined, return "Unavailable".
- Give a realistic risk/reward estimate only when levels support it.

G. CONFIDENCE
Return an evidence score from 0 to 100.
This is NOT a probability of winning.
Do not inflate the score.
A WAIT signal can still have a high evidence score if the market
context is clear but there is no entry trigger.

Return ONLY valid JSON using exactly this structure:

{{
  "direction": "BUY",
  "confidence": 0,
  "pair_match": true,
  "symbol_detected_m15": "Unknown",
  "symbol_detected_m5": "Unknown",
  "setup_type": "NONE",
  "m15_trend": "Analysis of M15 trend or range",
  "m15_structure": "Description of visible highs and lows",
  "m5_structure": "Description of M5 price action",
  "high_low_levels": "Important visible swing highs and lows",
  "previous_day_levels": "Previous day high and low, or not visible",
  "session_levels": "Session highs and lows, or not visible",
  "liquidity_sweep": "Sweep analysis",
  "candle_confirmation": "Rejection or engulfing evidence",
  "breakout_retest": "Breakout and retest analysis",
  "support_resistance": "Relevant support and resistance",
  "entry_zone": "Unavailable",
  "stop_loss": "Unavailable",
  "take_profit": "Unavailable",
  "risk_reward": "Unavailable",
  "entry_trigger": "What must happen before entry",
  "key_levels": "Important prices and levels",
  "setup_checks": [
    {{
      "name": "M15 context",
      "status": "PASS",
      "detail": "Explanation"
    }}
  ],
  "reasoning": [
    "Reason one",
    "Reason two"
  ],
  "invalid_if": "Conditions that invalidate the setup",
  "limitations": [
    "Chart limitations or missing information"
  ],
  "disclaimer": "AI analysis is not financial advice. Verify all levels before trading."
}}

JSON RULES:
- direction must be BUY, SELL or WAIT.
- confidence must be an integer from 0 to 100.
- pair_match must be true, false or "uncertain".
- setup_type must be LIQUIDITY_REVERSAL, BREAKOUT_RETEST or NONE.
- setup_checks must be a list of objects with name, status and detail.
- status must be PASS, FAIL or UNCLEAR.
- reasoning and limitations must be lists of strings.
- If the M15 and M5 instruments do not match, set pair_match to false,
  direction to WAIT, and trade levels to "Unavailable".
- If the instrument cannot be confidently identified, use "uncertain".
- Do not create fake prices or pretend missing information is visible.
"""


# --------------------------------------------------
# JSON EXTRACTION
# --------------------------------------------------

def extract_json(text: str) -> dict:
    if not text:
        raise ValueError("AI returned an empty response.")

    cleaned = text.strip()

    cleaned = re.sub(r"^```(?:json)?", "", cleaned)
    cleaned = re.sub(r"```$", "", cleaned).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("AI response did not contain valid JSON.")

    return json.loads(cleaned[start:end + 1])


def safe_text(value: Any, default="Not clearly identified"):
    if value is None or value == "":
        return default
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)[:2000]


def clean_result(data: dict, symbol: str) -> dict:
    allowed_directions = {"BUY", "SELL", "WAIT"}
    allowed_setups = {"LIQUIDITY_REVERSAL", "BREAKOUT_RETEST", "NONE"}
    allowed_match = {True, False, "uncertain"}

    direction = str(data.get("direction", "WAIT")).upper()
    if direction not in allowed_directions:
        direction = "WAIT"

    try:
        confidence = int(data.get("confidence", 0))
    except (ValueError, TypeError):
        confidence = 0

    confidence = max(0, min(100, confidence))

    pair_match = data.get("pair_match", "uncertain")
    if pair_match not in allowed_match:
        pair_match = "uncertain"

    setup_type = str(data.get("setup_type", "NONE")).upper()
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
        "symbol_detected_m15": safe_text(data.get("symbol_detected_m15")),
        "symbol_detected_m5": safe_text(data.get("symbol_detected_m5")),
        "setup_type": setup_type,
        "m15_trend": safe_text(data.get("m15_trend")),
        "m15_structure": safe_text(data.get("m15_structure")),
        "m5_structure": safe_text(data.get("m5_structure")),
        "high_low_levels": safe_text(data.get("high_low_levels")),
        "previous_day_levels": safe_text(data.get("previous_day_levels")),
        "session_levels": safe_text(data.get("session_levels")),
        "liquidity_sweep": safe_text(data.get("liquidity_sweep")),
        "candle_confirmation": safe_text(data.get("candle_confirmation")),
        "breakout_retest": safe_text(data.get("breakout_retest")),
        "support_resistance": safe_text(data.get("support_resistance")),
        "entry_zone": safe_text(data.get("entry_zone"), "Unavailable"),
        "stop_loss": safe_text(data.get("stop_loss"), "Unavailable"),
        "take_profit": safe_text(data.get("take_profit"), "Unavailable"),
        "risk_reward": safe_text(data.get("risk_reward"), "Unavailable"),
        "entry_trigger": safe_text(data.get("entry_trigger")),
        "key_levels": safe_text(data.get("key_levels")),
        "setup_checks": [],
        "reasoning": [],
        "invalid_if": safe_text(data.get("invalid_if")),
        "limitations": [],
        "disclaimer": safe_text(
            data.get("disclaimer"),
            "AI analysis is not financial advice. Verify all levels before trading."
        )
    }

    checks = data.get("setup_checks", [])
    if isinstance(checks, list):
        for item in checks[:8]:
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

    reasoning = data.get("reasoning", [])
    if isinstance(reasoning, list):
        result["reasoning"] = [safe_text(x) for x in reasoning[:8]]
    elif isinstance(reasoning, str):
        result["reasoning"] = [reasoning[:1000]]

    limitations = data.get("limitations", [])
    if isinstance(limitations, list):
        result["limitations"] = [safe_text(x) for x in limitations[:8]]
    elif isinstance(limitations, str):
        result["limitations"] = [limitations[:1000]]

    # Do not display actionable levels for a WAIT or mismatched pair.
    if direction == "WAIT":
        result["entry_zone"] = "Unavailable"
        result["stop_loss"] = "Unavailable"
        result["take_profit"] = "Unavailable"
        result["risk_reward"] = "Unavailable"

    return result


# --------------------------------------------------
# MAIN ANALYSIS ENDPOINT
# --------------------------------------------------

@app.post("/api/analyze")
async def analyze(
    m15_image: UploadFile = File(...),
    m5_image: UploadFile = File(...),
    symbol: str = Form("Unknown")
):
    if not client:
        raise HTTPException(
            status_code=503,
            detail="Gemini API is not configured. Add GEMINI_API_KEY in Render environment variables."
        )

    m15_data, m15_type = await read_chart(m15_image)
    m5_data, m5_type = await read_chart(m5_image)

    selected_symbol = (symbol or "Unknown").strip()[:40]

    prompt = build_prompt(selected_symbol)

    try:
        response = client.models.generate_content(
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

        raw_text = response.text or ""
        parsed = extract_json(raw_text)
        result = clean_result(parsed, selected_symbol)

        result["symbol_selected"] = selected_symbol
        result["timeframes_selected"] = ["M15", "M5"]

        return result

    except HTTPException:
        raise

    except Exception as error:
        print("ANALYSIS ERROR:", repr(error))
        raise HTTPException(
            status_code=502,
            detail="AI analysis failed. Please try again. If the problem continues, check the Render logs and Gemini model configuration."
        )


# --------------------------------------------------
# RISK PREVIEW
# --------------------------------------------------

@app.post("/api/risk/preview")
async def risk_preview(
    equity: float = Form(...),
    risk_percent: float = Form(0.75)
):
    if equity <= 0:
        raise HTTPException(status_code=400, detail="Equity must be greater than zero.")

    if risk_percent <= 0 or risk_percent > 5:
        raise HTTPException(
            status_code=400,
            detail="Risk percentage must be greater than 0 and no more than 5."
        )

    risk_amount = equity * (risk_percent / 100)

    return {
        "equity": round(equity, 2),
        "risk_percent": risk_percent,
        "maximum_planned_loss": round(risk_amount, 2),
        "note": "Risk preview only. This endpoint does not calculate lot size or place trades."
    }
