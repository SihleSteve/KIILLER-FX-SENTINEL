
import os
import json
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types

load_dotenv()

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

MAX_IMAGE_BYTES = 12 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}

app = FastAPI(title="FX Sentinel AI Personal Scanner")
client = genai.Client(api_key=API_KEY) if API_KEY else None

if STATIC_DIR.exists():
    app.mount(
        "/static",
        StaticFiles(directory=str(STATIC_DIR)),
        name="static"
    )


@app.get("/")
async def home():
    page = STATIC_DIR / "index.html"

    if not page.exists():
        raise HTTPException(
            status_code=500,
            detail="static/index.html is missing."
        )

    return FileResponse(page)


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "ai_configured": client is not None,
        "model": MODEL,
        "analysis_mode": "H1 trend + M15 SMC/ICT confirmation",
        "version": "2.0"
    }


def parse_ai_json(raw: str) -> dict[str, Any]:
    value = (raw or "").strip()

    value = re.sub(
        r"^```(?:json)?\s*",
        "",
        value,
        flags=re.IGNORECASE
    )

    value = re.sub(r"\s*```$", "", value)

    try:
        result = json.loads(value)

    except json.JSONDecodeError:
        start = value.find("{")
        end = value.rfind("}")

        if start < 0 or end <= start:
            raise ValueError("Gemini returned no valid JSON.")

        result = json.loads(value[start:end + 1])

    if not isinstance(result, dict):
        raise ValueError("Invalid AI response format.")

    return result


async def read_chart(upload: UploadFile, label: str):
    if upload.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"{label}: use JPG, PNG or WEBP."
        )

    data = await upload.read()

    if not data:
        raise HTTPException(
            status_code=400,
            detail=f"{label}: image is empty."
        )

    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"{label}: image must be under 12 MB."
        )

    return data, upload.content_type


@app.post("/api/analyze")
async def analyze(
    h1_image: UploadFile = File(...),
    m15_image: UploadFile = File(...),
    symbol: str = Form("Unknown")
):

    if client is None:
        raise HTTPException(
            status_code=503,
            detail="AI is not configured. Check GEMINI_API_KEY in Render Environment."
        )

    h1_data, h1_mime = await read_chart(
        h1_image, "H1 chart"
    )

    m15_data, m15_mime = await read_chart(
        m15_image, "M15 chart"
    )

    prompt = f"""
You are FX SENTINEL AI, a cautious professional-style
visual Forex chart analysis assistant.

You receive TWO screenshots.

IMAGE 1:
H1 timeframe.
Use it for higher-timeframe market direction.

IMAGE 2:
M15 timeframe.
Use it for entry confirmation.

USER ENTERED SYMBOL:
{symbol or "Unknown"}

IMPORTANT INSTRUMENT CHECK:

Read the visible instrument labels on both charts.

Do not assume both screenshots show the same pair.

If the labels clearly differ:
pair_match = false
direction = WAIT

If either label cannot be confidently identified:
pair_match = "uncertain"
direction = WAIT

The typed symbol is not proof that the images match.

ANALYSIS FRAMEWORK:

1. H1 MARKET STRUCTURE
- Higher highs and higher lows.
- Lower highs and lower lows.
- Break of structure (BOS).
- Change of character (CHOCH).
- Overall bullish, bearish or ranging conditions.

2. M15 MARKET STRUCTURE
- Bullish or bearish BOS.
- Bullish or bearish CHOCH.
- Displacement.
- Market structure confirmation.
- Whether M15 agrees with H1.

3. LIQUIDITY ANALYSIS
- Buy-side liquidity.
- Sell-side liquidity.
- Equal highs and equal lows.
- Liquidity sweeps.
- Rejection after a sweep.

4. ORDER BLOCK ANALYSIS
- Possible bullish order block.
- Possible bearish order block.
- Whether price returned to the zone.
- Whether the zone shows a valid reaction.

5. FAIR VALUE GAP
- Bullish FVG.
- Bearish FVG.
- Whether price returned to the gap.
- Whether the gap is still relevant.

6. ENTRY CONFIRMATION
Look for:
- Liquidity sweep.
- Market structure shift.
- BOS or CHOCH.
- Displacement.
- Retest of a relevant zone.
- Confirmation candle.

Do not claim a pattern exists unless supported
by visible chart evidence.

SIGNAL RULES:

BUY:
Only when H1 is sufficiently bullish and M15
shows a coherent bullish setup with confirmation.

SELL:
Only when H1 is sufficiently bearish and M15
shows a coherent bearish setup with confirmation.

WAIT:
When confirmation is missing, unclear or conflicting.

Never force BUY or SELL.

PRICE AND RISK RULES:

Do not invent live prices or unseen levels.

Only provide entry, stop loss and take profit
when they can be reasonably identified from
visible chart structure.

Otherwise write:
"Not reliably readable from screenshots"

Do not promise profits.
Do not claim a guaranteed win rate.
Do not confuse evidence score with probability.

Return ONLY valid JSON in this format:

{{
  "direction": "BUY, SELL, or WAIT",
  "confidence": 0,
  "pair_match": true,
  "symbol_detected_h1": "text",
  "symbol_detected_m15": "text",
  "h1_trend": "text",
  "m15_structure": "text",
  "liquidity": "text",
  "smc_ict_assessment": "text",

  "setup_checks": [
    {{
      "check": "H1 trend alignment",
      "status": "PASS, FAIL, or UNCLEAR",
      "note": "Explanation"
    }}
  ],

  "entry_zone": "text",
  "stop_loss": "text",
  "take_profit": "text",
  "risk_reward": "text",
  "entry_trigger": "text",
  "key_levels": "text",
  "reasoning": [
    "Explanation"
  ],
  "invalid_if": "text",
  "limitations": [
    "Explanation"
  ]
}}

Requirements:
- Confidence must be an integer from 0 to 100.
- Include 5 to 8 setup checks.
- Use PASS, FAIL or UNCLEAR for every check.
- Be conservative and honest.
- Return WAIT when evidence is insufficient.
"""

    try:
        h1_part = types.Part.from_bytes(
            data=h1_data,
            mime_type=h1_mime
        )

        m15_part = types.Part.from_bytes(
            data=m15_data,
            mime_type=m15_mime
        )

        response = client.models.generate_content(
            model=MODEL,
            contents=[
                prompt,
                "H1 CHART:",
                h1_part,
                "M15 CHART:",
                m15_part
            ],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json"
            )
        )

        result = parse_ai_json(response.text or "")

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
                detail="Gemini is temporarily busy. Please try again shortly."
            )

        raise HTTPException(
            status_code=502,
            detail=f"Chart analysis failed: {message[:250]}"
        )

    direction = str(
        result.get("direction", "WAIT")
    ).upper()

    if direction not in {"BUY", "SELL", "WAIT"}:
        direction = "WAIT"

    try:
        confidence = int(result.get("confidence", 0))
        confidence = max(0, min(100, confidence))
    except (TypeError, ValueError):
        confidence = 0

    pair_match = result.get("pair_match", "uncertain")

    # Never allow a trade signal if the two
    # screenshots are not confidently matched.
    if pair_match is not True:
        direction = "WAIT"
        confidence = min(confidence, 40)

    result["direction"] = direction
    result["confidence"] = confidence
    result["pair_match"] = pair_match

    result.setdefault(
        "symbol_detected_h1", "Not identified"
    )

    result.setdefault(
        "symbol_detected_m15", "Not identified"
    )

    result.setdefault(
        "h1_trend", "Not identified"
    )

    result.setdefault(
        "m15_structure", "Not identified"
    )

    result.setdefault(
        "liquidity", "Not identified"
    )

    result.setdefault(
        "smc_ict_assessment", "Not identified"
    )

    result.setdefault("setup_checks", [])
    result.setdefault("reasoning", [])
    result.setdefault("limitations", [])

    result.setdefault(
        "entry_zone",
        "Not reliably readable from screenshots"
    )

    result.setdefault(
        "stop_loss",
        "Not reliably readable from screenshots"
    )

    result.setdefault(
        "take_profit",
        "Not reliably readable from screenshots"
    )

    result.setdefault("risk_reward", "Not established")

    result.setdefault(
        "entry_trigger",
        "No confirmed entry trigger identified"
    )

    result.setdefault(
        "key_levels",
        "Not reliably readable from screenshots"
    )

    result.setdefault(
        "invalid_if",
        "Setup invalidation not established"
    )

    result["disclaimer"] = (
        "AI analysis can be wrong. Verify all chart levels "
        "and risk on MT4 before making a trading decision. "
        "This is not a guarantee of trading performance."
    )

    return result
