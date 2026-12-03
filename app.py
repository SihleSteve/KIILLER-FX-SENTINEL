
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

app = FastAPI(title="FX Sentinel AI SMC Scalper")
client = genai.Client(api_key=API_KEY) if API_KEY else None

if STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.get("/")
async def home():
    page = STATIC / "index.html"
    if not page.exists():
        raise HTTPException(status_code=500, detail="static/index.html is missing")
    return FileResponse(page)


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "ai_configured": client is not None,
        "model": MODEL,
        "analysis_mode": "M15 context + M5 SMC scalping"
    }


def parse_json_response(raw: str) -> dict[str, Any]:
    value = (raw or "").strip()
    value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*```$", "", value)

    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start, end = value.find("{"), value.rfind("}")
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

    allowed_types = {"image/jpeg", "image/png", "image/webp"}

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
You are FX SENTINEL AI, an SMC scalping chart-analysis assistant.

You receive TWO screenshots of the SAME intended instrument:

1. M15 = market context and structure.
2. M5 = scalping entry confirmation.

User-entered instrument: {symbol or "Unknown"}.

IMPORTANT:
- Read chart labels when visible.
- If labels clearly show different instruments, set pair_match=false
  and direction=WAIT.
- If labels are unreadable, set pair_match="uncertain".
  Do NOT automatically force WAIT only because a label is unreadable.
  Analyse the visible structure, but clearly warn that the user must
  verify both screenshots show the same instrument.
- Never invent prices, candles, levels or chart evidence.
- If a chart is blurry or incomplete, say so.

ANALYSE THESE SMC CONCEPTS:

1. ORDER BLOCK (OB)
- Identify possible bullish and bearish order blocks.
- Describe the zone using visible prices if readable.
- State whether fresh, mitigated, tested or invalidated.
- Do not call every opposite-colour candle an order block.
- Prefer a zone associated with a meaningful displacement.

2. FAIR VALUE GAP (FVG)
- Identify bullish and bearish three-candle imbalances.
- State whether the gap is fresh, partially filled or filled.
- Identify a possible retest only when visible.

3. CHOCH
- Identify a meaningful change of character.
- Require a break of a relevant swing level.
- A wick touching a level alone is not confirmation.

4. BOS
- Identify meaningful continuation breaks.
- Distinguish BOS from CHOCH.

5. SUPPLY AND DEMAND
- Identify visible supply and demand zones.
- Explain whether price has reacted to the zone.
- Mention whether the zone appears fresh or repeatedly tested.

6. LIQUIDITY
- Look for equal highs, equal lows, previous swing highs/lows,
  buy-side liquidity and sell-side liquidity.
- Identify possible sweeps and whether price reclaimed the level.

SCALPING SIGNAL LOGIC:

BUY:
- Prefer bullish M15 structure or a credible reversal developing.
- Look for M5 bullish CHOCH or BOS, a reaction at demand,
  bullish OB or bullish FVG, and a sensible invalidation level.
- A developing reversal may qualify before a full M15 trend change
  if M5 evidence is strong and clearly explained.

SELL:
- Prefer bearish M15 structure or a credible reversal developing.
- Look for M5 bearish CHOCH or BOS, a reaction at supply,
  bearish OB or bearish FVG, and a sensible invalidation level.
- A developing reversal may qualify before a full M15 trend change
  if M5 evidence is strong and clearly explained.

WAIT:
- Use WAIT when evidence is genuinely weak, conflicting, late,
  unreadable or has no logical invalidation level.
- Do not use WAIT merely because every SMC concept is not present.
- A valid setup does not need OB, FVG, CHOCH, BOS and a sweep
  all at the same time.
- A zone by itself is not an entry trigger.

ENTRY AND RISK:
- Give an entry zone only when reasonably supported.
- Give a stop loss beyond a logical invalidation point.
- Give a target at a visible opposing liquidity pool or structure.
- Do not invent exact prices from unreadable screenshots.
- Do not claim a setup is guaranteed or backtested.
- Confidence is an evidence score, NOT win probability.
- Do not calculate or promise a guaranteed profit.

Return ONLY valid JSON with this structure:

{{
  "direction": "BUY, SELL, or WAIT",
  "confidence": 0,
  "pair_match": true,
  "symbol_detected_m15": "text",
  "symbol_detected_m5": "text",
  "m15_trend": "text",
  "m15_structure": "text",
  "m5_structure": "text",
  "order_block": "text",
  "fair_value_gap": "text",
  "choch": "text",
  "bos": "text",
  "supply_demand": "text",
  "liquidity": "text",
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

Confidence must be an integer from 0 to 100.
Include 5 to 8 setup_checks.
Use concise, specific explanations.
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

        if "503" in message or "UNAVAILABLE" in upper or "HIGH DEMAND" in upper:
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
        confidence = max(0, min(100, int(result.get("confidence", 0))))
    except (TypeError, ValueError):
        confidence = 0

    pair_match = result.get("pair_match", "uncertain")

    # A confirmed instrument mismatch blocks a signal.
    # An unreadable label alone does not automatically block it.
    if pair_match is False:
        direction = "WAIT"

    result["direction"] = direction
    result["confidence"] = confidence
    result["pair_match"] = pair_match

    text_fields = [
        "m15_trend",
        "m15_structure",
        "m5_structure",
        "order_block",
        "fair_value_gap",
        "choch",
        "bos",
        "supply_demand",
        "liquidity",
        "entry_zone",
        "stop_loss",
        "take_profit",
        "risk_reward",
        "entry_trigger",
        "key_levels",
        "invalid_if"
    ]

    for field in text_fields:
        result.setdefault(field, "Not clearly identified from screenshots.")

    result.setdefault("setup_checks", [])
    result.setdefault("reasoning", [])
    result.setdefault("limitations", [])

    result["disclaimer"] = (
        "AI chart analysis can be wrong. Verify the instrument, "
        "entry, stop loss and risk independently. Evidence score "
        "is not win probability. This is analysis, not a guarantee."
    )

    return result


# Risk-budget preview only.
# This endpoint does not calculate broker lot sizes or place trades.

@app.post("/api/risk/preview")
async def risk_preview(payload: dict = Body(...)):
    try:
        equity = float(payload.get("equity", 0))
        risk_percent = float(payload.get("risk_percent", 0.75))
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
        "currency": str(payload.get("currency", "account currency"))[:12],
        "note": (
            "Risk budget only. Not a lot-size calculation or an order. "
            "Actual loss can differ due to slippage, gaps and fees."
        )
    }
