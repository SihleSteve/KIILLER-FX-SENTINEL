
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
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

MAX_IMAGE_BYTES = 12 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}

app = FastAPI(title="FX Sentinel AI Personal Scanner")
client = genai.Client(api_key=API_KEY) if API_KEY else None

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def home():
    page = STATIC_DIR / "index.html"
    if not page.exists():
        raise HTTPException(status_code=500, detail="static/index.html is missing")
    return FileResponse(page)


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "ai_configured": client is not None,
        "model": MODEL,
        "analysis_mode": "Multi-asset H1 trend + M15 SMC/ICT review",
        "supported_markets": [
            "Forex",
            "Metals",
            "Indices",
            "Commodities",
            "Energy",
            "Cryptocurrencies",
            "Other broker-supported instruments"
        ]
    }


def parse_ai_json(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("AI returned no valid JSON object")
        data = json.loads(text[start:end + 1])

    if not isinstance(data, dict):
        raise ValueError("AI response was not a JSON object")

    return data


@app.post("/api/analyze")
async def analyze(
    h1_image: UploadFile = File(...),
    m15_image: UploadFile = File(...),
    symbol: str = Form("Unknown"),
):
    if client is None:
        raise HTTPException(
            status_code=503,
            detail="AI is not configured. Check GEMINI_API_KEY in Render Environment.",
        )

    symbol = (symbol or "Unknown").strip()[:60]

    if h1_image.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="H1 chart must be JPG, PNG or WEBP."
        )

    if m15_image.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="M15 chart must be JPG, PNG or WEBP."
        )

    h1_bytes = await h1_image.read()
    m15_bytes = await m15_image.read()

    if not h1_bytes or not m15_bytes:
        raise HTTPException(
            status_code=400,
            detail="Both H1 and M15 screenshots are required."
        )

    if len(h1_bytes) > MAX_IMAGE_BYTES or len(m15_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Each screenshot must be 12 MB or smaller."
        )

    prompt = f"""
You are FX SENTINEL AI, a cautious multi-asset technical chart analyst.

IMPORTANT: You are NOT limited to Forex currency pairs.

You must be able to analyse any clearly identifiable instrument shown
in the uploaded trading charts, including:

1. FOREX:
   EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, USDCHF,
   NZDUSD, EURJPY, GBPJPY and other currency pairs.

2. METALS:
   XAUUSD (Gold), XAGUSD (Silver), platinum, palladium
   and other broker-supported metals.

3. INDICES:
   NAS100, US100, NASDAQ, US30, DJ30, SPX500,
   US500, GER40, DAX40, UK100, JP225 and other indices.

4. COMMODITIES AND ENERGY:
   USOIL, UKOIL, WTI, Brent, natural gas and other
   broker-supported commodity instruments.

5. CRYPTOCURRENCIES:
   BTCUSD, ETHUSD and other visible crypto instruments.

6. OTHER BROKER-SUPPORTED CFDs and instruments.

Do not reject a chart simply because it is not Forex.

CHART INPUTS:
- Image 1: H1 chart for higher-timeframe direction and context.
- Image 2: M15 chart for entry structure and confirmation.
- User-entered instrument: {symbol}

INSTRUMENT IDENTIFICATION:
- Read the symbol shown on both chart screenshots.
- Identify the instrument category: Forex, Metal, Index,
  Commodity, Energy, Cryptocurrency or Other.
- Broker suffixes may exist, for example EURUSDm, XAUUSD.a,
  NAS100.cash or US30.pro.
- Do not assume two symbols differ only because of a broker suffix.
- Compare the underlying instrument carefully.
- If the charts clearly show different instruments, pair_match=false.
- If the instrument cannot be identified reliably on both charts,
  pair_match=false and direction=WAIT.
- If the visible instrument conflicts with the user's selected symbol,
  explain the conflict and use WAIT.

PRICE AND INSTRUMENT PRECISION:
Different markets use different price formats and contract specifications.

- Forex may display 2, 3, 4 or 5 decimal places.
- JPY pairs commonly use different decimal precision from other pairs.
- Gold and silver may use different decimal formats across brokers.
- Indices may display whole numbers or decimal points.
- Oil, crypto and CFDs may use different tick sizes and quote formats.

NEVER assume every instrument uses Forex pips.
NEVER apply a universal pip size, point size or tick size.
NEVER assume a standard contract size or lot value.
Do not calculate monetary risk without the broker's contract
specification, tick value, tick size and position size.

Read prices from the chart scale and visible labels.
Preserve the displayed decimal precision.
If a price is unclear, say it is not reliably readable.
Do not manufacture precision.

TECHNICAL ANALYSIS:

A. H1 HIGHER-TIMEFRAME ANALYSIS
- Identify swing highs and swing lows.
- Determine bullish, bearish or ranging structure.
- Review BOS and CHOCH where visibly supported.
- Identify major support and resistance.
- Assess premium and discount only when the relevant range is visible.
- Identify possible trend exhaustion or retracement.

B. M15 ENTRY ANALYSIS
- Identify current structure and recent displacement.
- Check bullish or bearish BOS and CHOCH.
- Identify possible liquidity sweeps.
- Assess order blocks (OB) and fair value gaps (FVG).
- Check whether price mitigated a zone.
- Look for rejection, displacement and retest confirmation.
- Identify whether price is consolidating or trending.

C. LIQUIDITY
- Assess buy-side and sell-side liquidity.
- Identify equal highs and equal lows only when visible.
- Distinguish a genuine visible sweep from an ordinary price movement.
- Do not claim a sweep occurred without chart evidence.

D. MULTI-TIMEFRAME AGREEMENT
- H1 provides directional context.
- M15 provides entry confirmation.
- A bullish M15 retracement inside a bearish H1 trend
  is not automatically a BUY.
- A bearish M15 retracement inside a bullish H1 trend
  is not automatically a SELL.
- Explain conflicts between the timeframes.

STRICT SIGNAL RULES:

BUY:
Only return BUY when H1 bullish context and a coherent,
visible M15 bullish setup are present with entry confirmation.

SELL:
Only return SELL when H1 bearish context and a coherent,
visible M15 bearish setup are present with entry confirmation.

WAIT:
Return WAIT when:
- H1 and M15 conflict without a valid setup.
- Price is consolidating without confirmation.
- A liquidity sweep has not produced a clear reaction.
- BOS or CHOCH is unclear.
- The entry trigger has not happened.
- The screenshots are unclear or do not match.
- The setup is too risky or incomplete.

Never create a trade just to avoid returning WAIT.

TRADE PLANNING:
Only provide an entry zone when a valid setup is confirmed
and the relevant price levels can be read or responsibly derived
from visible chart structure.

For a BUY:
- Stop loss should be beyond the relevant invalidation structure.
- Take profit should target a visible liquidity or structure level.

For a SELL:
- Stop loss should be beyond the relevant invalidation structure.
- Take profit should target a visible liquidity or structure level.

Do not use a fixed Forex pip distance for metals, indices,
commodities, crypto or other instruments.

Do not invent entry, SL, TP or risk/reward.
If the chart does not provide enough evidence, return:
"Not reliably readable from screenshots"

If no confirmed setup exists, make it clear that the proposed
trade levels are not available because there is no valid entry.

EVIDENCE SCORE:
- Confidence is an evidence-quality score from 0 to 100.
- It is NOT the probability of winning a trade.
- Do not give a high score simply because the trend is obvious.
- Reduce the score when price levels, structure or confirmation
  are unclear.

FINAL SAFETY:
- Do not invent live market prices.
- Do not claim to see future candles.
- Do not invent news, spread, volume or broker conditions.
- Do not claim a setup is guaranteed or profitable.
- Static screenshots cannot replace live-market verification.
- Mention important limitations.

Return ONLY valid JSON with these exact keys and compatible types:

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
   {{"check":"H1 direction","status":"PASS, FAIL, or UNCLEAR","note":"text"}},
   {{"check":"M15 BOS/CHOCH","status":"PASS, FAIL, or UNCLEAR","note":"text"}},
   {{"check":"Liquidity sweep","status":"PASS, FAIL, or UNCLEAR","note":"text"}},
   {{"check":"Order block / FVG","status":"PASS, FAIL, or UNCLEAR","note":"text"}},
   {{"check":"Entry confirmation","status":"PASS, FAIL, or UNCLEAR","note":"text"}}
 ],
 "entry_zone": "text",
 "stop_loss": "text",
 "take_profit": "text",
 "risk_reward": "text",
 "entry_trigger": "text",
 "key_levels": "text",
 "reasoning": ["short point"],
 "invalid_if": "text",
 "limitations": ["short point"]
}}

Requirements:
- confidence must be an integer from 0 to 100.
- pair_match must be a true or false boolean.
- Include 5 to 8 setup_checks.
- Use clear language and identify the instrument category
  in the analysis text.
- Keep all prices in the precision displayed by the chart.
"""

    try:
        h1_part = types.Part.from_bytes(
            data=h1_bytes,
            mime_type=h1_image.content_type
        )
        m15_part = types.Part.from_bytes(
            data=m15_bytes,
            mime_type=m15_image.content_type
        )

        response = client.models.generate_content(
            model=MODEL,
            contents=[
                prompt,
                "IMAGE 1 — H1 HIGHER-TIMEFRAME CHART:",
                h1_part,
                "IMAGE 2 — M15 ENTRY-TIMEFRAME CHART:",
                m15_part,
            ],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )

        result = parse_ai_json(response.text or "")

    except Exception as exc:
        message = str(exc)
        upper_message = message.upper()

        if (
            "503" in message
            or "UNAVAILABLE" in upper_message
            or "HIGH DEMAND" in upper_message
        ):
            raise HTTPException(
                status_code=503,
                detail="Gemini is temporarily busy. Please wait and try again.",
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

    # Never allow a trade if the two chart instruments
    # have not been positively matched.
    pair_match = result.get("pair_match") is True

    if not pair_match:
        direction = "WAIT"
        confidence = min(confidence, 30)
        result["entry_zone"] = "Not available - instrument match not confirmed"
        result["stop_loss"] = "Not available"
        result["take_profit"] = "Not available"
        result["risk_reward"] = "Not established"

    result["direction"] = direction
    result["confidence"] = confidence
    result["pair_match"] = pair_match
    result["symbol_selected"] = symbol
    result["timeframes_selected"] = ["H1", "M15"]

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
        "No confirmed trigger identified"
    )

    result["disclaimer"] = (
        "AI chart analysis can be wrong. Verify the instrument, "
        "price levels, contract specifications and risk on your "
        "trading platform before making any trading decision."
    )

    return result
