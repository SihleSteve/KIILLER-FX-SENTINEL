
import os
import json
import re
from pathlib import Path
from typing import Any, Optional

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
        "analysis_mode": "Multi-asset H1 trend + M15 confirmation + guarded trade planning",
        "supported_markets": [
            "Forex",
            "Metals",
            "Indices",
            "Commodities",
            "Energy",
            "Cryptocurrencies",
            "Broker-supported CFDs"
        ]
    }


def parse_ai_json(raw: str) -> dict[str, Any]:
    value = (raw or "").strip()
    value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*```$", "", value)

    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start = value.find("{")
        end = value.rfind("}")

        if start < 0 or end <= start:
            raise ValueError("AI did not return a valid JSON object.")

        parsed = json.loads(value[start:end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("AI response was not a JSON object.")

    return parsed


def clean_text(value: Any, fallback: str = "Not identified") -> str:
    if value is None:
        return fallback

    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)

    text = str(value).strip()
    return text if text else fallback


def find_check(
    checks: list,
    keywords: tuple,
    fallback_name: str
) -> dict:
    for item in checks:
        if not isinstance(item, dict):
            continue

        name = str(
            item.get("check")
            or item.get("name")
            or ""
        ).lower()

        if all(word in name for word in keywords):
            status = str(item.get("status", "UNCLEAR")).upper()

            if status not in {"PASS", "FAIL", "UNCLEAR"}:
                status = "UNCLEAR"

            return {
                "check": fallback_name,
                "status": status,
                "note": clean_text(
                    item.get("note") or item.get("detail"),
                    "No explanation supplied."
                )
            }

    return {
        "check": fallback_name,
        "status": "UNCLEAR",
        "note": "The AI did not provide enough information to verify this condition."
    }


def extract_price(value: Any) -> Optional[float]:
    """
    Extract one price or the midpoint of a clearly stated price range.
    This is not a pip or monetary-risk calculator.
    """
    if value is None:
        return None

    text = str(value).strip()

    if not text:
        return None

    if re.search(
        r"not available|not reliably|unclear|unknown|not established",
        text,
        re.IGNORECASE
    ):
        return None

    matches = re.findall(
        r"(?<![A-Za-z])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?",
        text
    )

    if not matches:
        return None

    try:
        numbers = [float(item.replace(",", "")) for item in matches[:2]]
    except ValueError:
        return None

    if len(numbers) >= 2:
        # A two-price zone is represented by its midpoint.
        return (numbers[0] + numbers[1]) / 2

    return numbers[0]


def calculate_rr(
    direction: str,
    entry: float,
    stop: float,
    target: float
) -> Optional[float]:
    if direction == "BUY":
        risk = entry - stop
        reward = target - entry
    elif direction == "SELL":
        risk = stop - entry
        reward = entry - target
    else:
        return None

    if risk <= 0 or reward <= 0:
        return None

    return reward / risk


def score_checks(checks: list) -> int:
    """
    Evidence score weights:
    H1 direction: 20
    M15 structure: 25
    Liquidity: 10
    OB/FVG: 10
    Entry confirmation: 35

    PASS receives full weight.
    UNCLEAR receives partial weight.
    FAIL receives zero.
    """
    weights = {
        "H1 direction": 20,
        "M15 BOS/CHOCH": 25,
        "Liquidity sweep": 10,
        "Order block / FVG": 10,
        "Entry confirmation": 35
    }

    partial = {
        "PASS": 1.0,
        "UNCLEAR": 0.4,
        "FAIL": 0.0
    }

    total = 0

    for check in checks:
        name = check["check"]
        status = check["status"]

        total += weights.get(name, 0) * partial.get(status, 0)

    return max(0, min(100, round(total)))


def normalise_result(result: dict) -> dict:
    raw_checks = result.get("setup_checks", [])

    if not isinstance(raw_checks, list):
        raw_checks = []

    checks = [
        find_check(raw_checks, ("h1",), "H1 direction"),
        find_check(raw_checks, ("m15",), "M15 BOS/CHOCH"),
        find_check(raw_checks, ("liquidity",), "Liquidity sweep"),
        find_check(raw_checks, ("order",), "Order block / FVG"),
        find_check(raw_checks, ("entry",), "Entry confirmation")
    ]

    # A missing or unclear confirmation is never treated as a pass.
    pair_match = result.get("pair_match") is True

    h1_pass = checks[0]["status"] == "PASS"
    m15_pass = checks[1]["status"] == "PASS"
    entry_pass = checks[4]["status"] == "PASS"

    direction = str(result.get("direction", "WAIT")).upper()

    if direction not in {"BUY", "SELL", "WAIT"}:
        direction = "WAIT"

    entry_text = clean_text(
        result.get("entry_zone"),
        "Not available"
    )
    stop_text = clean_text(
        result.get("stop_loss"),
        "Not available"
    )
    target_text = clean_text(
        result.get("take_profit"),
        "Not available"
    )

    entry_price = extract_price(entry_text)
    stop_price = extract_price(stop_text)
    target_price = extract_price(target_text)

    rr = None

    confirmed_conditions = (
        pair_match
        and h1_pass
        and m15_pass
        and entry_pass
    )

    if direction in {"BUY", "SELL"} and confirmed_conditions:
        if (
            entry_price is not None
            and stop_price is not None
            and target_price is not None
        ):
            rr = calculate_rr(
                direction,
                entry_price,
                stop_price,
                target_price
            )

    valid_trade_plan = rr is not None and rr > 0

    if not pair_match:
        direction = "WAIT"
        checks.append({
            "check": "Instrument match",
            "status": "FAIL",
            "note": "Both screenshots must be positively matched before a trade signal is allowed."
        })

    elif not confirmed_conditions:
        direction = "WAIT"

    elif not valid_trade_plan:
        direction = "WAIT"

    # Do not release a BUY or SELL based on an incomplete trade plan.
    if direction == "WAIT":
        entry_text = "Not available - no fully confirmed trade setup"
        stop_text = "Not available - no fully confirmed trade setup"
        target_text = "Not available - no fully confirmed trade setup"
        rr_text = "Not established - no confirmed trade plan"

    else:
        rr_text = f"1:{rr:.2f}"

    confidence = score_checks(checks)

    # A WAIT signal cannot display a high entry-readiness score.
    if direction == "WAIT":
        confidence = min(confidence, 59)

    if not pair_match:
        confidence = min(confidence, 20)

    if direction in {"BUY", "SELL"}:
        confidence = max(confidence, 60)

    result["direction"] = direction
    result["confidence"] = confidence
    result["pair_match"] = pair_match

    result["setup_checks"] = checks
    result["entry_zone"] = entry_text
    result["stop_loss"] = stop_text
    result["take_profit"] = target_text
    result["risk_reward"] = rr_text

    result["h1_trend"] = clean_text(result.get("h1_trend"))
    result["m15_structure"] = clean_text(result.get("m15_structure"))
    result["liquidity"] = clean_text(result.get("liquidity"))
    result["smc_ict_assessment"] = clean_text(
        result.get("smc_ict_assessment")
    )
    result["entry_trigger"] = clean_text(
        result.get("entry_trigger"),
        "Wait for a clear M15 entry confirmation."
    )
    result["key_levels"] = clean_text(result.get("key_levels"))
    result["invalid_if"] = clean_text(result.get("invalid_if"))

    if not isinstance(result.get("reasoning"), list):
        result["reasoning"] = [clean_text(result.get("reasoning"))]

    if not isinstance(result.get("limitations"), list):
        result["limitations"] = [clean_text(result.get("limitations"))]

    result["disclaimer"] = (
        "FX Sentinel provides AI-assisted visual analysis, not guaranteed "
        "trading signals. Verify all prices, contract specifications, "
        "spread, execution conditions and risk independently. "
        "The evidence score is not a win probability."
    )

    return result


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

    symbol = (symbol or "Unknown").strip()[:60]

    if (
        h1_image.content_type not in ALLOWED_TYPES
        or m15_image.content_type not in ALLOWED_TYPES
    ):
        raise HTTPException(
            status_code=400,
            detail="Upload both screenshots as JPG, PNG or WEBP."
        )

    h1_bytes = await h1_image.read()
    m15_bytes = await m15_image.read()

    if not h1_bytes or not m15_bytes:
        raise HTTPException(
            status_code=400,
            detail="Both H1 and M15 screenshots are required."
        )

    if (
        len(h1_bytes) > MAX_IMAGE_BYTES
        or len(m15_bytes) > MAX_IMAGE_BYTES
    ):
        raise HTTPException(
            status_code=413,
            detail="Each screenshot must be 12 MB or smaller."
        )

    prompt = f"""
You are FX SENTINEL AI, a cautious multi-asset chart analyst.

USER SELECTED SYMBOL:
{symbol}

CHARTS:
Image 1 is H1, used for higher-timeframe direction.
Image 2 is M15, used for entry structure and confirmation.

SUPPORTED INSTRUMENTS:
- Forex currency pairs and crosses.
- Metals such as Gold, Silver, Platinum and Palladium.
- Indices such as NAS100, US30, SPX500, GER40, UK100 and JP225.
- Commodities and energy such as Oil, Brent and Natural Gas.
- Cryptocurrencies and other broker-supported CFDs.

Do not assume all instruments use Forex pips.
Broker suffixes such as .stp, .m, .cash or .pro may be present.
Compare the underlying instrument, not just the suffix.

IDENTIFICATION:
Read the symbol shown on each chart.
If the instruments do not match, pair_match=false.
If either symbol cannot be identified confidently, pair_match=false.
Never use the user's typed symbol as proof that both screenshots match.

PRICE READING:
Read visible prices from the chart scale and labels.
Respect the instrument's displayed decimal precision.
Do not invent exact prices, candles, indicators or levels.
Do not assume a universal pip size, point size, tick size,
contract size or monetary value.
Do not calculate account-currency risk without broker specifications.

H1 ANALYSIS:
- Identify bullish, bearish or ranging swing structure.
- Review higher highs, higher lows, lower highs and lower lows.
- Assess BOS and CHOCH only where visible.
- Identify major support and resistance.
- Describe the current trend or retracement.

M15 ANALYSIS:
- Identify the current execution structure.
- Assess BOS and CHOCH.
- Look for displacement and rejection.
- Assess liquidity sweeps.
- Assess order blocks and fair value gaps.
- Check whether a zone was revisited and rejected.
- Identify whether price is trending or consolidating.

SIGNAL REQUIREMENTS:
BUY requires:
1. Confirmed matching instruments.
2. H1 bullish context.
3. M15 bullish structure confirmation.
4. A visible bullish entry trigger.
5. A defensible entry, stop and target from visible structure.

SELL requires:
1. Confirmed matching instruments.
2. H1 bearish context.
3. M15 bearish structure confirmation.
4. A visible bearish entry trigger.
5. A defensible entry, stop and target from visible structure.

Otherwise return WAIT.

A liquidity sweep alone is not an entry signal.
A strong H1 trend alone is not an entry signal.
A possible OB or FVG alone is not an entry signal.
Do not label an unconfirmed setup as a confirmed trade.

TRADE PLANNING:
Only propose price levels for a confirmed setup.
For BUY, the stop must be below entry and target above entry.
For SELL, the stop must be above entry and target below entry.
Use visible structural invalidation, not an arbitrary fixed pip distance.
If a price cannot be read or responsibly derived, do not invent it.
If a zone has two boundaries, provide both prices clearly.
Do not calculate monetary risk or lot size without broker specifications.
The server will validate the price ordering and calculate the price-based
risk/reward ratio.

EVIDENCE CHECKLIST:
Use exactly these five check names:
- H1 direction
- M15 BOS/CHOCH
- Liquidity sweep
- Order block / FVG
- Entry confirmation

Each status must be PASS, FAIL or UNCLEAR.
PASS means visible evidence supports the condition.
FAIL means visible evidence contradicts or does not satisfy it.
UNCLEAR means the screenshot does not allow a confident decision.

Do not mark entry confirmation PASS unless a visible M15 trigger exists.
Do not mark M15 BOS/CHOCH PASS unless the structural shift is visible.
Do not mark H1 direction PASS if the H1 trend is unclear or ranging.

The evidence score is not win probability.
Do not inflate the score because H1 trend is strong.
The server calculates the final score from the checklist.
Your own confidence number will not be used.

Return ONLY valid JSON with these keys:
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
   {{"check":"H1 direction","status":"PASS","note":"text"}},
   {{"check":"M15 BOS/CHOCH","status":"PASS","note":"text"}},
   {{"check":"Liquidity sweep","status":"UNCLEAR","note":"text"}},
   {{"check":"Order block / FVG","status":"UNCLEAR","note":"text"}},
   {{"check":"Entry confirmation","status":"FAIL","note":"text"}}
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

Use the actual checklist statuses for the chart.
Use BUY, SELL or WAIT.
Use true or false for pair_match.
Use a number from 0 to 100 for confidence.
If the setup is not confirmed, use WAIT and state that trade levels
are unavailable because no confirmed entry exists.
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
                "IMAGE 1 - H1 chart:",
                h1_part,
                "IMAGE 2 - M15 chart:",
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
                detail="Gemini is temporarily busy. Please wait and try again."
            )

        raise HTTPException(
            status_code=502,
            detail=f"Chart analysis failed: {message[:300]}"
        )

    return normalise_result(result)
