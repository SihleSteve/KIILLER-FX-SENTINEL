from pathlib import Path
import re, zipfile, py_compile

base = Path("/mnt/data/fx_sentinel_smc")
app_path = base / "app.py"
html_path = base / "index.html"
app = app_path.read_text()
html = html_path.read_text()

# Convert the two chart inputs to a scalping workflow: M15 context + M5 trigger.
app = app.replace(
'''async def analyze(
    h1_image: UploadFile = File(...),
    m15_image: UploadFile = File(...),
    symbol: str = Form("Unknown")
):''',
'''async def analyze(
    m15_image: UploadFile = File(...),
    m5_image: UploadFile = File(...),
    symbol: str = Form("Unknown")
):'''
)
app = app.replace(
'''if h1_image.content_type not in allowed_types or m15_image.content_type not in allowed_types:''',
'''if m15_image.content_type not in allowed_types or m5_image.content_type not in allowed_types:'''
)
app = app.replace(
'''h1_data = await h1_image.read()
    m15_data = await m15_image.read()''',
'''m15_data = await m15_image.read()
    m5_data = await m5_image.read()'''
)
app = app.replace(
'''if not h1_data or not m15_data:
        raise HTTPException(status_code=400, detail="Both H1 and M15 screenshots are required.")
    if len(h1_data) > max_bytes or len(m15_data) > max_bytes:''',
'''if not m15_data or not m5_data:
        raise HTTPException(status_code=400, detail="Both M15 and M5 screenshots are required.")
    if len(m15_data) > max_bytes or len(m5_data) > max_bytes:'''
)

start = app.index('    prompt = f"""')
end = app.index('\\n"""', start) + 4
new_prompt = '''    prompt = f"""
You are FX SENTINEL AI, a cautious Smart Money Concepts (SMC) scalping chart analyst.

You receive TWO screenshots of the SAME instrument:
- Screenshot 1: M15, used for market context, swing structure, supply/demand and directional bias.
- Screenshot 2: M5, used for the scalping entry trigger.

User-entered broker symbol: {symbol or "Unknown"}.

FIRST verify the visible symbol labels. If they clearly differ, set pair_match=false and direction=WAIT.
If either symbol cannot be read confidently, set pair_match="uncertain" and direction=WAIT.
Do not assume a match from the typed symbol.

Analyze ONLY visible evidence. Never invent prices, candles, zones, indicators or levels.
Identify and explain:
1. Order Blocks (OB): last opposing candle before a clear displacement/BOS; distinguish fresh, mitigated and invalidated zones.
2. Fair Value Gaps (FVG): three-candle imbalance only when visibly supported; state bullish/bearish, fresh/partially filled/filled where readable.
3. CHOCH: a break of a meaningful prior swing that may indicate a directional shift. Do not call a wick-only touch a confirmed break.
4. Supply and Demand: clear reaction zones with displacement; avoid drawing arbitrary rectangles.
5. Liquidity: equal highs/lows, recent swing highs/lows and possible sweep/reclaim.
6. M5 entry trigger: require a visible rejection, displacement, BOS/CHOCH or other clear confirmation at/near a valid zone.

SCALPING SIGNAL RULES:
- Use M15 to establish context and M5 to confirm the entry.
- BUY only when M15 context is bullish or a clearly confirmed bullish reversal is present AND M5 confirms bullish structure/trigger at a demand, bullish OB or bullish FVG.
- SELL only when M15 context is bearish or a clearly confirmed bearish reversal is present AND M5 confirms bearish structure/trigger at a supply, bearish OB or bearish FVG.
- If the setup is late, price is far from the zone, the stop cannot be placed logically, the screenshots are unclear, or evidence conflicts, return WAIT.
- Do not force a signal. A zone alone is not an entry signal.
- Do not claim the signal is profitable or backtested.
- Entry, stop and target must be based on visible price levels. If not readable, say "Not reliably readable from screenshots".
- Give a concise invalidation condition and a suggested minimum reward-to-risk only when levels support it.
- Evidence score is NOT probability of profit.

Return ONLY valid JSON with these keys:
{{
  "direction": "BUY, SELL, or WAIT",
  "confidence": 0,
  "pair_match": true,
  "symbol_detected_m15": "text",
  "symbol_detected_m5": "text",
  "m15_bias": "text",
  "m15_structure": "text",
  "m5_structure": "text",
  "order_block": "text",
  "fvg": "text",
  "choch": "text",
  "supply_demand": "text",
  "liquidity_sweep": "text",
  "entry_zone": "text",
  "stop_loss": "text",
  "take_profit": "text",
  "risk_reward": "text",
  "entry_trigger": "text",
  "setup_checks": [{{"check": "text", "status": "PASS, FAIL, or UNCLEAR", "note": "text"}}],
  "reasoning": ["short point"],
  "invalid_if": "text",
  "limitations": ["short point"]
}}

confidence must be an integer from 0 to 100. Include 6 to 9 setup_checks.
"""'''
app = app[:start] + new_prompt + app[end:]

app = app.replace(
'''h1_part = types.Part.from_bytes(data=h1_data, mime_type=h1_image.content_type)
        m15_part = types.Part.from_bytes(data=m15_data, mime_type=m15_image.content_type)''',
'''m15_part = types.Part.from_bytes(data=m15_data, mime_type=m15_image.content_type)
        m5_part = types.Part.from_bytes(data=m5_data, mime_type=m5_image.content_type)'''
)
app = app.replace(
'''                "H1 chart screenshot:",
                h1_part,
                "M15 chart screenshot:",
                m15_part''',
'''                "M15 chart screenshot:",
                m15_part,
                "M5 chart screenshot:",
                m5_part'''
)
app = app.replace(
'''        "analysis_mode": "H1 trend + M15 SMC/ICT review"''',
'''        "analysis_mode": "M15 SMC context + M5 scalping trigger",
        "broker": "RCG Markets connection not enabled",
        "execution": "analysis_only"'''
)
app = app.replace(
'''    result.setdefault("setup_checks", [])''',
'''    result.setdefault("setup_checks", [])
    result.setdefault("order_block", "Not clearly identified")
    result.setdefault("fvg", "Not clearly identified")
    result.setdefault("choch", "Not clearly identified")
    result.setdefault("supply_demand", "Not clearly identified")
    result.setdefault("liquidity_sweep", "Not clearly identified")
    result.setdefault("m15_bias", "Not identified")
    result.setdefault("m15_structure", "Not identified")
    result.setdefault("m5_structure", "Not identified")'''
)
app = app.replace(
'''        "AI chart analysis can be wrong. Verify the instrument, levels and risk on MT4. "
        "This is not a guarantee or a substitute for your own trading decisions."''',
'''        "SMC scalping analysis only. This scanner does not connect to RCG Markets or place orders. "
        "Verify the instrument, zones and levels manually. AI analysis can be wrong; no profit is guaranteed."'''
)

# Update front-end labels, upload instructions, request field names and result display.
html = html.replace("PERSONAL CHART SCANNER", "SMC SCALPING SIGNAL SCANNER")
html = html.replace("Upload H1 and M15 screenshots of the SAME trading instrument.",
                    "Upload M15 context and M5 entry screenshots of the SAME trading instrument.")
html = html.replace("01 / Higher-timeframe chart — H1", "01 / Market context chart — M15")
html = html.replace("Tap to upload H1 screenshot", "Tap to upload M15 screenshot")
html = html.replace("02 / Entry chart — M15", "02 / Scalping entry chart — M5")
html = html.replace("Tap to upload M15 screenshot", "Tap to upload M5 screenshot", 1) if False else html
# The first occurrence is the newly changed M15 prompt; target the second original label explicitly.
html = html.replace('id="m15Text">Tap to upload M15 screenshot', 'id="m15Text">Tap to upload M5 screenshot')
html = html.replace("Use the same symbol as the H1 chart", "Use the same symbol as the M15 chart")
html = html.replace("ANALYSE H1 + M15", "ANALYSE M15 + M5")
html = html.replace('fd.append("h1_image",h1File);fd.append("m15_image",m15File);',
                    'fd.append("m15_image",h1File);fd.append("m5_image",m15File);')
html = html.replace('H1: ${d.symbol_detected_h1||"Unclear"} · M15: ${d.symbol_detected_m15||"Unclear"}',
                    'M15: ${d.symbol_detected_m15||"Unclear"} · M5: ${d.symbol_detected_m5||"Unclear"}')
html = html.replace('H1+M15', 'M15+M5')
html = html.replace('H1 trend', 'M15 bias')
html = html.replace('M15 market structure', 'M5 market structure')
html = html.replace('setText("h1Trend",d.h1_trend);setText("m15Structure",d.m15_structure);',
                    'setText("h1Trend",d.m15_bias);setText("m15Structure",d.m5_structure);')
# Add dedicated SMC concept panels to the result card.
needle = '<h2>Liquidity</h2><p id="liquidity" class="muted"></p>'
replacement = '''<h2>Order Block (OB)</h2><p id="orderBlock" class="muted"></p>
<h2>Fair Value Gap (FVG)</h2><p id="fvg" class="muted"></p>
<h2>Change of Character (CHOCH)</h2><p id="choch" class="muted"></p>
<h2>Supply and Demand</h2><p id="supplyDemand" class="muted"></p>
<h2>Liquidity sweep</h2><p id="liquidity" class="muted"></p>'''
html = html.replace(needle, replacement)
html = html.replace('setText("liquidity",d.liquidity);',
                    'setText("orderBlock",d.order_block);setText("fvg",d.fvg);setText("choch",d.choch);setText("supplyDemand",d.supply_demand);setText("liquidity",d.liquidity_sweep);')

# Make the mode explicit and avoid suggesting the app is already connected to a broker.
html = html.replace("Trading control panel — DEMO DEVELOPMENT",
                    "Scalping settings — ANALYSIS ONLY")
html = html.replace("No broker connection or orders are active in this stage.",
                    "RCG Markets connection is not active. This version generates analysis signals only; it does not place trades.")
html = html.replace("Verify both charts on your live platform.",
                    "Verify both charts and the signal manually on your broker platform.")
html = html.replace("FX SENTINEL AI · PERSONAL USE",
                    "FX SENTINEL AI · SMC SCALPING · ANALYSIS ONLY")

app_path.write_text(app)
html_path.write_text(html)

# Validate Python syntax and check that the front end uses the new API fields.
py_compile.compile(str(app_path), doraise=True)
assert 'm5_image: UploadFile' in app
assert 'm5_image' in html and 'm15_image' in html
assert 'order_block' in app and 'fair' not in app.lower() or 'fvg' in app.lower()

# Package both replacement files for easy download.
zip_path = Path("/mnt/data/FX_Sentinel_SMC_Scalping_Update.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(app_path, "app.py")
    z.write(html_path, "static/index.html")

print("Created and syntax-checked the updated SMC scalping scanner files.")
print(f"ZIP: {zip_path}")
print(f"Backend: {app_path}")
print(f"Frontend: {html_path}")
