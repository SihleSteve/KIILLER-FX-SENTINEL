from pathlib import Path
import re, zipfile, json, os

base = Path("/mnt/data/fx_sentinel_stage1")
app_path = base / "app(2).py"
html_path = base / "index.html"

app = app_path.read_text(encoding="utf-8")
if "def risk_preview" not in app:
    app += r'''

# Stage 1: deterministic risk-budget preview.
# This endpoint does NOT calculate broker lot sizes or place trades.
from fastapi import Body

@app.post("/api/risk/preview")
async def risk_preview(payload: dict = Body(...)):
    try:
        equity = float(payload.get("equity", 0))
        risk_percent = float(payload.get("risk_percent", 0.75))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Enter valid numeric equity and risk percentage.")

    if equity <= 0:
        raise HTTPException(status_code=400, detail="Account equity must be greater than zero.")
    if risk_percent <= 0 or risk_percent > 5:
        raise HTTPException(status_code=400, detail="Risk percentage must be greater than 0 and no more than 5.")

    risk_amount = equity * (risk_percent / 100.0)
    return {
        "status": "preview_only",
        "equity": round(equity, 2),
        "risk_percent": round(risk_percent, 3),
        "maximum_planned_loss": round(risk_amount, 2),
        "currency": str(payload.get("currency", "account currency"))[:12],
        "note": "This is a risk budget only. It is not a lot-size calculation or an order. Broker contract specifications, tick value, entry and stop distance are required before sizing a trade."
    }
'''
    app_path.write_text(app, encoding="utf-8")

html = html_path.read_text(encoding="utf-8")
panel = r'''
<section class="card" id="tradeControls">
<h2>00 / Trading control panel — DEMO DEVELOPMENT</h2>
<div class="muted">Choose what FX Sentinel should analyse. No broker connection or orders are active in this stage.</div>
<div class="grid" style="margin-top:12px">
  <div><label for="marketGroup">Market</label>
    <select id="marketGroup" class="field">
      <option>Forex</option><option>Metals</option><option>Indices</option><option>Commodities</option><option>Crypto (if supported)</option>
    </select>
  </div>
  <div><label for="tradeSymbol">Instrument / broker symbol</label>
    <input id="tradeSymbol" class="field" value="EURUSD" placeholder="e.g. EURUSD or XAUUSD.stp">
  </div>
  <div><label for="trendTimeframe">Trend timeframe</label>
    <select id="trendTimeframe" class="field">
      <option>H1</option><option>H4</option><option>D1</option><option>M30</option>
    </select>
  </div>
  <div><label for="entryTimeframe">Entry timeframe</label>
    <select id="entryTimeframe" class="field">
      <option>M15</option><option>M5</option><option>M30</option><option>H1</option>
    </select>
  </div>
  <div><label for="riskPercent">Risk per trade (%)</label>
    <input id="riskPercent" class="field" type="number" min="0.01" max="5" step="0.01" value="0.75">
  </div>
  <div><label for="accountEquity">Demo account equity</label>
    <input id="accountEquity" class="field" type="number" min="1" step="0.01" placeholder="Enter demo equity">
  </div>
</div>
<button id="riskPreview" class="btn gold" type="button">CALCULATE RISK BUDGET</button>
<div id="riskResult" class="check" style="margin-top:10px">Risk preview not calculated yet.</div>
<div class="warning">0.75% is your starting preference. The displayed amount is the planned loss if a stop is hit, not a guarantee. Actual loss can differ due to slippage, gaps, fees and execution.</div>
</section>
'''
# Insert before existing chart upload card
if 'id="tradeControls"' not in html:
    marker = '<section class="card">\n<h2>01 / Higher-timeframe chart — H1</h2>'
    if marker not in html:
        raise RuntimeError("Could not find the chart upload section in index.html; no HTML changes made.")
    html = html.replace(marker, panel + '\n' + marker, 1)

js = r'''
// Stage 1 controls: saved locally on this device; no account credentials are stored.
const controlIds = ["marketGroup","tradeSymbol","trendTimeframe","entryTimeframe","riskPercent","accountEquity"];
function loadTradeControls(){
  try {
    const saved = JSON.parse(localStorage.getItem("fxsa_controls") || "{}");
    controlIds.forEach(id => { if(saved[id] !== undefined && $(id)) $(id).value = saved[id]; });
  } catch(e) {}
}
function saveTradeControls(){
  const saved = {};
  controlIds.forEach(id => saved[id] = $(id).value);
  localStorage.setItem("fxsa_controls", JSON.stringify(saved));
}
controlIds.forEach(id => $(id).addEventListener("change", saveTradeControls));
loadTradeControls();

$("riskPreview").onclick = async () => {
  const equity = Number($("accountEquity").value);
  const riskPercent = Number($("riskPercent").value);
  const out = $("riskResult");
  if (!Number.isFinite(equity) || equity <= 0) {
    out.textContent = "Enter your demo account equity first.";
    return;
  }
  if (!Number.isFinite(riskPercent) || riskPercent <= 0 || riskPercent > 5) {
    out.textContent = "Risk must be greater than 0% and no more than 5%.";
    return;
  }
  saveTradeControls();
  out.textContent = "Calculating risk budget…";
  try {
    const response = await fetch("/api/risk/preview", {
      method: "POST",
      headers: {"Content-Type":"application/json"},
      body: JSON.stringify({equity, risk_percent:riskPercent, currency:"account currency"})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Risk preview failed.");
    out.textContent = `Instrument: ${$("tradeSymbol").value || "Not selected"} · ${$("trendTimeframe").value} trend / ${$("entryTimeframe").value} entry · Risk budget: ${data.risk_percent}% = ${data.maximum_planned_loss.toFixed(2)} in account currency. ${data.note}`;
  } catch (error) {
    out.textContent = error.message;
  }
};
'''
if 'Stage 1 controls: saved locally' not in html:
    html = html.replace('showHistory();\nif("serviceWorker"', js + '\nshowHistory();\nif("serviceWorker"', 1)

html_path.write_text(html, encoding="utf-8")

# Give files clean deployment names and package them for convenient download.
outdir = Path("/mnt/data/fx_sentinel_stage1_release")
outdir.mkdir(exist_ok=True)
(outdir / "app.py").write_text(app_path.read_text(encoding="utf-8"), encoding="utf-8")
(outdir / "index.html").write_text(html_path.read_text(encoding="utf-8"), encoding="utf-8")
(outdir / "README.txt").write_text(
"""FX SENTINEL AI — STAGE 1 UPDATE

Files:
- app.py: adds POST /api/risk/preview to calculate the planned cash risk budget.
- index.html: adds market, symbol, timeframe, risk and demo-equity controls.

IMPORTANT:
- This stage does NOT connect to MT4/MT5, fetch live prices, calculate broker lot sizes, or place trades.
- Keep using your existing requirements.txt, manifest.webmanifest, sw.js and icon.svg.
- Replace the repository's app.py and static/index.html with these files.
- Do not upload broker passwords, investor passwords, API keys or tokens into GitHub.
- The risk preview is a cash budget only. Accurate lot sizing needs verified broker contract specifications and stop distance.
""",
    encoding="utf-8"
)
zip_path = Path("/mnt/data/FX_Sentinel_AI_Stage1_Update.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in outdir.iterdir():
        z.write(p, arcname=p.name)

print("Created:", zip_path)
print("Files:", [p.name for p in outdir.iterdir()])
