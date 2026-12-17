#!/usr/bin/env python3
"""Interactive local demo UI for PS-03 (The Second Loan).

Run:
    python demo_app.py

Opens at http://127.0.0.1:8000 with zero extra web dependencies (uses Python stdlib).
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from explainer import explain_decision, summarize_history


DEFAULT_SAMPLES: list[dict[str, Any]] = [
    {
        "case_id": "S03-001",
        "profile": {"age_band": "25-34", "city_tier": 3, "months_on_app": 9, "declared_income": 22000},
        "history": [
            {
                "amount": 5000,
                "tenure_months": 3,
                "disbursed_on": "2026-03-02",
                "closed_on": "2026-06-01",
                "max_days_late": 0,
                "status": "closed",
            }
        ],
        "request": {"amount": 15000, "tenure_months": 6},
    },
    {
        "case_id": "S03-002",
        "profile": {"age_band": "18-24", "city_tier": 4, "months_on_app": 5, "declared_income": 12000},
        "history": [
            {
                "amount": 3000,
                "tenure_months": 2,
                "disbursed_on": "2026-05-10",
                "closed_on": "2026-07-20",
                "max_days_late": 18,
                "status": "closed",
            }
        ],
        "request": {"amount": 10000, "tenure_months": 4},
    },
    {
        "case_id": "S03-003",
        "profile": {"age_band": "35-44", "city_tier": 2, "months_on_app": 20, "declared_income": 38000},
        "history": [
            {
                "amount": 8000,
                "tenure_months": 3,
                "disbursed_on": "2025-06-01",
                "closed_on": "2025-08-28",
                "max_days_late": 0,
                "status": "closed",
            },
            {
                "amount": 15000,
                "tenure_months": 6,
                "disbursed_on": "2025-11-05",
                "closed_on": "2026-05-02",
                "max_days_late": 2,
                "status": "closed",
            },
        ],
        "request": {"amount": 25000, "tenure_months": 9},
    },
    {
        "case_id": "S03-004",
        "profile": {"age_band": "45-54", "city_tier": 3, "months_on_app": 14, "declared_income": 18000},
        "history": [
            {
                "amount": 6000,
                "tenure_months": 3,
                "disbursed_on": "2025-12-01",
                "closed_on": "2026-03-15",
                "max_days_late": 6,
                "status": "closed",
            },
            {
                "amount": 10000,
                "tenure_months": 6,
                "disbursed_on": "2026-07-01",
                "closed_on": None,
                "max_days_late": 0,
                "status": "active",
            },
        ],
        "request": {"amount": 20000, "tenure_months": 6},
    },
    {
        "case_id": "S03-005",
        "profile": {"age_band": "25-34", "city_tier": 1, "months_on_app": 7, "declared_income": 30000},
        "history": [
            {
                "amount": 10000,
                "tenure_months": 3,
                "disbursed_on": "2026-04-01",
                "closed_on": "2026-06-25",
                "max_days_late": 0,
                "status": "closed",
            }
        ],
        "request": {"amount": 12000, "tenure_months": 3},
    },
]


def load_samples() -> list[dict[str, Any]]:
    """Load sample/borrowers.jsonl if present, else use built-in fallback cases."""
    path = Path("sample/borrowers.jsonl")
    if not path.exists():
        return DEFAULT_SAMPLES
    items: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items or DEFAULT_SAMPLES


def evaluate_borrower(borrower: dict[str, Any]) -> dict[str, Any]:
    """Compute risk score, decile bucket, offer decision, and EN/HI explanations.

    Replace the offer rule below with Teammate A's final decision function when ready.
    """
    profile = borrower.get("profile", {})
    history = borrower.get("history", [])
    request = borrower.get("request", {})

    sig = summarize_history(history)
    income = max(float(profile.get("declared_income", 0)), 1.0)
    months_on_app = float(profile.get("months_on_app", 0))
    req_amt = int(request.get("amount", 0))
    req_ten = max(int(request.get("tenure_months", 1)), 1)

    emi_ratio = (req_amt / req_ten) / income
    jump_ratio = 0.0
    if sig["last_closed_amount"] > 0:
        jump_ratio = max(0.0, (req_amt - sig["last_closed_amount"]) / sig["last_closed_amount"])

    risk = (
        0.12
        + 0.35 * min(sig["max_late_days"] / 30.0, 1.5)
        + 0.25 * sig["active_count"]
        + 0.45 * sig["written_off_count"]
        + 0.20 * min(emi_ratio, 1.0)
        + 0.12 * min(jump_ratio, 2.0)
        - 0.10 * min(months_on_app / 24.0, 1.0)
    )
    risk = round(max(0.01, min(0.99, risk)), 3)
    decile = min(10, max(1, int(risk * 10) + 1))

    # Decision policy (swap with Teammate A's model output)
    if sig["has_written_off"] or sig["has_active_loan"] or sig["max_late_days"] >= 15:
        offer_amt = 0
        offer_ten = 0
    elif sig["max_late_days"] > 0:
        raw_amt = min(req_amt, max(1000, int(sig["last_closed_amount"] * 1.25)))
        offer_amt = int(round(raw_amt / 500.0) * 500)
        offer_ten = req_ten
    else:
        raw_amt = min(req_amt, max(1000, int(sig["last_closed_amount"] * 2.0)))
        offer_amt = int(round(raw_amt / 500.0) * 500)
        offer_ten = req_ten

    reason_en, reason_hi = explain_decision(borrower, offer_amt, offer_ten or req_ten)

    return {
        "case_id": borrower.get("case_id", "CUSTOM"),
        "offer_amount": offer_amt,
        "offer_tenure_months": offer_ten,
        "risk_score": risk,
        "risk_decile": f"D{decile}",
        "signals": sig,
        "reason_en": reason_en,
        "reason_hi": reason_hi,
    }


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>PS-03 · The Second Loan Demo</title>
  <style>
    :root {
      --bg: #f6f7f9;
      --card: #ffffff;
      --ink: #1b1f24;
      --muted: #59636e;
      --line: #d8dee4;
      --accent: #0f62fe;
      --good: #137333;
      --warn: #b06000;
      --bad: #b3261e;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.45;
    }
    .wrap {
      max-width: 980px;
      margin: 28px auto;
      padding: 0 18px;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 18px;
    }
    header h1 {
      font-size: 1.4rem;
      margin: 0;
    }
    header span {
      color: var(--muted);
      font-size: 0.9rem;
    }
    .grid {
      display: grid;
      grid-template-columns: 1fr 1.15fr;
      gap: 18px;
    }
    @media (max-width: 780px) {
      .grid { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 18px;
    }
    .card h2 {
      font-size: 1.02rem;
      margin: 0 0 14px 0;
      padding-bottom: 8px;
      border-bottom: 1px solid var(--line);
    }
    .row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin-bottom: 12px;
    }
    label {
      display: block;
      font-size: 0.82rem;
      color: var(--muted);
      margin-bottom: 4px;
    }
    input, select {
      width: 100%;
      padding: 8px 10px;
      border: 1px solid var(--line);
      border-radius: 6px;
      font-size: 0.94rem;
      background: #fff;
    }
    .btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 9px 14px;
      border-radius: 6px;
      border: 1px solid var(--accent);
      background: var(--accent);
      color: #fff;
      font-size: 0.92rem;
      cursor: pointer;
    }
    .btn.secondary {
      background: #fff;
      color: var(--ink);
      border-color: var(--line);
    }
    .btn:hover { opacity: 0.92; }
    .metrics {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px;
      margin-bottom: 16px;
    }
    .metric {
      background: var(--bg);
      border-radius: 8px;
      padding: 10px 12px;
    }
    .metric .k {
      font-size: 0.78rem;
      color: var(--muted);
    }
    .metric .v {
      font-size: 1.2rem;
      font-weight: 600;
      margin-top: 2px;
    }
    .status-pill {
      display: inline-block;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 600;
      margin-bottom: 12px;
    }
    .good { background: #e6f4ea; color: var(--good); }
    .warn { background: #fef7e0; color: var(--warn); }
    .bad { background: #fce8e6; color: var(--bad); }
    .reason-box {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px 14px;
      margin-bottom: 12px;
      background: #fafbfc;
    }
    .reason-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 6px;
      font-size: 0.84rem;
      font-weight: 600;
      color: var(--muted);
    }
    .reason-text {
      margin: 0;
      font-size: 0.96rem;
    }
    .note {
      font-size: 0.82rem;
      color: var(--muted);
      margin-top: 10px;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>PS-03 · The Second Loan</h1>
      <span>Decision, Bilingual Explanation &amp; Read-Aloud Sandbox</span>
    </header>

    <div class="grid">
      <div class="card">
        <h2>Borrower &amp; Request Inputs</h2>
        <div class="row">
          <div>
            <label for="sampleSelect">Load Sample Case</label>
            <select id="sampleSelect"></select>
          </div>
          <div>
            <label for="ageBand">Age Band</label>
            <select id="ageBand">
              <option>18-24</option>
              <option selected>25-34</option>
              <option>35-44</option>
              <option>45-54</option>
              <option>55+</option>
            </select>
          </div>
        </div>

        <div class="row">
          <div>
            <label for="income">Declared Monthly Income (INR)</label>
            <input id="income" type="number" min="0" step="500" value="22000" />
          </div>
          <div>
            <label for="monthsOnApp">Months on App</label>
            <input id="monthsOnApp" type="number" min="0" step="1" value="9" />
          </div>
        </div>

        <div class="row">
          <div>
            <label for="lastClosedAmt">Last Closed Loan Amount (INR)</label>
            <input id="lastClosedAmt" type="number" min="0" step="500" value="5000" />
          </div>
          <div>
            <label for="maxDaysLate">Max Days Late on Past Loans</label>
            <input id="maxDaysLate" type="number" min="0" step="1" value="0" />
          </div>
        </div>

        <div class="row">
          <div>
            <label for="hasActive">Has Another Active Loan?</label>
            <select id="hasActive">
              <option value="no" selected>No</option>
              <option value="yes">Yes</option>
            </select>
          </div>
          <div>
            <label for="cityTier">City Tier (1–4)</label>
            <select id="cityTier">
              <option value="1">Tier 1</option>
              <option value="2">Tier 2</option>
              <option value="3" selected>Tier 3</option>
              <option value="4">Tier 4</option>
            </select>
          </div>
        </div>

        <div class="row">
          <div>
            <label for="reqAmount">Requested Amount (INR)</label>
            <input id="reqAmount" type="number" min="500" step="500" value="15000" />
          </div>
          <div>
            <label for="reqTenure">Requested Tenure (Months)</label>
            <input id="reqTenure" type="number" min="1" max="36" step="1" value="6" />
          </div>
        </div>

        <button class="btn" id="runBtn" type="button">Evaluate Offer</button>
      </div>

      <div class="card">
        <h2>Offer &amp; Borrower Explanation</h2>
        <div id="statusBadge" class="status-pill good">Approved</div>

        <div class="metrics">
          <div class="metric">
            <div class="k">Offer Amount</div>
            <div class="v" id="offerAmt">Rs 10,000</div>
          </div>
          <div class="metric">
            <div class="k">Tenure</div>
            <div class="v" id="offerTen">6 months</div>
          </div>
          <div class="metric">
            <div class="k">Risk Bucket</div>
            <div class="v" id="riskBucket">D2 (0.18)</div>
          </div>
        </div>

        <div class="reason-box">
          <div class="reason-head">
            <span>English Explanation (reason_en)</span>
            <button class="btn secondary" type="button" onclick="speakText('en')">Read Aloud (EN)</button>
          </div>
          <p class="reason-text" id="reasonEn"></p>
        </div>

        <div class="reason-box">
          <div class="reason-head">
            <span>Hindi Explanation (reason_hi)</span>
            <button class="btn secondary" type="button" onclick="speakText('hi')">पढ़कर सुनें (HI)</button>
          </div>
          <p class="reason-text" id="reasonHi"></p>
        </div>

        <div class="note">
          No gender, caste, religion, or region fields are used in eligibility scoring.
        </div>
      </div>
    </div>
  </div>

  <script>
    let samples = [];

    async function init() {
      const res = await fetch('/api/samples');
      samples = await res.json();
      const sel = document.getElementById('sampleSelect');
      samples.forEach((s, idx) => {
        const opt = document.createElement('option');
        opt.value = idx;
        opt.textContent = `${s.case_id} (Req Rs ${s.request.amount})`;
        sel.appendChild(opt);
      });
      sel.addEventListener('change', () => applySample(samples[Number(sel.value)]));
      if (samples.length) applySample(samples[0]);
    }

    function applySample(b) {
      const closed = (b.history || []).filter(h => h.status === 'closed');
      const active = (b.history || []).filter(h => h.status === 'active');
      const lastClosed = closed.length ? closed[closed.length - 1].amount : 0;
      const maxLate = Math.max(0, ...(b.history || []).map(h => h.max_days_late || 0));

      document.getElementById('ageBand').value = b.profile.age_band || '25-34';
      document.getElementById('income').value = b.profile.declared_income || 0;
      document.getElementById('monthsOnApp').value = b.profile.months_on_app || 0;
      document.getElementById('cityTier').value = String(b.profile.city_tier || 3);
      document.getElementById('lastClosedAmt').value = lastClosed;
      document.getElementById('maxDaysLate').value = maxLate;
      document.getElementById('hasActive').value = active.length ? 'yes' : 'no';
      document.getElementById('reqAmount').value = b.request.amount || 5000;
      document.getElementById('reqTenure').value = b.request.tenure_months || 3;
      evaluate();
    }

    function buildPayload() {
      const selIdx = Number(document.getElementById('sampleSelect').value || 0);
      const caseId = samples[selIdx] ? samples[selIdx].case_id : 'CUSTOM';
      const lastClosed = Number(document.getElementById('lastClosedAmt').value || 0);
      const maxLate = Number(document.getElementById('maxDaysLate').value || 0);
      const hasActive = document.getElementById('hasActive').value === 'yes';

      const history = [{
        amount: lastClosed,
        tenure_months: 3,
        disbursed_on: '2026-03-01',
        closed_on: '2026-06-01',
        max_days_late: maxLate,
        status: 'closed'
      }];
      if (hasActive) {
        history.push({
          amount: Math.max(1000, lastClosed),
          tenure_months: 6,
          disbursed_on: '2026-07-01',
          closed_on: null,
          max_days_late: 0,
          status: 'active'
        });
      }

      return {
        case_id: caseId,
        profile: {
          age_band: document.getElementById('ageBand').value,
          city_tier: Number(document.getElementById('cityTier').value),
          months_on_app: Number(document.getElementById('monthsOnApp').value),
          declared_income: Number(document.getElementById('income').value)
        },
        history,
        request: {
          amount: Number(document.getElementById('reqAmount').value),
          tenure_months: Number(document.getElementById('reqTenure').value)
        }
      };
    }

    async function evaluate() {
      const payload = buildPayload();
      const res = await fetch('/api/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const out = await res.json();

      const reqAmt = payload.request.amount;
      const badge = document.getElementById('statusBadge');
      if (out.offer_amount <= 0) {
        badge.className = 'status-pill bad';
        badge.textContent = 'Declined';
      } else if (out.offer_amount < reqAmt) {
        badge.className = 'status-pill warn';
        badge.textContent = 'Step-Up Offer';
      } else {
        badge.className = 'status-pill good';
        badge.textContent = 'Full Amount Offered';
      }

      document.getElementById('offerAmt').textContent =
        out.offer_amount > 0 ? `Rs ${out.offer_amount.toLocaleString('en-IN')}` : 'Rs 0';
      document.getElementById('offerTen').textContent =
        out.offer_tenure_months > 0 ? `${out.offer_tenure_months} months` : '—';
      document.getElementById('riskBucket').textContent =
        `${out.risk_decile} (${out.risk_score})`;
      document.getElementById('reasonEn').textContent = out.reason_en;
      document.getElementById('reasonHi').textContent = out.reason_hi;
    }

    function speakText(lang) {
      if (!('speechSynthesis' in window)) {
        alert('Speech synthesis is not supported in this browser.');
        return;
      }
      window.speechSynthesis.cancel();
      const text = document.getElementById(lang === 'hi' ? 'reasonHi' : 'reasonEn').textContent;
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = lang === 'hi' ? 'hi-IN' : 'en-IN';
      utter.rate = 0.96;
      window.speechSynthesis.speak(utter);
    }

    document.getElementById('runBtn').addEventListener('click', evaluate);
    init();
  </script>
</body>
</html>
"""


class DemoHandler(BaseHTTPRequestHandler):
    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/" or self.path.startswith("/?"):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/api/samples":
            self._send_json(load_samples())
        else:
            self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/api/evaluate":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length).decode("utf-8")
            borrower = json.loads(body)
            self._send_json(evaluate_borrower(borrower))
        else:
            self.send_error(404)

    def log_message(self, format: str, *args: Any) -> None:
        # Keep terminal clean during demo recording
        pass


def main() -> None:
    host = "127.0.0.1"
    port = 8000
    server = ThreadingHTTPServer((host, port), DemoHandler)
    print(f"PS-03 Demo running at http://{host}:{port}  (Press Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped demo server.")


if __name__ == "__main__":
    main()
