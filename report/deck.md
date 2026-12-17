# Slide 1: PS-03 · The Second Loan
**Subtitle:** Transparent Repeat Lending with Bilingual Explanations & Fairness Auditing  
**Team:** LoanSharks · Track 3 (Explanations, Fairness, Docs & Demo)

---

# Slide 2: The Problem
* Returning borrowers who repaid a small loan ask for a larger second loan.
* **Decision tradeoff:**
  * Offer too much $\rightarrow$ default loss ($-50\%$ of offer).
  * Offer too little or decline $\rightarrow$ lost borrower ($0$ return).
* Every offer in `offers.csv` needs `offer_amount`, `offer_tenure_months`, `reason_en`, and `reason_hi`.

---

# Slide 3: Our Track 3 Pipeline
* **`explainer.py`:** Deterministic English & Hindi reasons (1–3 plain sentences, no threats/promises).
* **`fairness_audit.py`:** Synthetic cohort audit controlling for risk deciles (`D1`–`D10`).
* **`demo_app.py`:** Local interactive web app with live what-if controls and EN/HI read-aloud playback.
* **`report/`:** Executive summary ($\le 150$ words), product memo, and this slide deck ($\le 10$ MB).

---

# Slide 4: Deterministic Bilingual Explanations (`explainer.py`)
* Rule-based templates guarantee **identical wording for identical inputs**.
* Covers three outcomes: **Full Approval**, **Step-Up Offer**, and **Decline**.
* Plain, supportive language that tells borrowers **how to improve their limit next time**.
* Uses spoken words (`rupees` / `रुपये`) for smooth **read-aloud / TTS** playback in `en-IN` and `hi-IN`.

---

# Slide 5: Fairness Audit — Controlling for Risk Deciles
* **Zero prohibited inputs:** Scoring never uses gender, religion, caste, or region.
* **Separate synthetic labels:** `Female`/`Male` and `North`/`South`/`East`/`West` added *after* scoring ($n = 400$).
* **Why deciles (`D1`–`D10`):** Compares borrowers with **similar risk scores** apple-to-apple instead of raw group averages.

---

# Slide 6: Fairness Charts
* **Left chart:** Insert `fairness_charts/fairness_by_gender_decile.png` (Approval rate by synthetic gender across `D1`–`D10`).
* **Right chart:** Insert `fairness_charts/fairness_by_region_decile.png` (Mean offer amount in INR by synthetic region across `D1`–`D10`).

---

# Slide 7: Interactive Demo UI (`demo_app.py`)
* Runs locally at `http://127.0.0.1:8000` using only Python's standard library.
* Switch between sample borrowers (`S03-001`–`S03-005`) or tweak income, late days, active loan, and request size.
* Shows live offer, tenure, risk decile (`D1`–`D10`), and one-click **Read Aloud (EN / HI)** buttons.

---

# Slide 8: Summary & Next Steps
* **Ready in repo:** `explainer.py`, `fairness_audit.py`, `fairness_charts/`, `demo_app.py`, and `report/`.
* **Final step:** Plug Teammate A's final model output into `fairness_audit.py` and `demo_app.py`, export `memo.pdf` and `deck.pdf` ($\le 10$ MB), and record the 3–5 minute demo video.
