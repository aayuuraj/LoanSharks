# PS-03 · The Second Loan — Product, Explanation & Fairness Memo

## 1. Scope & Problem Context
When a borrower who repaid a prior small loan applies again, the decision must balance two outcomes: offering too much risks a costly default ($-50\%$ of offer), while offering too little or declining loses a good borrower ($0$). Our Track 3 deliverables focus on **explanation quality**, **fairness auditing**, **interactive inspection**, and **clear reporting** so every output in `offers.csv` is understandable and auditable.

## 2. Deterministic Bilingual Explanations (`explainer.py`)
Every decision produces `reason_en` and `reason_hi` using rule-based templates rather than free-form generation. That guarantees identical wording for identical inputs and prevents unapproved phrasing.

* **Length & clarity:** Strictly 1–3 plain sentences per language, never empty.
* **Actionable guidance:** Full approvals reinforce steady on-time payments; step-up offers explain gradual limit growth or past delays; declines cite the primary factor (active loan, past delay/write-off, or repayment record) and describe what helps next time.
* **Non-threatening tone:** No threats, pressure, or guarantees.
* **Read-aloud testing:** Currency amounts use spoken words (`rupees` / `रुपये`) so browser text-to-speech (`en-IN` and `hi-IN`) reads smoothly without awkward symbol pauses.

## 3. Synthetic Fairness Audit Controlling for Risk Deciles (`fairness_audit.py`)
The scoring logic never reads prohibited attributes such as gender, religion, caste, or region. To test whether outcomes stay consistent across groups, `fairness_audit.py` builds a separate synthetic cohort ($n = 400$) and attaches synthetic gender (`Female`, `Male`) and region (`North`, `South`, `East`, `West`) labels **only after scoring**.

* **Why deciles matter:** Borrowers are sorted from lowest to highest predicted risk and split into 10 buckets (`D1`–`D10`). Comparing approval rates and mean offers *within each decile* avoids confusing differences in group risk composition with policy bias.
* **Visual outputs:** Saved in `fairness_charts/` as `fairness_by_gender_decile.png` (approval rate by synthetic gender across `D1`–`D10`) and `fairness_by_region_decile.png` (mean offer amount in INR by synthetic region across `D1`–`D10`).

## 4. Interactive Demo UI (`demo_app.py`)
Built with Python's standard library, `demo_app.py` runs locally at `http://127.0.0.1:8000` with zero external web dependencies. Reviewers can:
* Switch between sample borrowers (`S03-001`–`S03-005`) from `sample/borrowers.jsonl`.
* Adjust income, months on app, last closed loan amount, max days late, active loan status, city tier, and requested amount/tenure.
* Inspect the offer decision, risk decile (`D1`–`D10`), and live English/Hindi explanations with one-click read-aloud playback.

## 5. Limitations & Next Steps
* Before final submission, plug Teammate A's trained model outputs directly into `fairness_audit.py` and `demo_app.py` so the charts and UI reflect the exact final scoring policy.
* Review any decile with a small sample count carefully, since small bucket sizes can create noisy gaps on synthetic data.
