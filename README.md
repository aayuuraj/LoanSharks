# PS-03 · The Second Loan

## How to run

```bash
pip install -r requirements.txt
python run.py --input borrowers.jsonl --output offers.csv
```

To regenerate the 5,000-borrower offline simulation, sensitivity sweep, and plots (requires `matplotlib`):

```bash
python simulator.py
```

## What we built

- **Frozen interfaces**: `risk_model.py` (`predict_default_prob`) and `explainer.py` (`generate_reason`) cleanly decouple risk scoring, bilingual explanations, and offer optimization so calibrated LightGBM models and final Hindi/English templates drop in with zero refactoring.
- **Three policies (`policies.py`)**:
  1. `policy_ladder`: Exact starter step-up ladder baseline.
  2. `policy_lagrangian`: Risk-based Lagrangian optimizer enforcing RBI Digital Lending Directions (no offers above `request.amount`), hard write-off/income guardrails, a 40% total-EMI affordability ceiling, smooth acceptance curve $P(\text{accept} \mid A, R)$, and tuned multiplier $\mu$ keeping portfolio default loss under 4%.
  3. `LinUCBPolicy`: Pure-NumPy Disjoint LinUCB contextual bandit over 5 offer multipliers $\{0.0, 0.40, 0.60, 0.80, 1.00\}$.
- **Offline simulator (`simulator.py`)**: Evaluates all 3 policies on 5,000 synthetic Indian small-ticket borrowers plus 3 distribution-shift regimes, exporting metrics CSVs, learning-curve/comparison plots, and frozen artifacts under `models/`.

## Data, models and tools used

- Synthetic cohort generated via NumPy (`numpy==2.1.3`, BSD-3-Clause) and Matplotlib (`matplotlib`, PSF-based) using structural repayment/acceptance equations.
- Heuristic logistic risk model (`risk_model.py`) and bilingual rule-based explainer (`explainer.py`) implemented from scratch in Python.
