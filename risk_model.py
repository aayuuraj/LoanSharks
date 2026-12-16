"""Interface 1: Calibrated default probability estimator (monotonic logistic mock).

Frozen signature:
    predict_default_prob(borrower: dict, offer_amount: float, offer_tenure: int) -> float

Replace this calibrated logistic mock with Teammate A's calibrated LightGBM model later
with zero refactoring to policies.py or run.py.
"""
import math


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def predict_default_prob(borrower: dict, offer_amount: float, offer_tenure: int) -> float:
    """Returns calibrated P(default | borrower, offer_amount, offer_tenure) in [0, 1]."""
    if offer_amount <= 0 or offer_tenure <= 0:
        return 0.0

    profile = borrower["profile"]
    history = borrower["history"]
    income = float(profile.get("declared_income", 0.0))

    if income <= 0.0:
        return 0.95

    if any(loan.get("status") == "written_off" for loan in history):
        return 0.95

    active_loans = [l for l in history if l.get("status") == "active"]
    closed_loans = [l for l in history if l.get("status") == "closed"]

    active_debt = sum(float(l["amount"]) for l in active_loans)
    active_emi = sum(
        1.05 * float(l["amount"]) / max(1, int(l["tenure_months"]))
        for l in active_loans
    )

    disposable = max(100.0, 0.35 * income - active_emi)
    cf_util = min(4.0, float(offer_amount) / (disposable * min(float(offer_tenure), 6.0)))

    max_closed_amt = max((float(l["amount"]) for l in closed_loans), default=1.0)
    track_lim = max_closed_amt * (2.65 + 0.35 * min(max(0, len(closed_loans) - 1), 3))
    tr_util = min(4.0, float(offer_amount) / max(1.0, track_lim))
    max_util = max(cf_util, tr_util)

    active_debt_to_income = min(3.0, active_debt / income)
    has_active = 1.0 if active_loans else 0.0

    max_days_late = min(30, max((int(l.get("max_days_late", 0)) for l in history), default=0)) / 10.0
    n_closed = float(min(len(closed_loans), 4))
    months_on_app = min(24.0, float(profile.get("months_on_app", 0))) / 12.0
    city_tier_centered = float(int(profile.get("city_tier", 3)) - 2)

    # Calibrated on the 3,000-borrower training split (seed=42) across uniform
    # counter-offers [0.25R, R] with non-negative utilization weights.
    logit = (
        -7.2441
        + 5.2404 * max_util
        + 1.6540 * cf_util
        + 1.7976 * tr_util
        + 1.0692 * active_debt_to_income
        + 2.3314 * has_active
        + 3.4195 * max_days_late
        - 0.1970 * n_closed
        - 0.2639 * months_on_app
        + 0.1261 * city_tier_centered
    )
    prob = _sigmoid(logit)
    return min(0.99, max(0.005, prob))
