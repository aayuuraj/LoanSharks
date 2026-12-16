"""Interface 1: Calibrated default probability estimator (Home Credit LightGBM + domain calibration).

Frozen signature:
    predict_default_prob(borrower: dict, offer_amount: float, offer_tenure: int) -> float
"""
from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np

AGE_BAND_MAP: dict[str, float] = {
    "18-24": 0.0,
    "25-34": 1.0,
    "35-44": 2.0,
    "45-54": 3.0,
    "55+": 4.0,
}

MONTHLY_INTEREST_RATE: float = 0.02
MAX_INCOME_RATIO: float = 50.0
MAX_STEP_RATIO: float = 20.0

FEATURE_NAMES: tuple[str, ...] = (
    "age_band_idx",
    "city_tier",
    "months_on_app",
    "zero_income_flag",
    "n_closed",
    "n_active",
    "n_written_off",
    "max_days_late_ever",
    "mean_days_late",
    "last_closed_days_late",
    "offer_to_income",
    "emi_to_income",
    "active_plus_offer_to_income",
    "offer_to_last_closed",
)

# +1: higher value -> non-decreasing PD; -1: non-increasing; 0: unconstrained
MONOTONE_CONSTRAINTS: tuple[int, ...] = (
    0,   # age_band_idx
    0,   # city_tier
    -1,  # months_on_app
    1,   # zero_income_flag
    -1,  # n_closed
    1,   # n_active
    1,   # n_written_off
    1,   # max_days_late_ever
    1,   # mean_days_late
    1,   # last_closed_days_late
    1,   # offer_to_income
    1,   # emi_to_income
    1,   # active_plus_offer_to_income
    1,   # offer_to_last_closed
)

DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "risk_model.joblib")


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def compute_emi(principal: float, tenure_months: int, monthly_rate: float = MONTHLY_INTEREST_RATE) -> float:
    """Compute standard reducing-balance monthly installment for a loan offer."""
    if principal <= 0.0:
        return 0.0
    n = max(int(tenure_months), 1)
    if monthly_rate <= 0.0:
        return float(principal) / n
    factor = (1.0 + monthly_rate) ** n
    return float(principal) * monthly_rate * factor / (factor - 1.0)


def extract_hc_features(
    borrower: dict[str, Any],
    offer_amount: float,
    offer_tenure: int,
    monthly_rate: float = MONTHLY_INTEREST_RATE,
) -> list[float]:
    """Extract the 14 schema-native Home Credit LightGBM features in FEATURE_NAMES order."""
    profile = borrower["profile"]
    age_band_idx = AGE_BAND_MAP.get(profile.get("age_band", "25-34"), 1.0)
    city_tier = float(profile.get("city_tier", 3))
    months_on_app = float(max(0, int(profile.get("months_on_app", 0))))
    declared_income = float(profile.get("declared_income", 0.0))
    zero_income_flag = 1.0 if declared_income <= 0.0 else 0.0
    safe_income = max(declared_income, 1.0)

    history = borrower.get("history", [])
    n_closed = 0
    n_active = 0
    n_written_off = 0
    total_active_amount = 0.0
    days_late_list: list[float] = []
    closed_loans: list[dict[str, Any]] = []

    for loan in history:
        status = loan.get("status")
        amt = float(loan.get("amount", 0.0))
        late = float(max(0, int(loan.get("max_days_late", 0))))
        days_late_list.append(late)
        if status == "closed":
            n_closed += 1
            closed_loans.append(loan)
        elif status == "active":
            n_active += 1
            total_active_amount += max(0.0, amt)
        elif status == "written_off":
            n_written_off += 1

    if closed_loans:
        last_closed = max(
            closed_loans,
            key=lambda l: (str(l.get("disbursed_on", "")), str(l.get("closed_on") or "")),
        )
        last_closed_amount = max(float(last_closed.get("amount", 1.0)), 1.0)
        last_closed_days_late = float(max(0, int(last_closed.get("max_days_late", 0))))
    else:
        last_closed_amount = 1.0
        last_closed_days_late = 0.0

    max_days_late_ever = max(days_late_list) if days_late_list else 0.0
    mean_days_late = (sum(days_late_list) / len(days_late_list)) if days_late_list else 0.0

    amt = max(float(offer_amount), 0.0)
    tenure = max(int(offer_tenure), 1)
    emi = compute_emi(amt, tenure, monthly_rate=monthly_rate)

    if zero_income_flag > 0.5 and amt > 0.0:
        offer_to_income = MAX_INCOME_RATIO
        emi_to_income = MAX_INCOME_RATIO
        active_plus_offer_to_income = MAX_INCOME_RATIO
    else:
        offer_to_income = min(amt / safe_income, MAX_INCOME_RATIO)
        emi_to_income = min(emi / safe_income, MAX_INCOME_RATIO)
        active_plus_offer_to_income = min((total_active_amount + amt) / safe_income, MAX_INCOME_RATIO)

    offer_to_last_closed = min(amt / last_closed_amount, MAX_STEP_RATIO)

    return [
        age_band_idx,
        city_tier,
        months_on_app,
        zero_income_flag,
        float(n_closed),
        float(n_active),
        float(n_written_off),
        max_days_late_ever,
        mean_days_late,
        last_closed_days_late,
        offer_to_income,
        emi_to_income,
        active_plus_offer_to_income,
        offer_to_last_closed,
    ]


def extract_domain_features(borrower: dict[str, Any], offer_amount: float, offer_tenure: int) -> list[float]:
    """Extract monotonic short-tenure utilization & conduct features for domain recalibration."""
    profile = borrower["profile"]
    history = borrower["history"]
    income = max(1.0, float(profile.get("declared_income", 0.0)))

    active_loans = [l for l in history if l.get("status") == "active"]
    closed_loans = [l for l in history if l.get("status") == "closed"]

    active_debt = sum(float(l["amount"]) for l in active_loans)
    active_emi = sum(
        1.05 * float(l["amount"]) / max(1, int(l["tenure_months"]))
        for l in active_loans
    )

    disposable = max(100.0, 0.35 * income - active_emi)
    cf_util = min(4.0, float(offer_amount) / (disposable * min(float(max(1, offer_tenure)), 6.0)))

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

    return [
        max_util,
        cf_util,
        tr_util,
        active_debt_to_income,
        has_active,
        max_days_late,
        n_closed,
        months_on_app,
        city_tier_centered,
    ]


@lru_cache(maxsize=2)
def _load_bundle(model_path: str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Risk model artifact not found at '{model_path}'. Run training/train_risk_model.py first."
        )
    raw = joblib.load(model_path)
    booster = lgb.Booster(model_str=raw["booster_str"])
    return {
        "booster": booster,
        "platt_coef": float(raw["platt_coef"]),
        "platt_intercept": float(raw["platt_intercept"]),
        "domain_calibration": raw["domain_calibration"],
        "monthly_interest_rate": float(raw.get("monthly_interest_rate", MONTHLY_INTEREST_RATE)),
    }


@lru_cache(maxsize=65536)
def _predict_hc_calibrated_logit(row_tuple: tuple[float, ...], model_path: str) -> float:
    """Compute Platt-calibrated Home Credit log-odds with exact feature-vector memoization."""
    bundle = _load_bundle(model_path)
    x = np.asarray([row_tuple], dtype=np.float64)
    p_raw = float(bundle["booster"].predict(x, raw_score=False, num_threads=1)[0])
    p_raw = min(1.0 - 1e-6, max(1e-6, p_raw))
    raw_logit = math.log(p_raw / (1.0 - p_raw))
    return bundle["platt_coef"] * raw_logit + bundle["platt_intercept"]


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

    bundle = _load_bundle(DEFAULT_MODEL_PATH)
    hc_row = tuple(
        extract_hc_features(
            borrower,
            float(offer_amount),
            int(offer_tenure),
            monthly_rate=bundle["monthly_interest_rate"],
        )
    )
    hc_logit = _predict_hc_calibrated_logit(hc_row, DEFAULT_MODEL_PATH)

    dom_cal = bundle["domain_calibration"]
    dom_feats = extract_domain_features(borrower, float(offer_amount), int(offer_tenure))
    weights = dom_cal["weights"]
    z = weights[0] * (hc_logit - dom_cal["hc_logit_mean"]) + dom_cal["intercept"]
    for w, x_val in zip(weights[1:], dom_feats):
        z += w * x_val

    prob = _sigmoid(z)
    return min(0.99, max(0.005, prob))
