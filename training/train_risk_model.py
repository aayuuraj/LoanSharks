#!/usr/bin/env python3
"""Train and calibrate the PS-03 returning-borrower risk model for LoanSharks.

Stage 1: Monotonic LightGBM + Platt calibration on Home Credit returning borrowers
         (application_train + previous_application + installments_payments),
         with AMT_INCOME_TOTAL / 12 to match monthly declared_income.
Stage 2: Monotonic domain-shift recalibration from Home Credit log-odds to Indian
         short-tenure micro-credit using ONLY simulator.py's training split (seed=42).

Writes:
  - models/risk_model.joblib
  - training/artifacts/calibration_reliability.png
  - training/artifacts/monotonicity_check.png
  - training/artifacts/metrics_risk_model.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

warnings.filterwarnings("ignore", category=UserWarning)

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)

from risk_model import (
    FEATURE_NAMES,
    MAX_INCOME_RATIO,
    MAX_STEP_RATIO,
    MONOTONE_CONSTRAINTS,
    MONTHLY_INTEREST_RATE,
    compute_emi,
    extract_domain_features,
    extract_hc_features,
    predict_default_prob,
)
from simulator import generate_cohort


def map_age_band(age_years: np.ndarray) -> np.ndarray:
    bins = np.zeros(len(age_years), dtype=np.float64)
    bins[(age_years >= 25) & (age_years < 35)] = 1.0
    bins[(age_years >= 35) & (age_years < 45)] = 2.0
    bins[(age_years >= 45) & (age_years < 55)] = 3.0
    bins[age_years >= 55] = 4.0
    return bins


def map_city_tier(rating_w_city: np.ndarray, pop_rel: np.ndarray) -> np.ndarray:
    tier = np.where(np.isnan(rating_w_city), 2.0, rating_w_city).astype(np.float64)
    med_pop_3 = np.nanmedian(pop_rel[tier == 3.0]) if np.any(tier == 3.0) else 0.015
    tier = np.where((tier == 3.0) & (pop_rel < med_pop_3), 4.0, tier)
    return np.clip(tier, 1.0, 4.0)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def low_zone_ece(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    edges = [0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.20]
    in_zone = (y_prob >= 0.0) & (y_prob <= 0.20)
    n_zone = int(np.sum(in_zone))
    if n_zone == 0:
        return 0.0
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 0.20 else y_prob <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n_zone) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def build_home_credit_dataset(data_dir: str) -> pd.DataFrame:
    """Join application_train, previous_application, and installments_payments into PS-03 features."""
    app_path = os.path.join(data_dir, "application_train.csv")
    prev_path = os.path.join(data_dir, "previous_application.csv")
    inst_path = os.path.join(data_dir, "installments_payments.csv")

    print("1/5 Loading Home Credit tables...")
    app = pd.read_csv(
        app_path,
        usecols=[
            "SK_ID_CURR",
            "TARGET",
            "AMT_INCOME_TOTAL",
            "AMT_CREDIT",
            "AMT_ANNUITY",
            "DAYS_BIRTH",
            "REGION_RATING_CLIENT_W_CITY",
            "REGION_POPULATION_RELATIVE",
        ],
    )
    prev = pd.read_csv(
        prev_path,
        usecols=[
            "SK_ID_PREV",
            "SK_ID_CURR",
            "NAME_CONTRACT_STATUS",
            "AMT_CREDIT",
            "CNT_PAYMENT",
            "DAYS_DECISION",
            "DAYS_TERMINATION",
        ],
    )
    inst = pd.read_csv(
        inst_path,
        usecols=[
            "SK_ID_PREV",
            "SK_ID_CURR",
            "DAYS_INSTALMENT",
            "DAYS_ENTRY_PAYMENT",
            "AMT_INSTALMENT",
            "AMT_PAYMENT",
        ],
    )

    print("2/5 Aggregating installment repayment behavior (zero future leakage)...")
    inst = inst[inst["DAYS_INSTALMENT"] <= 0].copy()
    days_late = np.where(
        inst["DAYS_ENTRY_PAYMENT"].isna(),
        np.where(inst["DAYS_INSTALMENT"] < -30, -inst["DAYS_INSTALMENT"], 0.0),
        np.maximum(0.0, inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]),
    )
    inst["days_late"] = np.clip(days_late, 0.0, 365.0)
    inst_agg = (
        inst.groupby("SK_ID_PREV", as_index=False)
        .agg(
            max_days_late=("days_late", "max"),
            sum_inst=("AMT_INSTALMENT", "sum"),
            sum_paid=("AMT_PAYMENT", "sum"),
        )
    )
    inst_agg["paid_ratio"] = np.where(inst_agg["sum_inst"] > 0, inst_agg["sum_paid"] / inst_agg["sum_inst"], 1.0)

    print("3/5 Building returning-borrower histories (n_closed >= 1)...")
    app_tenure = prev[prev["DAYS_DECISION"] < 0].groupby("SK_ID_CURR", as_index=False)["DAYS_DECISION"].min()
    app_tenure["months_on_app"] = np.clip(-app_tenure["DAYS_DECISION"] / 30.4375, 0.0, 120.0)

    prev = prev[
        (prev["NAME_CONTRACT_STATUS"] == "Approved")
        & (prev["AMT_CREDIT"] > 0)
        & (prev["DAYS_DECISION"] < 0)
    ].copy()
    prev = prev.merge(inst_agg, on="SK_ID_PREV", how="left")
    prev["max_days_late"] = prev["max_days_late"].fillna(0.0)
    prev["paid_ratio"] = prev["paid_ratio"].fillna(1.0)
    prev["sum_inst"] = prev["sum_inst"].fillna(0.0)

    is_terminated = prev["DAYS_TERMINATION"].notna() & (prev["DAYS_TERMINATION"] < 0)
    prev["is_written_off"] = (
        (is_terminated & (prev["sum_inst"] > 0) & (prev["paid_ratio"] < 0.70))
        | (~is_terminated & (prev["max_days_late"] >= 90.0))
    ).astype(np.float64)
    prev["is_closed"] = (is_terminated & (prev["is_written_off"] == 0.0)).astype(np.float64)
    prev["is_active"] = ((~is_terminated) & (prev["is_written_off"] == 0.0)).astype(np.float64)
    prev["active_amount"] = prev["AMT_CREDIT"] * prev["is_active"]

    hist_agg = (
        prev.groupby("SK_ID_CURR", as_index=False)
        .agg(
            n_closed=("is_closed", "sum"),
            n_active=("is_active", "sum"),
            n_written_off=("is_written_off", "sum"),
            max_days_late_ever=("max_days_late", "max"),
            mean_days_late=("max_days_late", "mean"),
            total_active_amount=("active_amount", "sum"),
            latest_prev_decision=("DAYS_DECISION", "max"),
        )
    )

    closed_only = prev[prev["is_closed"] == 1.0].sort_values(["SK_ID_CURR", "DAYS_DECISION"])
    last_closed = (
        closed_only.groupby("SK_ID_CURR", as_index=False)
        .last()[["SK_ID_CURR", "AMT_CREDIT", "max_days_late"]]
        .rename(columns={"AMT_CREDIT": "last_closed_amount", "max_days_late": "last_closed_days_late"})
    )

    df = app.merge(hist_agg, on="SK_ID_CURR", how="inner")
    df = df[df["n_closed"] >= 1.0].copy()
    df = df.merge(last_closed, on="SK_ID_CURR", how="inner")
    df = df.merge(app_tenure[["SK_ID_CURR", "months_on_app"]], on="SK_ID_CURR", how="left")
    df["months_on_app"] = df["months_on_app"].fillna(0.0)

    print("4/5 Constructing schema-native feature matrix (AMT_INCOME_TOTAL / 12)...")
    monthly_income = df["AMT_INCOME_TOTAL"].to_numpy(dtype=np.float64) / 12.0
    zero_income_flag = (monthly_income <= 0.0).astype(np.float64)
    safe_income = np.maximum(monthly_income, 1.0)

    offer_amt = df["AMT_CREDIT"].to_numpy(dtype=np.float64)
    annuity = df["AMT_ANNUITY"].to_numpy(dtype=np.float64)
    missing_ann = np.isnan(annuity) | (annuity <= 0.0)
    if np.any(missing_ann):
        annuity = np.where(
            missing_ann,
            [compute_emi(a, 12, MONTHLY_INTEREST_RATE) for a in offer_amt],
            annuity,
        )

    df["age_band_idx"] = map_age_band(-df["DAYS_BIRTH"].to_numpy(dtype=np.float64) / 365.25)
    df["city_tier"] = map_city_tier(
        df["REGION_RATING_CLIENT_W_CITY"].to_numpy(dtype=np.float64),
        df["REGION_POPULATION_RELATIVE"].to_numpy(dtype=np.float64),
    )
    df["zero_income_flag"] = zero_income_flag
    df["offer_to_income"] = np.where(
        zero_income_flag > 0.5,
        MAX_INCOME_RATIO,
        np.minimum(offer_amt / safe_income, MAX_INCOME_RATIO),
    )
    df["emi_to_income"] = np.where(
        zero_income_flag > 0.5,
        MAX_INCOME_RATIO,
        np.minimum(annuity / safe_income, MAX_INCOME_RATIO),
    )
    df["active_plus_offer_to_income"] = np.where(
        zero_income_flag > 0.5,
        MAX_INCOME_RATIO,
        np.minimum((df["total_active_amount"].to_numpy(dtype=np.float64) + offer_amt) / safe_income, MAX_INCOME_RATIO),
    )
    df["offer_to_last_closed"] = np.minimum(
        offer_amt / np.maximum(df["last_closed_amount"].to_numpy(dtype=np.float64), 1.0),
        MAX_STEP_RATIO,
    )
    print(f"Returning borrowers: {len(df):,} | Base default rate: {df['TARGET'].mean():.4f}")
    return df


def fit_domain_recalibration(
    booster: lgb.Booster,
    platt: LogisticRegression,
    seed: int = 42,
) -> dict:
    """Fit a strictly monotonic logistic domain-adaptation layer from Home Credit log-odds
    to PS-03 short-tenure micro-credit using ONLY simulator.py's training split (seed=42).
    """
    print("5/5 Fitting monotonic domain-shift calibration on simulator train cohort (seed=42)...")
    train_cases = generate_cohort(n=3000, seed=seed, prefix="TRN")
    rng = np.random.default_rng(seed)

    hc_rows = []
    dom_rows = []
    labels = []

    for b in train_cases:
        if float(b["profile"].get("declared_income", 0.0)) <= 0.0:
            continue
        if any(l.get("status") == "written_off" for l in b["history"]):
            continue
        req = float(b["request"]["amount"])
        ten = int(b["request"]["tenure_months"])
        repays_up_to = float(b["truth"]["repays_up_to"])

        # Uniform counter-offers in [0.25R, R] plus exact R
        offers = list(rng.uniform(0.25 * req, req, size=6)) + [req]
        for amt in offers:
            hc_rows.append(extract_hc_features(b, amt, ten))
            dom_rows.append(extract_domain_features(b, amt, ten))
            labels.append(1.0 if amt > repays_up_to else 0.0)

    X_hc = np.asarray(hc_rows, dtype=np.float64)
    raw_p = np.clip(booster.predict(X_hc, raw_score=False), 1e-6, 1.0 - 1e-6)
    hc_logits = np.log(raw_p / (1.0 - raw_p)).reshape(-1, 1)
    cal_p = np.clip(platt.predict_proba(hc_logits)[:, 1], 1e-6, 1.0 - 1e-6)
    cal_hc_logit = np.log(cal_p / (1.0 - cal_p))

    X_dom = np.asarray(dom_rows, dtype=np.float64)
    # Design matrix: [hc_logit_centered, max_util, cf_util, tr_util, active_debt_to_income,
    #                 has_active, max_days_late, n_closed, months_on_app, city_tier_centered]
    # Center hc_logit around its train mean so intercept reflects clean baseline prior
    hc_mean = float(np.mean(cal_hc_logit))
    X_design = np.column_stack([cal_hc_logit - hc_mean, X_dom])
    y = np.asarray(labels, dtype=np.float64)

    # Monotonic bounds:
    #   w[0] (hc_logit): >= 0.35 (ensures real Home Credit LightGBM contributes actively)
    #   w[1..6] (max_util, cf_util, tr_util, active_debt_to_income, has_active, max_days_late): >= 0.0
    #   w[7..8] (n_closed, months_on_app): <= 0.0
    #   w[9] (city_tier_centered): >= 0.0
    bounds = [
        (0.35, 3.0),   # hc_logit
        (0.0, 15.0),   # max_util
        (0.0, 15.0),   # cf_util
        (0.0, 15.0),   # tr_util
        (0.0, 10.0),   # active_debt_to_income
        (0.0, 10.0),   # has_active
        (0.0, 10.0),   # max_days_late
        (-5.0, 0.0),   # n_closed
        (-5.0, 0.0),   # months_on_app
        (0.0, 3.0),    # city_tier_centered
        (-20.0, 5.0),  # intercept
    ]

    l2 = 1e-3
    def nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w, b0 = params[:-1], params[-1]
        z = X_design @ w + b0
        p = expit(z)
        eps = 1e-9
        loss = -np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps)) + 0.5 * l2 * np.sum(w ** 2)
        err = (p - y) / len(y)
        grad_w = X_design.T @ err + l2 * w
        grad_b = float(np.sum(err))
        return float(loss), np.append(grad_w, grad_b)

    init = np.zeros(X_design.shape[1] + 1, dtype=np.float64)
    init[0] = 0.5
    init[-1] = -4.0
    res = minimize(nll_and_grad, init, jac=True, method="L-BFGS-B", bounds=bounds)
    assert res.success, f"Domain calibration optimization failed: {res.message}"

    w_fit = res.x[:-1]
    b_fit = float(res.x[-1])
    p_fit = expit(X_design @ w_fit + b_fit)
    print(
        f"Domain calibration (n={len(y):,}) -> AUC={roc_auc_score(y, p_fit):.4f}, "
        f"Brier={brier_score_loss(y, p_fit):.5f}, w_hc_logit={w_fit[0]:.3f}"
    )
    return {
        "hc_logit_mean": hc_mean,
        "weights": w_fit.tolist(),
        "intercept": b_fit,
        "train_auc": float(roc_auc_score(y, p_fit)),
        "train_brier": float(brier_score_loss(y, p_fit)),
    }


def save_calibration_plot(y_test: np.ndarray, preds_dict: dict[str, np.ndarray], out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    for label, p in preds_dict.items():
        bins = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (p >= lo) & (p <= hi if hi == bins[-1] else p < hi)
            if np.sum(mask) >= 30:
                xs.append(float(np.mean(p[mask])))
                ys.append(float(np.mean(y_test[mask])))
        ax.plot(xs, ys, marker="o", lw=2, label=f"{label} (Brier={brier_score_loss(y_test, p):.4f})")
    ax.set_title("Home Credit Reliability Diagram (Deciles)")
    ax.set_xlabel("Predicted PD")
    ax.set_ylabel("Observed Default Rate")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    edges = np.linspace(0.0, 0.20, 11)
    ax.plot([0, 0.20], [0, 0.20], "k--", lw=1, label="Perfect calibration")
    ax.axvline(0.05 / 0.55, color="red", linestyle=":", lw=1.5, label="Breakeven PD (9.09%)")
    for label, p in preds_dict.items():
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (p >= lo) & (p < hi if hi < 0.20 else p <= hi)
            if np.sum(mask) >= 30:
                xs.append(float(np.mean(p[mask])))
                ys.append(float(np.mean(y_test[mask])))
        ax.plot(xs, ys, marker="o", lw=2, label=f"{label} (ECE_20={low_zone_ece(y_test, p):.4f})")
    ax.set_title("Critical Decision Zone (0%–20% PD)")
    ax.set_xlabel("Predicted PD")
    ax.set_ylabel("Observed Default Rate")
    ax.set_xlim(0.0, 0.20)
    ax.set_ylim(0.0, 0.25)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_monotonicity_plot(sample_path: str, out_path: str) -> None:
    with open(sample_path, encoding="utf-8") as f:
        borrowers = [json.loads(line) for line in f if line.strip()]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    amounts = np.linspace(2000, 35000, 34)
    for b in borrowers:
        probs = [predict_default_prob(b, float(a), int(b["request"]["tenure_months"])) for a in amounts]
        diffs = np.diff(probs)
        assert np.all(diffs >= -1e-9), f"Monotonicity violated for {b['case_id']}: min diff={diffs.min()}"
        ax.plot(amounts, np.array(probs) * 100.0, lw=2, label=b["case_id"])

    ax.axhline((0.05 / 0.55) * 100.0, color="red", linestyle=":", lw=1.5, label="Breakeven PD (9.09%)")
    ax.set_title("Monotonicity Check: Predicted PD vs. Offer Amount (Sample Borrowers)")
    ax.set_xlabel("Candidate Offer Amount (Rs)")
    ax.set_ylabel("Calibrated Default Probability (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/Users/ayushraj/Downloads")
    args = ap.parse_args()

    df = build_home_credit_dataset(args.data_dir)
    df = df.sort_values(["latest_prev_decision", "SK_ID_CURR"]).reset_index(drop=True)
    n = len(df)
    i_train_end = int(0.60 * n)
    i_cal_end = int(0.80 * n)

    X_all = df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y_all = df["TARGET"].to_numpy(dtype=np.int32)

    X_train_full, y_train_full = X_all[:i_train_end], y_all[:i_train_end]
    i_es = int(0.90 * len(X_train_full))
    X_tr, y_tr = X_train_full[:i_es], y_train_full[:i_es]
    X_es, y_es = X_train_full[i_es:], y_train_full[i_es:]
    X_cal, y_cal = X_all[i_train_end:i_cal_end], y_all[i_train_end:i_cal_end]
    X_test, y_test = X_all[i_cal_end:], y_all[i_cal_end:]

    model = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=150,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        monotone_constraints=list(MONOTONE_CONSTRAINTS),
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_es, y_es)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    raw_cal = np.clip(model.predict_proba(X_cal)[:, 1], 1e-6, 1.0 - 1e-6)
    raw_test = np.clip(model.predict_proba(X_test)[:, 1], 1e-6, 1.0 - 1e-6)

    cal_logits = np.log(raw_cal / (1.0 - raw_cal)).reshape(-1, 1)
    test_logits = np.log(raw_test / (1.0 - raw_test)).reshape(-1, 1)
    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500, random_state=42)
    platt.fit(cal_logits, y_cal)
    platt_test = np.clip(platt.predict_proba(test_logits)[:, 1], 0.0, 1.0)

    hc_metrics = {
        "n_returning_borrowers": int(n),
        "train_rows": int(len(X_tr)),
        "early_stop_rows": int(len(X_es)),
        "cal_rows": int(len(X_cal)),
        "test_rows": int(len(X_test)),
        "test_base_default_rate": float(np.mean(y_test)),
        "lgbm_best_iteration": int(model.best_iteration_),
        "raw_test": {
            "roc_auc": float(roc_auc_score(y_test, raw_test)),
            "brier_score": float(brier_score_loss(y_test, raw_test)),
            "log_loss": float(log_loss(y_test, np.clip(raw_test, 1e-6, 1.0 - 1e-6))),
            "ece_10bin": expected_calibration_error(y_test, raw_test, n_bins=10),
            "ece_0_20_zone": low_zone_ece(y_test, raw_test),
        },
        "platt_test": {
            "roc_auc": float(roc_auc_score(y_test, platt_test)),
            "brier_score": float(brier_score_loss(y_test, platt_test)),
            "log_loss": float(log_loss(y_test, np.clip(platt_test, 1e-6, 1.0 - 1e-6))),
            "ece_10bin": expected_calibration_error(y_test, platt_test, n_bins=10),
            "ece_0_20_zone": low_zone_ece(y_test, platt_test),
        },
    }
    print(
        f"Home Credit Test -> AUC={hc_metrics['platt_test']['roc_auc']:.4f}, "
        f"Brier={hc_metrics['platt_test']['brier_score']:.5f}, "
        f"ECE(0-20%)={hc_metrics['platt_test']['ece_0_20_zone']:.5f}"
    )

    domain_cal = fit_domain_recalibration(model.booster_, platt, seed=42)

    models_dir = os.path.join(REPO_DIR, "models")
    artifacts_dir = os.path.join(REPO_DIR, "training", "artifacts")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(artifacts_dir, exist_ok=True)

    # Save booster string + lightweight coefficients (fast load, zero sklearn overhead at inference)
    model_path = os.path.join(models_dir, "risk_model.joblib")
    bundle = {
        "booster_str": model.booster_.model_to_string(),
        "platt_coef": float(platt.coef_[0][0]),
        "platt_intercept": float(platt.intercept_[0]),
        "domain_calibration": domain_cal,
        "feature_names": FEATURE_NAMES,
        "monotone_constraints": MONOTONE_CONSTRAINTS,
        "monthly_interest_rate": MONTHLY_INTEREST_RATE,
        "hc_metrics": hc_metrics,
    }
    joblib.dump(bundle, model_path, compress=3)
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"Saved {model_path} ({size_mb:.2f} MB)")

    save_calibration_plot(
        y_test,
        {"Uncalibrated LGBM": raw_test, "Platt (Sigmoid)": platt_test},
        os.path.join(artifacts_dir, "calibration_reliability.png"),
    )

    sample_path = os.path.join(os.path.dirname(REPO_DIR), "ps03-the-second-loan", "sample", "borrowers.jsonl")
    if os.path.isfile(sample_path):
        save_monotonicity_plot(sample_path, os.path.join(artifacts_dir, "monotonicity_check.png"))

    with open(os.path.join(artifacts_dir, "metrics_risk_model.json"), "w", encoding="utf-8") as f:
        json.dump({"home_credit": hc_metrics, "domain_calibration": domain_cal}, f, indent=2)


if __name__ == "__main__":
    main()
