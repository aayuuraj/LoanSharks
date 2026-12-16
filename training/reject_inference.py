#!/usr/bin/env python3
"""Lending Club Accepted vs. Rejected selection-bias and reject-inference analysis.

Writes:
  - training/artifacts/reject_inference_shift.png
  - training/artifacts/reject_inference_summary.json
"""
from __future__ import annotations

import argparse
import json
import os

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import brier_score_loss, roc_auc_score

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_emp_length(series: pd.Series) -> np.ndarray:
    s = series.fillna("").astype(str).str.strip().str.lower()
    out = np.full(len(s), -1.0, dtype=np.float64)
    out[s.str.contains(r"<\s*1", regex=True)] = 0.5
    out[s.str.contains(r"10\+", regex=True)] = 10.0
    digits = s.str.extract(r"(\d+)", expand=False)
    num = pd.to_numeric(digits, errors="coerce")
    mask = num.notna() & (out < 0)
    out[mask] = np.clip(num[mask].to_numpy(dtype=np.float64), 0.0, 10.0)
    return out


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 50 or len(actual) < 50:
        return 0.0
    qs = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(expected, qs))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_cnt, _ = np.histogram(expected, bins=edges)
    a_cnt, _ = np.histogram(actual, bins=edges)
    e_pct = np.clip(e_cnt / max(len(expected), 1), 1e-4, 1.0)
    a_pct = np.clip(a_cnt / max(len(actual), 1), 1e-4, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def sample_lending_club(data_dir: str, max_acc: int = 250_000, max_rej: int = 250_000) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    acc_path = os.path.join(data_dir, "accepted_2007_to_2018Q4.csv")
    rej_path = os.path.join(data_dir, "rejected_2007_to_2018Q4.csv")

    print("1/4 Streaming Lending Club accepted & rejected files...")
    acc_cols = ["loan_amnt", "dti", "fico_range_low", "fico_range_high", "emp_length", "issue_d", "loan_status"]
    acc_chunks = []
    total_acc = 0
    resolved_statuses = {"Fully Paid", "Charged Off", "Default"}
    bad_statuses = {"Charged Off", "Default"}

    for chunk in pd.read_csv(acc_path, usecols=acc_cols, chunksize=200_000, low_memory=False):
        total_acc += len(chunk)
        chunk = chunk[chunk["loan_status"].isin(resolved_statuses)].copy()
        if chunk.empty:
            continue
        take = max(1, int(len(chunk) * 0.25))
        acc_chunks.append(chunk.sample(n=min(take, len(chunk)), random_state=42))

    acc = pd.concat(acc_chunks, ignore_index=True)
    if len(acc) > max_acc:
        acc = acc.sample(n=max_acc, random_state=42).reset_index(drop=True)

    acc_df = pd.DataFrame({
        "amount": pd.to_numeric(acc["loan_amnt"], errors="coerce"),
        "dti": np.clip(pd.to_numeric(acc["dti"], errors="coerce"), 0.0, 100.0),
        "risk_score": 0.5 * (
            pd.to_numeric(acc["fico_range_low"], errors="coerce")
            + pd.to_numeric(acc["fico_range_high"], errors="coerce")
        ),
        "emp_years": parse_emp_length(acc["emp_length"]),
        "year": pd.to_datetime(acc["issue_d"], format="%b-%Y", errors="coerce").dt.year,
        "default": acc["loan_status"].isin(bad_statuses).astype(np.int32),
        "accepted": 1,
    })

    rej_cols = ["Amount Requested", "Debt-To-Income Ratio", "Risk_Score", "Employment Length", "Application Date"]
    rej_chunks = []
    total_rej = 0
    for chunk in pd.read_csv(rej_path, usecols=rej_cols, chunksize=500_000, low_memory=False):
        total_rej += len(chunk)
        take = max(1, int(len(chunk) * 0.02))
        rej_chunks.append(chunk.sample(n=min(take, len(chunk)), random_state=42))

    rej = pd.concat(rej_chunks, ignore_index=True)
    if len(rej) > max_rej:
        rej = rej.sample(n=max_rej, random_state=42).reset_index(drop=True)

    dti_clean = rej["Debt-To-Income Ratio"].astype(str).str.replace("%", "", regex=False)
    rej_df = pd.DataFrame({
        "amount": pd.to_numeric(rej["Amount Requested"], errors="coerce"),
        "dti": np.clip(pd.to_numeric(dti_clean, errors="coerce"), 0.0, 100.0),
        "risk_score": pd.to_numeric(rej["Risk_Score"], errors="coerce"),
        "emp_years": parse_emp_length(rej["Employment Length"]),
        "year": pd.to_datetime(rej["Application Date"], errors="coerce").dt.year,
        "default": np.nan,
        "accepted": 0,
    })

    counts = {
        "total_accepted_rows": int(total_acc),
        "total_rejected_rows": int(total_rej),
        "overall_acceptance_rate": float(total_acc / max(total_acc + total_rej, 1)),
        "sampled_accepted_resolved": int(len(acc_df)),
        "sampled_rejected": int(len(rej_df)),
    }
    return acc_df, rej_df, counts


def run_reject_inference(acc_df: pd.DataFrame, rej_df: pd.DataFrame, counts: dict, artifacts_dir: str) -> None:
    feats = ["amount", "dti", "risk_score", "emp_years"]

    print("2/4 Quantifying Accepted vs. Rejected distribution shift...")
    shift_stats = {}
    for f in feats:
        a_vals = acc_df[f].dropna().to_numpy(dtype=np.float64)
        r_vals = rej_df[f].dropna().to_numpy(dtype=np.float64)
        ks_stat, _ = ks_2samp(a_vals[:50_000], r_vals[:50_000])
        shift_stats[f] = {
            "accepted_mean": float(np.mean(a_vals)),
            "accepted_median": float(np.median(a_vals)),
            "rejected_mean": float(np.mean(r_vals)),
            "rejected_median": float(np.median(r_vals)),
            "psi": compute_psi(a_vals, r_vals),
            "ks_stat": float(ks_stat),
            "rejected_missing_rate": float(rej_df[f].isna().mean()),
        }

    acc_valid = acc_df.dropna(subset=["year", "amount", "dti"]).copy()
    rej_valid = rej_df.dropna(subset=["year", "amount", "dti"]).copy()

    train_acc = acc_valid[acc_valid["year"] <= 2015].copy()
    test_acc = acc_valid[acc_valid["year"] >= 2016].copy()
    train_rej = rej_valid[rej_valid["year"] <= 2015].copy()
    test_rej = rej_valid[rej_valid["year"] >= 2016].copy()

    print("3/4 Fitting approval propensity model & comparing Naive / IPW / Parceling...")
    prop_df = pd.concat([train_acc[feats + ["accepted"]], train_rej[feats + ["accepted"]]], ignore_index=True)
    w_acc_pop = counts["total_accepted_rows"] / max(len(train_acc), 1)
    w_rej_pop = counts["total_rejected_rows"] / max(len(train_rej), 1)
    prop_w = np.where(prop_df["accepted"].to_numpy() == 1, w_acc_pop, w_rej_pop)

    prop_model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=1, verbose=-1)
    prop_model.fit(prop_df[feats], prop_df["accepted"], sample_weight=prop_w)

    e_train_acc = np.clip(prop_model.predict_proba(train_acc[feats])[:, 1], 0.02, 1.0)
    ipw_weights = np.clip(1.0 / e_train_acc, 1.0, 20.0)

    m_naive = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.04, num_leaves=31, random_state=42, n_jobs=1, verbose=-1)
    m_naive.fit(train_acc[feats], train_acc["default"])

    m_ipw = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.04, num_leaves=31, random_state=42, n_jobs=1, verbose=-1)
    m_ipw.fit(train_acc[feats], train_acc["default"], sample_weight=ipw_weights)

    p_rej_naive = m_naive.predict_proba(train_rej[feats])[:, 1]
    p_rej_stress = np.clip(1.5 * p_rej_naive, 0.05, 0.90)

    X_parcel = pd.concat([train_acc[feats], train_rej[feats], train_rej[feats]], ignore_index=True)
    y_parcel = np.concatenate([
        train_acc["default"].to_numpy(),
        np.ones(len(train_rej), dtype=np.int32),
        np.zeros(len(train_rej), dtype=np.int32),
    ])
    rej_scale = 0.5 * (len(train_acc) / max(len(train_rej), 1))
    w_parcel = np.concatenate([
        np.ones(len(train_acc), dtype=np.float64),
        p_rej_stress * rej_scale,
        (1.0 - p_rej_stress) * rej_scale,
    ])
    m_parcel = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.04, num_leaves=31, random_state=42, n_jobs=1, verbose=-1)
    m_parcel.fit(X_parcel, y_parcel, sample_weight=w_parcel)

    y_oot = test_acc["default"].to_numpy()
    p_oot_naive = m_naive.predict_proba(test_acc[feats])[:, 1]
    p_oot_ipw = m_ipw.predict_proba(test_acc[feats])[:, 1]
    p_oot_parcel = m_parcel.predict_proba(test_acc[feats])[:, 1]

    p_rej_oot_naive = m_naive.predict_proba(test_rej[feats])[:, 1]
    p_rej_oot_ipw = m_ipw.predict_proba(test_rej[feats])[:, 1]
    p_rej_oot_parcel = m_parcel.predict_proba(test_rej[feats])[:, 1]

    e_oot_acc = prop_model.predict_proba(test_acc[feats])[:, 1]
    low_prop_mask = e_oot_acc <= np.quantile(e_oot_acc, 0.20)

    summary = {
        "counts": counts,
        "distribution_shift": shift_stats,
        "oot_accepted_eval": {
            "n_test_accepted": int(len(test_acc)),
            "observed_default_rate": float(np.mean(y_oot)),
            "naive": {
                "auc": float(roc_auc_score(y_oot, p_oot_naive)),
                "brier": float(brier_score_loss(y_oot, p_oot_naive)),
                "mean_pd_all": float(np.mean(p_oot_naive)),
                "mean_pd_low_propensity": float(np.mean(p_oot_naive[low_prop_mask])),
                "observed_dr_low_propensity": float(np.mean(y_oot[low_prop_mask])),
            },
            "ipw": {
                "auc": float(roc_auc_score(y_oot, p_oot_ipw)),
                "brier": float(brier_score_loss(y_oot, p_oot_ipw)),
                "mean_pd_all": float(np.mean(p_oot_ipw)),
                "mean_pd_low_propensity": float(np.mean(p_oot_ipw[low_prop_mask])),
                "observed_dr_low_propensity": float(np.mean(y_oot[low_prop_mask])),
            },
            "parceling_1_5x": {
                "auc": float(roc_auc_score(y_oot, p_oot_parcel)),
                "brier": float(brier_score_loss(y_oot, p_oot_parcel)),
                "mean_pd_all": float(np.mean(p_oot_parcel)),
                "mean_pd_low_propensity": float(np.mean(p_oot_parcel[low_prop_mask])),
                "observed_dr_low_propensity": float(np.mean(y_oot[low_prop_mask])),
            },
        },
        "oot_rejected_pd_shift": {
            "n_test_rejected": int(len(test_rej)),
            "naive_mean_pd": float(np.mean(p_rej_oot_naive)),
            "ipw_mean_pd": float(np.mean(p_rej_oot_ipw)),
            "parceling_mean_pd": float(np.mean(p_rej_oot_parcel)),
        },
        "honest_limitations": (
            "Lending Club rejected loans have no observed repayment outcomes (Missing Not At Random). "
            "IPW assumes positivity and ignorability given observed features (amount, DTI, FICO/Risk_Score, emp_length), "
            "while parceling relies on an untestable stress multiplier (1.5x). Without external credit-bureau "
            "through-the-door performance, reject inference yields sensitivity bounds rather than exact ground-truth PD "
            "in low-propensity segments."
        ),
    }

    print("4/4 Saving plots & summary JSON...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    ax = axes[0]
    a_dti = acc_valid["dti"].clip(0, 60)
    r_dti = rej_valid["dti"].clip(0, 60)
    ax.hist(a_dti, bins=30, density=True, alpha=0.55, label=f"Accepted (med={a_dti.median():.1f}%)")
    ax.hist(r_dti, bins=30, density=True, alpha=0.55, label=f"Rejected (med={r_dti.median():.1f}%)")
    ax.set_title("Selection Bias: DTI Distribution")
    ax.set_xlabel("Debt-to-Income Ratio (%)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    a_fico = acc_valid["risk_score"].dropna().clip(450, 850)
    r_fico = rej_valid["risk_score"].dropna().clip(450, 850)
    ax.hist(a_fico, bins=30, density=True, alpha=0.55, label=f"Accepted (med={a_fico.median():.0f})")
    ax.hist(r_fico, bins=30, density=True, alpha=0.55, label=f"Rejected (med={r_fico.median():.0f})")
    ax.set_title("Selection Bias: Credit Score Shift")
    ax.set_xlabel("FICO / Risk Score")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[2]
    labels = ["OOT Accepted\n(All)", "OOT Accepted\n(Low Propensity)", "OOT Rejected\n(Unobserved)"]
    naive_bars = [
        summary["oot_accepted_eval"]["naive"]["mean_pd_all"] * 100,
        summary["oot_accepted_eval"]["naive"]["mean_pd_low_propensity"] * 100,
        summary["oot_rejected_pd_shift"]["naive_mean_pd"] * 100,
    ]
    ipw_bars = [
        summary["oot_accepted_eval"]["ipw"]["mean_pd_all"] * 100,
        summary["oot_accepted_eval"]["ipw"]["mean_pd_low_propensity"] * 100,
        summary["oot_rejected_pd_shift"]["ipw_mean_pd"] * 100,
    ]
    parcel_bars = [
        summary["oot_accepted_eval"]["parceling_1_5x"]["mean_pd_all"] * 100,
        summary["oot_accepted_eval"]["parceling_1_5x"]["mean_pd_low_propensity"] * 100,
        summary["oot_rejected_pd_shift"]["parceling_mean_pd"] * 100,
    ]
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, naive_bars, width=w, label="Naive (Accepted-only)")
    ax.bar(x, ipw_bars, width=w, label="IPW Reweighted")
    ax.bar(x + w, parcel_bars, width=w, label="Fuzzy Parceling (1.5x)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Mean Predicted PD (%)")
    ax.set_title("Reject Inference Sensitivity Bounds")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(os.path.join(artifacts_dir, "reject_inference_shift.png"), dpi=180)
    plt.close(fig)

    with open(os.path.join(artifacts_dir, "reject_inference_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Saved training/artifacts/reject_inference_shift.png and reject_inference_summary.json!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/Users/ayushraj/Downloads")
    args = ap.parse_args()

    artifacts_dir = os.path.join(REPO_DIR, "training", "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)
    acc_df, rej_df, counts = sample_lending_club(args.data_dir)
    run_reject_inference(acc_df, rej_df, counts, artifacts_dir)


if __name__ == "__main__":
    main()
