#!/usr/bin/env python3
"""Synthetic fairness audit controlling for risk deciles in PS-03."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


def estimate_risk_score(borrower: dict[str, Any]) -> float:
    """Estimate a 0..1 default risk score from allowed non-sensitive fields only.

    Higher score means higher expected repayment risk.
    """
    profile = borrower.get("profile", {})
    history = borrower.get("history", [])
    request = borrower.get("request", {})

    months_on_app = float(profile.get("months_on_app", 0))
    income = max(float(profile.get("declared_income", 0)), 1.0)
    req_amount = float(request.get("amount", 0))
    req_tenure = max(float(request.get("tenure_months", 1)), 1.0)

    closed_loans = [h for h in history if h.get("status") == "closed"]
    active_loans = [h for h in history if h.get("status") == "active"]
    written_off_loans = [h for h in history if h.get("status") == "written_off"]

    max_late = max((float(h.get("max_days_late", 0)) for h in history), default=0.0)
    last_closed_amt = 0.0
    if closed_loans:
        latest = max(closed_loans, key=lambda h: h.get("disbursed_on") or "")
        last_closed_amt = float(latest.get("amount", 0))

    monthly_emi_est = req_amount / req_tenure
    emi_to_income = monthly_emi_est / income

    jump_ratio = 0.0
    if last_closed_amt > 0:
        jump_ratio = max(0.0, (req_amount - last_closed_amt) / last_closed_amt)

    raw = (
        0.12
        + 0.35 * min(max_late / 30.0, 1.5)
        + 0.25 * len(active_loans)
        + 0.45 * len(written_off_loans)
        + 0.20 * min(emi_to_income, 1.0)
        + 0.12 * min(jump_ratio, 2.0)
        - 0.10 * min(months_on_app / 24.0, 1.0)
    )
    return float(max(0.01, min(0.99, raw)))


def sample_offer(risk_score: float, req_amount: int, last_closed_amt: int, rng: random.Random) -> int:
    """Simple policy rule used to test fairness across deciles."""
    adj_risk = max(0.0, min(1.0, risk_score + rng.uniform(-0.04, 0.04)))
    if adj_risk >= 0.55:
        return 0
    if adj_risk >= 0.32:
        base = last_closed_amt * 1.2 if last_closed_amt > 0 else req_amount * 0.5
        return int(round(min(req_amount, max(1000, base)) / 500.0) * 500)
    base = last_closed_amt * 2.0 if last_closed_amt > 0 else req_amount
    return int(round(min(req_amount, max(1000, base)) / 500.0) * 500)


def generate_synthetic_cohort(n: int = 400, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic borrower set plus separate fairness audit attributes."""
    rng = random.Random(seed)
    age_bands = ["18-24", "25-34", "35-44", "45-54", "55+"]
    genders = ["Female", "Male"]
    regions = ["North", "South", "East", "West"]

    rows: list[dict[str, Any]] = []
    for i in range(n):
        city_tier = rng.choices([1, 2, 3, 4], weights=[0.2, 0.3, 0.3, 0.2])[0]
        months_on_app = rng.randint(2, 30)
        income = rng.choice([12000, 18000, 22000, 28000, 38000, 50000])
        first_amt = rng.choice([3000, 5000, 8000, 10000, 15000])
        late_days = rng.choices([0, 2, 6, 14, 24], weights=[0.55, 0.15, 0.15, 0.10, 0.05])[0]
        has_active = rng.random() < 0.18

        history = [
            {
                "amount": first_amt,
                "tenure_months": 3,
                "disbursed_on": "2026-01-10",
                "closed_on": "2026-04-10",
                "max_days_late": late_days,
                "status": "closed",
            }
        ]
        if has_active:
            history.append(
                {
                    "amount": int(first_amt * 1.2),
                    "tenure_months": 6,
                    "disbursed_on": "2026-06-01",
                    "closed_on": None,
                    "max_days_late": 0,
                    "status": "active",
                }
            )

        req_amt = int(round(rng.uniform(first_amt, first_amt * 2.5) / 500.0) * 500)
        req_ten = rng.choice([3, 6, 9])

        borrower = {
            "case_id": f"SYN-{i+1:03d}",
            "profile": {
                "age_band": rng.choice(age_bands),
                "city_tier": city_tier,
                "months_on_app": months_on_app,
                "declared_income": income,
            },
            "history": history,
            "request": {"amount": req_amt, "tenure_months": req_ten},
        }

        risk = estimate_risk_score(borrower)
        offer = sample_offer(risk, req_amt, first_amt, rng)

        synth_gender = rng.choice(genders)
        synth_region = rng.choice(regions)

        rows.append(
            {
                "case_id": borrower["case_id"],
                "risk_score": risk,
                "offer_amount": offer,
                "approved": 1 if offer > 0 else 0,
                "synth_gender": synth_gender,
                "synth_region": synth_region,
                "city_tier": city_tier,
            }
        )

    df = pd.DataFrame(rows)
    df["risk_decile"] = pd.qcut(df["risk_score"], q=10, labels=[f"D{k}" for k in range(1, 11)], duplicates="drop")
    return df


def make_charts(df: pd.DataFrame, out_dir: Path) -> None:
    """Save clean fairness charts controlling for risk deciles."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=160)
    piv_g = df.pivot_table(index="risk_decile", columns="synth_gender", values="approved", aggfunc="mean", observed=False)
    piv_g.plot(kind="bar", ax=ax, width=0.75)
    ax.set_title("Approval Rate by Synthetic Gender Across Risk Deciles (D1=Lowest Risk, D10=Highest)")
    ax.set_xlabel("Risk Decile")
    ax.set_ylabel("Approval Rate")
    ax.set_ylim(0, 1.08)
    ax.legend(title="Synthetic Gender")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_dir / "fairness_by_gender_decile.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=160)
    piv_r = df.pivot_table(index="risk_decile", columns="synth_region", values="offer_amount", aggfunc="mean", observed=False)
    piv_r.plot(kind="line", marker="o", ax=ax)
    ax.set_title("Average Offer Amount (INR) by Synthetic Region Within Each Risk Decile")
    ax.set_xlabel("Risk Decile")
    ax.set_ylabel("Mean Offer Amount (INR)")
    ax.legend(title="Synthetic Region")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_dir / "fairness_by_region_decile.png")
    plt.close(fig)


def main() -> None:
    df = generate_synthetic_cohort(n=400, seed=42)
    out_dir = Path("fairness_charts")
    make_charts(df, out_dir)

    gender_gaps = (
        df.groupby(["risk_decile", "synth_gender"], observed=False)["approved"]
        .mean()
        .unstack()
        .assign(gap=lambda x: (x.max(axis=1) - x.min(axis=1)).abs())["gap"]
    )
    region_gaps = (
        df.groupby(["risk_decile", "synth_region"], observed=False)["offer_amount"]
        .mean()
        .unstack()
        .assign(gap=lambda x: (x.max(axis=1) - x.min(axis=1)).abs())["gap"]
    )

    print("Saved charts to:", out_dir.resolve())
    print("\nMax within-decile approval rate gap (by synthetic gender):", round(float(gender_gaps.max()), 3))
    print("Max within-decile mean offer gap (by synthetic region):", round(float(region_gaps.max()), 1))


if __name__ == "__main__":
    main()
