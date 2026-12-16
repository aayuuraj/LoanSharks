"""Offline Borrower-Choice Simulator for PS-03 The Second Loan.

Generates a 3,000-borrower training cohort (seed=42) and a 2,000-borrower held-out
test cohort (seed=99) with realistic Indian small-ticket profiles and structural
ground truth. Tunes Policy 2's Lagrange multiplier mu (targeting <= 3.5% loss rate),
trains Policy 3 (Disjoint LinUCB) strictly on the train split, evaluates all
policies out-of-sample on the held-out test split plus 4 shifted regimes (including
a Clean Portfolio regime where P_ladder > 0), logs score_decline_all and
oracle_capture_pct, and exports CSVs, PNG charts/tables, and frozen model parameters.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from policies import (
    LinUCBPolicy,
    policy_ladder,
    policy_lagrangian,
)

AGE_BANDS = ("18-24", "25-34", "35-44", "45-54", "55+")
AGE_PROBS = (0.18, 0.38, 0.25, 0.13, 0.06)
CITY_TIERS = (1, 2, 3, 4)
CITY_PROBS = (0.20, 0.30, 0.32, 0.18)
TENURE_CHOICES = (3, 4, 6, 9, 12)


def outcome_ps03(offer: float, truth: dict) -> float:
    if offer <= 0 or offer < truth["accepts_from"]:
        return 0.0
    if offer <= truth["repays_up_to"]:
        return 0.05 * offer
    return -0.50 * offer


def compute_metrics(cases: list[dict], offers: list[int]) -> dict:
    """Compute official PS-03 score, decline-all floor, oracle capture, and portfolio risk metrics."""
    pt = 0.0
    pl = 0.0
    po = 0.0
    total_disbursed = 0.0
    total_default_losses = 0.0
    approved = 0
    accepted = 0
    defaulted = 0

    for c, offer in zip(cases, offers):
        tr = c["truth"]
        pt += outcome_ps03(offer, tr)

        lad_amt, _, _ = policy_ladder(c)
        pl += outcome_ps03(lad_amt, tr)

        oracle_amt = tr["repays_up_to"] if tr["repays_up_to"] >= tr["accepts_from"] else 0.0
        po += outcome_ps03(oracle_amt, tr)

        if offer > 0:
            approved += 1
            if offer >= tr["accepts_from"]:
                accepted += 1
                total_disbursed += offer
                if offer > tr["repays_up_to"]:
                    defaulted += 1
                    total_default_losses += 0.50 * offer

    n = len(cases)
    if po - pl <= 0:
        score = 100.0 if pt >= pl else 0.0
        score_decline_all = 100.0 if 0.0 >= pl else 0.0
    else:
        score = 100.0 * min(1.0, max(0.0, (pt - pl) / (po - pl)))
        score_decline_all = 100.0 * min(1.0, max(0.0, (0.0 - pl) / (po - pl)))

    loss_rate = (total_default_losses / total_disbursed) if total_disbursed > 0 else 0.0
    oracle_capture = (100.0 * pt / po) if po > 0 else 0.0
    return {
        "net_profit": round(pt, 2),
        "ladder_profit": round(pl, 2),
        "oracle_profit": round(po, 2),
        "score_ps03": round(score, 2),
        "score_decline_all": round(score_decline_all, 2),
        "oracle_capture_pct": round(oracle_capture, 2),
        "loss_rate_pct": round(100.0 * loss_rate, 3),
        "approval_rate_pct": round(100.0 * approved / n, 2),
        "acceptance_rate_pct": round(100.0 * accepted / max(1, approved), 2),
        "default_rate_pct": round(100.0 * defaulted / max(1, accepted), 2),
        "total_disbursed": round(total_disbursed, 2),
        "total_default_losses": round(total_default_losses, 2),
    }


def generate_cohort(
    n: int = 3000,
    seed: int = 42,
    capacity_scale: float = 1.0,
    accepts_shift: float = 0.0,
    active_loan_prob: float = 0.14,
    written_off_prob: float = 0.03,
    late_prob_scale: float = 1.0,
    prefix: str = "SIM",
) -> list[dict]:
    """Generate synthetic Indian small-ticket borrowers with realistic structural ground truth."""
    rng = np.random.default_rng(seed)
    base_date = dt.date(2026, 9, 1)
    cases: list[dict] = []
    seen_bodies: set[str] = set()

    while len(cases) < n:
        age_band = str(rng.choice(AGE_BANDS, p=AGE_PROBS))
        city_tier = int(rng.choice(CITY_TIERS, p=CITY_PROBS))
        months_on_app = int(rng.integers(3, 37))
        declared_income = int(round(rng.uniform(10000, 60000) / 500.0) * 500)

        n_hist = int(rng.choice([1, 2, 3, 4], p=[0.42, 0.33, 0.17, 0.08]))
        history: list[dict] = []

        n_closed = 1 if n_hist == 1 else int(rng.integers(1, n_hist + 1))
        has_active = (n_hist > n_closed) and (rng.random() < active_loan_prob / max(0.01, 1.0 - 0.42))
        has_written_off = (n_hist > n_closed + (1 if has_active else 0)) and (rng.random() < written_off_prob * 3.0)

        # Borrower-level delinquency propensity (prevents multi-loan compounding to 60%+ late rate)
        borrower_late_roll = rng.random()
        p_clean_borrower = max(0.40, 1.0 - 0.22 * late_prob_scale)
        if borrower_late_roll < p_clean_borrower:
            borrower_late_band = 0
        elif borrower_late_roll < p_clean_borrower + 0.10 * late_prob_scale:
            borrower_late_band = 1
        elif borrower_late_roll < p_clean_borrower + 0.17 * late_prob_scale:
            borrower_late_band = 2
        else:
            borrower_late_band = 3

        days_back = int(rng.integers(240, 720))
        for h_idx in range(n_hist):
            if h_idx < n_closed:
                status = "closed"
            elif has_active and h_idx == n_closed:
                status = "active"
            elif has_written_off:
                status = "written_off"
            else:
                status = "closed"

            l_ten = int(rng.choice([2, 3, 4, 6]))
            max_prior = min(25000, max(3000, int(declared_income * 0.70)))
            l_amt = int(round(rng.uniform(max(2500, int(0.20 * declared_income)), max_prior) / 500.0) * 500)
            disb = base_date - dt.timedelta(days=days_back)
            days_back = max(35, days_back - int(rng.integers(75, 160)))

            if status == "closed":
                if borrower_late_band == 0:
                    max_late = 0
                elif borrower_late_band == 1 and h_idx == n_closed - 1:
                    max_late = int(rng.integers(1, 5))
                elif borrower_late_band == 2 and h_idx == n_closed - 1:
                    max_late = int(rng.integers(5, 15))
                elif borrower_late_band == 3 and h_idx == n_closed - 1:
                    max_late = int(rng.integers(15, 40))
                else:
                    max_late = 0
                closed_on = (disb + dt.timedelta(days=30 * l_ten + min(max_late, 20) - 2)).isoformat()
            elif status == "active":
                max_late = int(rng.choice([0, 0, 0, 2, 5, 10])) if borrower_late_band > 0 else 0
                closed_on = None
            else:
                max_late = int(rng.integers(45, 120))
                closed_on = None

            history.append(
                {
                    "amount": l_amt,
                    "tenure_months": l_ten,
                    "disbursed_on": disb.isoformat(),
                    "closed_on": closed_on,
                    "max_days_late": max_late,
                    "status": status,
                }
            )

        if n_hist >= 2 and not any(l["status"] == "active" for l in history) and rng.random() < active_loan_prob * 0.6:
            if sum(1 for l in history if l["status"] == "closed") >= 2:
                history[-1]["status"] = "active"
                history[-1]["closed_on"] = None
                history[-1]["max_days_late"] = int(rng.choice([0, 0, 3, 8]))

        if n_hist >= 2 and not any(l["status"] == "written_off" for l in history) and rng.random() < written_off_prob:
            if sum(1 for l in history if l["status"] == "closed") >= 2:
                history[0]["status"] = "written_off"
                history[0]["closed_on"] = None
                history[0]["max_days_late"] = int(rng.integers(50, 120))

        # Request Rs 3,000 - Rs 50,000 scaled realistically with income (+20% stretched asks)
        if rng.random() < 0.80:
            raw_req = rng.uniform(0.30 * declared_income, 1.15 * declared_income)
        else:
            raw_req = rng.uniform(1.15 * declared_income, 1.85 * declared_income)
        req_amt = min(50000, max(3000, int(round(raw_req / 500.0) * 500)))
        req_ten = int(rng.choice(TENURE_CHOICES))

        profile = {
            "age_band": age_band,
            "city_tier": city_tier,
            "months_on_app": months_on_app,
            "declared_income": declared_income,
        }
        request = {"amount": req_amt, "tenure_months": req_ten}

        body_key = json.dumps({"profile": profile, "history": history, "request": request}, sort_keys=True)
        if body_key in seen_bodies:
            continue
        seen_bodies.add(body_key)

        active_emi = sum(
            1.05 * l["amount"] / max(1, l["tenure_months"])
            for l in history
            if l["status"] == "active"
        )
        closed_loans = [l for l in history if l["status"] == "closed"]
        max_closed_amt = max(l["amount"] for l in closed_loans)
        max_days_late = max(l["max_days_late"] for l in history)
        has_wo = any(l["status"] == "written_off" for l in history)
        has_act = any(l["status"] == "active" for l in history)

        disposable_monthly = 0.35 * declared_income - active_emi
        if has_wo or disposable_monthly <= 0.0:
            repays_up_to = 0
        else:
            effective_months = min(float(req_ten), 6.0)
            cashflow_cap = disposable_monthly * effective_months
            track_cap = float(max_closed_amt) * (2.65 + 0.35 * min(len(closed_loans) - 1, 3))
            base_cap = min(cashflow_cap, track_cap)

            late_discount = math.exp(-0.075 * max_days_late)
            active_discount = 0.62 if has_act else 1.0
            tier_factor = 1.0 + 0.03 * (2 - city_tier)
            tenure_factor = 0.94 + 0.06 * min(months_on_app, 18) / 18.0
            noise = float(rng.lognormal(mean=0.0, sigma=0.20))

            raw_cap = (
                base_cap
                * late_discount
                * active_discount
                * tier_factor
                * tenure_factor
                * capacity_scale
                * noise
            )
            if rng.random() < (0.012 + 0.004 * min(max_days_late, 20)):
                raw_cap *= 0.20

            # Keep repays_up_to <= request.amount on normal/stretched asks, and only
            # moderately above request.amount (<= 1.25x) on conservative small-ask borrowers.
            cap_mult = 1.25 if req_amt <= 0.65 * declared_income else 1.00
            max_realistic_cap = int(round((cap_mult * req_amt) / 500.0) * 500)
            repays_up_to = min(max_realistic_cap, max(0, int(round(raw_cap / 500.0) * 500)))

        rel_req = req_amt / max(1.0, declared_income)
        base_ratio = 0.68 - 0.12 * min(1.0, rel_req) + accepts_shift
        base_ratio = min(0.90, max(0.35, base_ratio))
        conc = 10.0
        frac = float(rng.beta(base_ratio * conc, (1.0 - base_ratio) * conc))
        accepts_from = max(100, min(req_amt, int(round((frac * req_amt) / 100.0) * 100)))

        cases.append(
            {
                "case_id": f"{prefix}-{len(cases) + 1:04d}",
                "profile": profile,
                "history": history,
                "request": request,
                "truth": {"repays_up_to": repays_up_to, "accepts_from": accepts_from},
            }
        )
    return cases


def tune_mu(
    baseline_cases: list[dict],
    harsher_cases: list[dict],
    clean_cases: list[dict],
    target_loss_pct: float = 3.50,
) -> tuple[float, list[dict]]:
    """Log shift-aware mu sweep across Baseline, Harsher Defaults, and Clean Portfolio; select smallest mu meeting <= target_loss_pct on Baseline."""
    sweep_rows = []
    chosen_mu = None
    for mu in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]:
        m_base = compute_metrics(baseline_cases, [policy_lagrangian(c, mu=mu)[0] for c in baseline_cases])
        m_harsh = compute_metrics(harsher_cases, [policy_lagrangian(c, mu=mu)[0] for c in harsher_cases])
        m_clean = compute_metrics(clean_cases, [policy_lagrangian(c, mu=mu)[0] for c in clean_cases])
        row = {
            "mu": mu,
            "baseline_net_profit": m_base["net_profit"],
            "baseline_score_ps03": m_base["score_ps03"],
            "baseline_oracle_capture_pct": m_base["oracle_capture_pct"],
            "baseline_loss_rate_pct": m_base["loss_rate_pct"],
            "harsher_net_profit": m_harsh["net_profit"],
            "harsher_score_ps03": m_harsh["score_ps03"],
            "harsher_loss_rate_pct": m_harsh["loss_rate_pct"],
            "clean_net_profit": m_clean["net_profit"],
            "clean_loss_rate_pct": m_clean["loss_rate_pct"],
        }
        sweep_rows.append(row)
        if chosen_mu is None and m_base["loss_rate_pct"] <= target_loss_pct:
            chosen_mu = mu
    if chosen_mu is None:
        chosen_mu = min(sweep_rows, key=lambda r: r["baseline_loss_rate_pct"])["mu"]
    return chosen_mu, sweep_rows


def train_bandit_online(
    train_cases: list[dict], alpha: float = 0.25
) -> tuple[LinUCBPolicy, list[int], list[float]]:
    """Train Disjoint LinUCB strictly on train_cases and return cumulative profit curve."""
    bandit = LinUCBPolicy(alpha=alpha)
    bandit.fit_scaler(train_cases[:1000])
    offers: list[int] = []
    cum_profits: list[float] = []
    running = 0.0
    for c in train_cases:
        arm_idx, amt, _, _, x = bandit.select_action(c, explore=True)
        payoff = outcome_ps03(amt, c["truth"])
        bandit.update(x, arm_idx, payoff, c["request"]["amount"])
        offers.append(amt)
        running += payoff
        cum_profits.append(running)
    return bandit, offers, cum_profits


def save_csv(rows: list[dict], path: str) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def generate_plots(
    train_cases: list[dict],
    bandit_train_cum: list[float],
    best_mu: float,
    test_summary_rows: list[dict],
    sensitivity_rows: list[dict],
    fig_dir: str,
) -> None:
    os.makedirs(fig_dir, exist_ok=True)

    # 1. Learning curve on train_cases (N=3,000)
    ladder_cum = np.cumsum([outcome_ps03(policy_ladder(c)[0], c["truth"]) for c in train_cases])
    lagr_cum = np.cumsum([outcome_ps03(policy_lagrangian(c, mu=best_mu)[0], c["truth"]) for c in train_cases])
    t_axis = np.arange(1, len(train_cases) + 1)

    plt.figure(figsize=(8.5, 4.8))
    plt.plot(t_axis, lagr_cum / 1e5, label=f"Policy 2: Lagrangian (mu={best_mu})", linewidth=2.2, color="#1f77b4")
    plt.plot(t_axis, np.array(bandit_train_cum) / 1e5, label="Policy 3: LinUCB (Online Train)", linewidth=2.0, color="#2ca02c")
    plt.plot(t_axis, ladder_cum / 1e5, label="Policy 1: Fixed Step-Up Ladder", linewidth=1.8, linestyle="--", color="#d62728")
    plt.axhline(0.0, color="#555555", linewidth=0.8, linestyle=":")
    plt.title("Train Split (N=3,000): Cumulative Net Profit Learning Curve")
    plt.xlabel("Simulated Borrower Step (t)")
    plt.ylabel("Cumulative Net Profit (Rs Lakhs)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "learning_curve.png"), dpi=160)
    plt.close()

    # 2. Held-out Test Split comparison bars (N=2,000)
    policies = [r["policy"] for r in test_summary_rows]
    profits = [r["net_profit"] / 1e5 for r in test_summary_rows]
    losses = [r["loss_rate_pct"] for r in test_summary_rows]
    colors = ["#d62728", "#1f77b4", "#2ca02c"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    axes[0].bar(policies, profits, color=colors)
    axes[0].axhline(0, color="#333", linewidth=0.8)
    axes[0].set_title("Held-Out Test Profit (Rs Lakhs, N=2,000)")
    axes[0].tick_params(axis="x", rotation=12)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(policies, losses, color=colors)
    axes[1].axhline(4.0, color="#000", linestyle="--", linewidth=1.4, label="4% Loss Cap")
    axes[1].set_title("Held-Out Portfolio Loss Rate (%)")
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "policy_comparison.png"), dpi=160)
    plt.close()

    # 3. Sensitivity sweep across 5 regimes
    regimes = []
    for r in sensitivity_rows:
        if r["regime"] not in regimes:
            regimes.append(r["regime"])
    pol_names = ["Ladder", "Lagrangian", "LinUCB (Frozen)"]
    x = np.arange(len(regimes))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for idx, pname in enumerate(pol_names):
        p_vals = [
            next(r["net_profit"] / 1e5 for r in sensitivity_rows if r["regime"] == reg and r["policy"] == pname)
            for reg in regimes
        ]
        l_vals = [
            next(r["loss_rate_pct"] for r in sensitivity_rows if r["regime"] == reg and r["policy"] == pname)
            for reg in regimes
        ]
        axes[0].bar(x + (idx - 1) * width, p_vals, width, label=pname, color=colors[idx])
        axes[1].bar(x + (idx - 1) * width, l_vals, width, label=pname, color=colors[idx])

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(regimes, rotation=16)
    axes[0].axhline(0, color="#333", linewidth=0.8)
    axes[0].set_title("Net Profit Across 5 Regimes (Rs Lakhs)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(regimes, rotation=16)
    axes[1].axhline(4.0, color="#000", linestyle="--", linewidth=1.3, label="4% Cap")
    axes[1].set_title("Portfolio Loss Rate Across 5 Regimes (%)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "sensitivity_sweep.png"), dpi=160)
    plt.close()

    # 4. Rendered Metrics Table PNG
    fig, ax = plt.subplots(figsize=(11.5, 2.4))
    ax.axis("off")
    cols = [
        "Policy",
        "Net Profit (Rs)",
        "score_ps03",
        "Decline-All Floor",
        "Oracle Capture",
        "Loss Rate",
        "Approval",
    ]
    cell_text = [
        [
            r["policy"],
            f"{r['net_profit']:,.0f}",
            f"{r['score_ps03']:.1f}",
            f"{r['score_decline_all']:.1f}",
            f"{r['oracle_capture_pct']:.1f}%",
            f"{r['loss_rate_pct']:.2f}%",
            f"{r['approval_rate_pct']:.1f}%",
        ]
        for r in test_summary_rows
    ]
    tbl = ax.table(cellText=cell_text, colLabels=cols, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.2)
    tbl.scale(1.0, 1.6)
    plt.title("Held-Out Test Evaluation Metrics (N = 2,000 Unseen Borrowers, seed=99)", pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "metrics_table.png"), dpi=160)
    plt.close()


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models")
    report_dir = os.path.join(base_dir, "report")
    fig_dir = os.path.join(report_dir, "figures")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    print("Generating train (N=3,000, seed=42) and held-out test (N=2,000, seed=99) cohorts...")
    train_cases = generate_cohort(n=3000, seed=42, prefix="TRN")
    test_cases = generate_cohort(n=2000, seed=99, prefix="TST")
    harsher_sweep_cases = generate_cohort(
        n=1500, seed=102, capacity_scale=0.72, accepts_shift=0.0, active_loan_prob=0.14, written_off_prob=0.03, late_prob_scale=1.0, prefix="HRSH"
    )
    clean_sweep_cases = generate_cohort(
        n=1500, seed=105, capacity_scale=1.35, accepts_shift=0.0, active_loan_prob=0.03, written_off_prob=0.0, late_prob_scale=0.10, prefix="CLN"
    )

    print("Running shift-aware mu sweep across Baseline, Harsher Defaults, and Clean Portfolio...")
    best_mu, mu_sweep = tune_mu(train_cases, harsher_sweep_cases, clean_sweep_cases, target_loss_pct=3.50)
    save_csv(mu_sweep, os.path.join(report_dir, "mu_sweep.csv"))
    print(f"Selected mu = {best_mu}")

    print("Training Policy 3 (LinUCB) strictly on train split (N=3,000)...")
    bandit, _, bandit_train_cum = train_bandit_online(train_cases, alpha=0.25)

    m_ladder = compute_metrics(test_cases, [policy_ladder(c)[0] for c in test_cases])
    m_lagr = compute_metrics(test_cases, [policy_lagrangian(c, mu=best_mu)[0] for c in test_cases])
    m_bandit_frozen = compute_metrics(test_cases, [bandit.decide(c)[0] for c in test_cases])

    test_summary_rows = [
        {"policy": "Policy 1: Ladder", **m_ladder},
        {"policy": f"Policy 2: Lagrangian (mu={best_mu})", **m_lagr},
        {"policy": "Policy 3: LinUCB (Frozen)", **m_bandit_frozen},
    ]
    save_csv(test_summary_rows, os.path.join(report_dir, "metrics_summary.csv"))

    # 5-regime sensitivity sweep including Clean Portfolio (P_ladder > 0)
    regimes = [
        ("Baseline", dict(seed=101, capacity_scale=1.0, accepts_shift=0.0, active_loan_prob=0.14, written_off_prob=0.03, late_prob_scale=1.0)),
        ("Clean Portfolio", dict(seed=105, capacity_scale=1.35, accepts_shift=0.0, active_loan_prob=0.03, written_off_prob=0.0, late_prob_scale=0.10)),
        ("Harsher Defaults", dict(seed=102, capacity_scale=0.72, accepts_shift=0.0, active_loan_prob=0.14, written_off_prob=0.03, late_prob_scale=1.0)),
        ("Pickier Accepts", dict(seed=103, capacity_scale=1.0, accepts_shift=0.14, active_loan_prob=0.14, written_off_prob=0.03, late_prob_scale=1.0)),
        ("Higher Active Share", dict(seed=104, capacity_scale=1.0, accepts_shift=0.0, active_loan_prob=0.45, written_off_prob=0.03, late_prob_scale=1.0)),
    ]
    sensitivity_rows = []
    for rname, kw in regimes:
        rcases = generate_cohort(n=1500, **kw)
        for pname, offers in [
            ("Ladder", [policy_ladder(c)[0] for c in rcases]),
            ("Lagrangian", [policy_lagrangian(c, mu=best_mu)[0] for c in rcases]),
            ("LinUCB (Frozen)", [bandit.decide(c)[0] for c in rcases]),
        ]:
            m = compute_metrics(rcases, offers)
            sensitivity_rows.append({"regime": rname, "policy": pname, **m})
    save_csv(sensitivity_rows, os.path.join(report_dir, "sensitivity_sweep.csv"))

    bandit.save(os.path.join(models_dir, "linucb_weights.npz"))
    with open(os.path.join(models_dir, "policy_config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_policy": "lagrangian",
                "mu": best_mu,
                "emi_cap_ratio": 0.40,
                "accept_k": 9.0,
                "accept_r0": 0.62,
            },
            f,
            indent=2,
        )

    generate_plots(
        train_cases,
        bandit_train_cum,
        best_mu,
        test_summary_rows,
        sensitivity_rows,
        fig_dir,
    )

    gt_req = sum(1 for c in test_cases if c["truth"]["repays_up_to"] > c["request"]["amount"])
    print(f"\nTest Cohort Sanity: repays_up_to > request.amount in {gt_req}/{len(test_cases)} ({100*gt_req/len(test_cases):.1f}%)")
    print(f"Oracle profit on N=2,000 test split: Rs {m_ladder['oracle_profit']:,.0f} | Decline-all floor: {m_ladder['score_decline_all']:.1f}")

    print("\n=== Held-Out Test Summary (N = 2,000, seed=99) ===")
    for r in test_summary_rows:
        print(
            f"{r['policy']:30s} | Profit Rs {r['net_profit']:10,.0f} | "
            f"score {r['score_ps03']:5.1f} (floor {r['score_decline_all']:4.1f}) | "
            f"OracleCap {r['oracle_capture_pct']:5.1f}% | Loss {r['loss_rate_pct']:5.2f}% | "
            f"Appr {r['approval_rate_pct']:5.1f}% | Acc {r['acceptance_rate_pct']:5.1f}%"
        )

    print("\n=== 5-Regime Sensitivity Sweep (N = 1,500 per regime) ===")
    for r in sensitivity_rows:
        print(
            f"{r['regime']:20s} | {r['policy']:16s} | Profit Rs {r['net_profit']:9,.0f} | "
            f"score {r['score_ps03']:5.1f} (floor {r['score_decline_all']:4.1f}) | "
            f"Cap {r['oracle_capture_pct']:5.1f}% | Loss {r['loss_rate_pct']:5.2f}%"
        )


if __name__ == "__main__":
    main()
