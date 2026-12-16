"""Three lending policies for PS-03 The Second Loan.

1. Policy 1: Fixed Step-Up Ladder (Baseline)
2. Policy 2: Risk-Based Lagrangian Optimizer (Core Auto-Grader Engine)
3. Policy 3: Disjoint LinUCB Contextual Bandit (NumPy)

Includes shared RBI / affordability guardrails, tenure selection, and binding reason tagging.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from risk_model import predict_default_prob

ARMS = (0.0, 0.40, 0.60, 0.80, 1.00)

# Fixed feature scales for standalone standardization (can also be overridden by fit_scaler)
DEFAULT_MEAN = np.array([0.0, 10.0, 9.3, 0.60, 0.05, 0.15, 0.15, 1.5, 1.8, 0.08], dtype=np.float64)
DEFAULT_STD = np.array([1.0, 0.6, 0.7, 0.45, 0.10, 0.30, 0.30, 1.0, 1.2, 0.12], dtype=np.float64)


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def compute_active_emi(borrower: dict) -> float:
    """Estimate active monthly obligations from open loans."""
    return sum(
        1.05 * float(loan["amount"]) / max(1, int(loan["tenure_months"]))
        for loan in borrower["history"]
        if loan.get("status") == "active"
    )


def compute_max_affordable_amount(
    borrower: dict, tenure: int, emi_cap_ratio: float = 0.40
) -> float:
    """Maximum new loan amount keeping total monthly EMI <= emi_cap_ratio * declared_income."""
    income = float(borrower["profile"].get("declared_income", 0.0))
    if income <= 0.0 or tenure <= 0:
        return 0.0
    active_emi = compute_active_emi(borrower)
    available_emi = emi_cap_ratio * income - active_emi
    if available_emi <= 0.0:
        return 0.0
    return available_emi * float(tenure) / 1.05


def passes_hard_guardrails(borrower: dict) -> bool:
    """Return False if borrower must be immediately declined."""
    income = float(borrower["profile"].get("declared_income", 0.0))
    if income <= 0.0:
        return False
    if any(loan.get("status") == "written_off" for loan in borrower["history"]):
        return False
    return True


def select_tenure(
    borrower: dict, offer_amount: float, active_emi: Optional[float] = None
) -> int:
    """Keep offer tenure at request.tenure_months (0 on decline) to avoid step discontinuities in risk."""
    if offer_amount <= 0.0:
        return 0
    return int(borrower["request"]["tenure_months"])


def determine_binding_reason(
    borrower: dict, offer_amount: float, emi_capped: bool = False
) -> str:
    """Determine the single primary driver tag to pass to explainer.py."""
    req_amount = float(borrower["request"]["amount"])
    history = borrower["history"]

    if offer_amount >= req_amount and offer_amount > 0:
        return "full_approval"
    if any(loan.get("status") == "written_off" for loan in history):
        return "declined_written_off"

    num_active = sum(1 for loan in history if loan.get("status") == "active")
    if num_active > 0:
        return "active_loan_cap"

    max_days_late = max((int(loan.get("max_days_late", 0)) for loan in history), default=0)
    if max_days_late >= 5:
        return "late_history_cap"

    if emi_capped:
        return "income_emi_cap"

    if offer_amount > 0:
        closed = [loan for loan in history if loan.get("status") == "closed"]
        last_closed = max(closed, key=lambda l: l["disbursed_on"])
        if req_amount > 1.5 * float(last_closed["amount"]):
            return "step_up_cap"
        return "step_up_cap"

    return "declined_high_risk"


def acceptance_probability(
    offer_amount: float,
    req_amount: float,
    k: float = 9.0,
    r0: float = 0.62,
    borrower: Optional[dict] = None,
) -> float:
    """Smooth increasing P(accept | A, R) approximating the empirical Beta CDF of accepts_from/R."""
    if offer_amount <= 0.0 or req_amount <= 0.0:
        return 0.0
    r = min(1.0, max(0.0, offer_amount / req_amount))
    eff_r0 = r0
    if borrower is not None:
        inc = float(borrower["profile"].get("declared_income", 0.0))
        if inc > 0.0:
            rel_req = min(1.0, req_amount / inc)
            eff_r0 = min(0.74, max(0.52, r0 + 0.06 * (1.0 - rel_req)))
    s0 = _sigmoid(-k * eff_r0)
    s1 = _sigmoid(k * (1.0 - eff_r0))
    sr = _sigmoid(k * (r - eff_r0))
    return min(1.0, max(0.0, (sr - s0) / max(1e-9, s1 - s0)))


def _round_step(val: float, step: float) -> float:
    return float(int(round(val / step)) * step)


def build_candidate_grid(
    req_amount: float, max_affordable: float, n_points: int = 25
) -> list[float]:
    """Build candidate offers: A=0 plus ~25 points in [0.25R, R] and fine relative fractions, including exact R."""
    upper = min(req_amount, max_affordable)
    if upper <= 0.0:
        return [0.0]

    if req_amount >= 5000.0:
        step = 500.0
    elif req_amount >= 1000.0:
        step = 100.0
    else:
        step = 50.0
    candidates = {0.0}

    low = 0.25 * req_amount
    if upper >= low:
        for i in range(n_points):
            raw = low + (req_amount - low) * (i / max(1, n_points - 1))
            rounded = _round_step(raw, step)
            if 0.0 < rounded <= upper:
                candidates.add(rounded)

    # Fine relative points ensure small-ticket requests (e.g. Rs 1,000) have smooth resolution
    for frac in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        val = float(round(frac * req_amount))
        if 0.0 < val <= upper:
            candidates.add(val)

    # Always include exact max affordable rounded down and exact R if affordable
    afford_floor = float(int(upper))
    if 0.0 < afford_floor <= upper:
        candidates.add(afford_floor)
    if req_amount <= max_affordable:
        candidates.add(float(req_amount))

    return sorted(candidates)


# ------------------------------------------------------------------ Policy 1

def policy_ladder(borrower: dict) -> tuple[int, int, str]:
    """Policy 1: Exact starter fixed step-up ladder."""
    closed = [l for l in borrower["history"] if l["status"] == "closed"]
    last = max(closed, key=lambda l: l["disbursed_on"])
    req_amount = float(borrower["request"]["amount"])
    amount = min(req_amount, 2.0 * float(last["amount"]))
    tenure = int(borrower["request"]["tenure_months"])
    amount_int = int(round(amount))
    if amount_int >= int(round(req_amount)):
        return int(round(req_amount)), tenure, "full_approval"
    return amount_int, tenure, "step_up_cap"


# ------------------------------------------------------------------ Policy 2

def policy_lagrangian(
    borrower: dict,
    mu: float = 0.45,
    predict_fn: Callable[[dict, float, int], float] = predict_default_prob,
    emi_cap_ratio: float = 0.40,
    accept_k: float = 9.0,
    accept_r0: float = 0.62,
) -> tuple[int, int, str]:
    """Policy 2: Risk-Based Lagrangian Optimizer with hard regulatory & affordability guardrails."""
    if not passes_hard_guardrails(borrower):
        return 0, 0, determine_binding_reason(borrower, 0.0, emi_capped=False)

    req_amount = float(borrower["request"]["amount"])
    req_tenure = int(borrower["request"]["tenure_months"])
    active_emi = compute_active_emi(borrower)
    max_affordable = compute_max_affordable_amount(borrower, req_tenure, emi_cap_ratio=emi_cap_ratio)
    emi_capped = max_affordable < req_amount

    candidates = build_candidate_grid(req_amount, max_affordable, n_points=25)
    best_a = 0
    best_t = 0
    best_j = 0.0

    margin_coeff = 0.05 + 0.04 * mu
    loss_coeff = 0.55 + 0.50 * mu
    income = float(borrower["profile"]["declared_income"])

    for a in candidates:
        a_int = int(round(a))
        if a_int <= 0:
            continue
        t_est = select_tenure(borrower, float(a_int), active_emi)
        if (1.05 * a_int / max(1, t_est)) + active_emi > emi_cap_ratio * income:
            t_est = req_tenure
            if (1.05 * a_int / max(1, t_est)) + active_emi > emi_cap_ratio * income:
                continue

        p_def = predict_fn(borrower, float(a_int), t_est)
        p_acc = acceptance_probability(
            float(a_int), req_amount, k=accept_k, r0=accept_r0, borrower=borrower
        )
        j_val = p_acc * float(a_int) * (margin_coeff - loss_coeff * p_def)
        if j_val > best_j:
            best_j = j_val
            best_a = a_int
            best_t = t_est

    if best_a <= 0 or best_j <= 0.0:
        return 0, 0, determine_binding_reason(borrower, 0.0, emi_capped=emi_capped)

    # Tag as income_emi_cap only if EMI cap actually prevented offering higher than best_a
    emi_was_binding = emi_capped and (best_a >= int(max_affordable) - 500)
    reason = determine_binding_reason(borrower, float(best_a), emi_capped=emi_was_binding)
    return best_a, best_t, reason


# ------------------------------------------------------------------ Policy 3

def extract_bandit_features(
    borrower: dict,
    predict_fn: Callable[[dict, float, int], float] = predict_default_prob,
    mean: Optional[np.ndarray] = None,
    std: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extract standardized d=10 context vector x_t including bias and calibrated p_hat(R)."""
    profile = borrower["profile"]
    history = borrower["history"]
    req_amount = float(borrower["request"]["amount"])
    req_tenure = int(borrower["request"]["tenure_months"])
    income = max(1.0, float(profile.get("declared_income", 0.0)))

    active_loans = [l for l in history if l.get("status") == "active"]
    closed_loans = [l for l in history if l.get("status") == "closed"]
    active_debt = sum(float(l["amount"]) for l in active_loans)
    active_emi = compute_active_emi(borrower)
    max_days_late = max((int(l.get("max_days_late", 0)) for l in history), default=0)
    max_closed = max((float(l["amount"]) for l in closed_loans), default=1.0)
    p_hat_r = predict_fn(borrower, req_amount, req_tenure)

    raw = np.array(
        [
            1.0,
            math.log1p(income),
            math.log1p(req_amount),
            min(5.0, req_amount / income),
            min(2.0, active_emi / income),
            min(5.0, active_debt / income),
            min(2.0, max_days_late / 30.0),
            float(len(closed_loans)),
            min(10.0, req_amount / max(1.0, max_closed)),
            p_hat_r,
        ],
        dtype=np.float64,
    )
    m = DEFAULT_MEAN if mean is None else mean
    s = DEFAULT_STD if std is None else std
    out = np.empty_like(raw)
    out[0] = 1.0  # Keep intercept unshifted
    out[1:] = (raw[1:] - m[1:]) / np.where(s[1:] > 1e-6, s[1:], 1.0)
    return out


class LinUCBPolicy:
    """Policy 3: Disjoint LinUCB contextual bandit in NumPy over K=5 offer multipliers."""

    def __init__(
        self,
        arms: tuple[float, ...] = ARMS,
        d: int = 10,
        alpha: float = 0.25,
        reg: float = 1.0,
        emi_cap_ratio: float = 0.40,
    ) -> None:
        self.arms = arms
        self.k = len(arms)
        self.d = d
        self.alpha = alpha
        self.reg = reg
        self.emi_cap_ratio = emi_cap_ratio
        self.A = np.array([reg * np.eye(d, dtype=np.float64) for _ in range(self.k)])
        self.b = np.zeros((self.k, d), dtype=np.float64)
        self.mean = DEFAULT_MEAN.copy()
        self.std = DEFAULT_STD.copy()

    def fit_scaler(
        self,
        borrowers: list[dict],
        predict_fn: Callable[[dict, float, int], float] = predict_default_prob,
    ) -> None:
        """Compute feature mean and std across a training cohort."""
        raws = []
        identity_mean = np.zeros(self.d, dtype=np.float64)
        identity_std = np.ones(self.d, dtype=np.float64)
        for br in borrowers:
            raws.append(extract_bandit_features(br, predict_fn=predict_fn, mean=identity_mean, std=identity_std))
        mat = np.vstack(raws)
        self.mean = mat.mean(axis=0)
        self.std = np.maximum(mat.std(axis=0), 1e-3)
        self.mean[0] = 0.0
        self.std[0] = 1.0

    def _feasible_arms(self, borrower: dict) -> list[int]:
        if not passes_hard_guardrails(borrower):
            return [0]
        req_amount = float(borrower["request"]["amount"])
        req_tenure = int(borrower["request"]["tenure_months"])
        max_affordable = compute_max_affordable_amount(
            borrower, req_tenure, emi_cap_ratio=self.emi_cap_ratio
        )
        feasible = [0]
        for idx in range(1, self.k):
            if self.arms[idx] * req_amount <= max_affordable + 1e-6:
                feasible.append(idx)
        return feasible

    def select_action(
        self,
        borrower: dict,
        explore: bool = True,
        predict_fn: Callable[[dict, float, int], float] = predict_default_prob,
    ) -> tuple[int, int, int, str, np.ndarray]:
        """Select arm (never mutates bandit weights). Returns (arm_idx, amount, tenure, reason, x_t)."""
        x = extract_bandit_features(borrower, predict_fn=predict_fn, mean=self.mean, std=self.std)
        feasible = self._feasible_arms(borrower)

        best_arm = 0
        best_ucb = -1e18
        for a in feasible:
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            mean_est = float(theta @ x)
            bonus = self.alpha * math.sqrt(max(0.0, float(x @ A_inv @ x))) if explore else 0.0
            ucb = mean_est + bonus
            if ucb > best_ucb:
                best_ucb = ucb
                best_arm = a

        req_amount = float(borrower["request"]["amount"])
        req_tenure = int(borrower["request"]["tenure_months"])
        if best_arm == 0:
            max_affordable = compute_max_affordable_amount(
                borrower, req_tenure, emi_cap_ratio=self.emi_cap_ratio
            )
            return 0, 0, 0, determine_binding_reason(borrower, 0.0, emi_capped=(max_affordable < req_amount)), x

        mult = self.arms[best_arm]
        raw_amt = mult * req_amount
        if mult == 1.0:
            offer_amt = int(round(req_amount))
        else:
            step = 500.0 if req_amount >= 2000.0 else 100.0
            offer_amt = max(int(step), int(_round_step(raw_amt, step)))
            offer_amt = min(offer_amt, int(round(req_amount)))

        active_emi = compute_active_emi(borrower)
        offer_tenure = select_tenure(borrower, float(offer_amt), active_emi)
        income = float(borrower["profile"]["declared_income"])
        if (1.05 * offer_amt / max(1, offer_tenure)) + active_emi > self.emi_cap_ratio * income:
            offer_tenure = req_tenure

        max_affordable = compute_max_affordable_amount(
            borrower, req_tenure, emi_cap_ratio=self.emi_cap_ratio
        )
        emi_capped = max_affordable < req_amount and offer_amt >= int(max_affordable) - 500
        reason = determine_binding_reason(borrower, float(offer_amt), emi_capped=emi_capped)
        return best_arm, offer_amt, offer_tenure, reason, x

    def update(self, x: np.ndarray, arm_idx: int, realized_payoff: float, req_amount: float) -> None:
        """Ridge update using normalized reward r_t = payoff / request.amount."""
        r_t = float(realized_payoff) / max(1.0, float(req_amount))
        self.A[arm_idx] += np.outer(x, x)
        self.b[arm_idx] += r_t * x

    def decide(self, borrower: dict) -> tuple[int, int, str]:
        """Frozen deterministic inference (never mutates weights)."""
        _, amt, ten, reason, _ = self.select_action(borrower, explore=False)
        return amt, ten, reason

    def save(self, path: str) -> None:
        np.savez(path, A=self.A, b=self.b, mean=self.mean, std=self.std, alpha=np.array([self.alpha]))

    @classmethod
    def load(cls, path: str) -> "LinUCBPolicy":
        data = np.load(path)
        obj = cls(d=data["b"].shape[1], alpha=float(data["alpha"][0]))
        obj.A = data["A"]
        obj.b = data["b"]
        obj.mean = data["mean"]
        obj.std = data["std"]
        return obj
