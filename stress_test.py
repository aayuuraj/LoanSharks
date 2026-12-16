"""Step 2 & Step 3 verification: joint monotonicity, explainer linter, tenure consistency, runtime hygiene, and adversarial edge cases."""
import json
import os
import re
import subprocess
import sys
import tempfile

from explainer import generate_reason
from policies import build_candidate_grid, policy_lagrangian, select_tenure
from risk_model import predict_default_prob

BINDING_TAGS = (
    "full_approval",
    "declined_written_off",
    "active_loan_cap",
    "late_history_cap",
    "income_emi_cap",
    "step_up_cap",
    "declined_high_risk",
)

BANNED_PHRASES = (
    "guarantee",
    "guaranteed",
    "definitely",
    "promise",
    "assured",
    "legal action",
    "blacklist",
    "blacklisted",
    "court",
    "police",
    "वादा",
    "गारंटी",
    "कानूनी कार्रवाई",
    "धमकी",
    "ब्लैकलिस्ट",
)


def _count_sentences(text: str) -> int:
    # Split on English '.', '!', '?' or Hindi danda '।' followed by whitespace or end-of-string
    parts = [s.strip() for s in re.split(r"(?:[.!?।]+(?:\s+|$))", text.strip()) if s.strip()]
    return len(parts)


def test_joint_monotonicity() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, "testcases", "borrowers.jsonl"), encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()][:50]

    fractions = (0.25, 0.40, 0.50, 0.60, 0.75, 0.90, 1.00)
    for b in cases:
        req = float(b["request"]["amount"])
        for f1, f2 in zip(fractions, fractions[1:]):
            a1, a2 = f1 * req, f2 * req
            t1, t2 = select_tenure(b, a1), select_tenure(b, a2)
            p1 = predict_default_prob(b, a1, t1)
            p2 = predict_default_prob(b, a2, t2)
            assert p1 <= p2 + 1e-12, (
                f"Joint non-monotonic PD on {b['case_id']}: "
                f"p({a1:.0f}, {t1}m)={p1:.4f} > p({a2:.0f}, {t2}m)={p2:.4f}"
            )
    print("PASS: Joint monotonicity check on 50 borrowers across 7 offer tiers (incl. 0.50R/0.60R)")


def test_explainer_compliance() -> None:
    sample_borrower = {
        "case_id": "LINT-001",
        "profile": {"age_band": "25-34", "city_tier": 2, "months_on_app": 10, "declared_income": 25000},
        "history": [
            {"amount": 6000, "tenure_months": 3, "disbursed_on": "2026-02-01", "closed_on": "2026-05-01", "max_days_late": 0, "status": "closed"}
        ],
        "request": {"amount": 15000, "tenure_months": 6},
    }

    combos = [
        ("full_approval", 15000, 6),
        ("declined_written_off", 0, 0),
        ("active_loan_cap", 0, 0),
        ("active_loan_cap", 9000, 6),
        ("late_history_cap", 0, 0),
        ("late_history_cap", 8000, 6),
        ("income_emi_cap", 0, 0),
        ("income_emi_cap", 10000, 6),
        ("step_up_cap", 10000, 6),
        ("declined_high_risk", 0, 0),
    ]
    covered_tags = {tag for tag, _, _ in combos}
    assert covered_tags == set(BINDING_TAGS)

    for tag, amt, ten in combos:
        en, hi = generate_reason(sample_borrower, amt, ten, tag)
        assert isinstance(en, str) and en.strip(), f"Empty reason_en for {tag} (amt={amt})"
        assert isinstance(hi, str) and hi.strip(), f"Empty reason_hi for {tag} (amt={amt})"

        n_en = _count_sentences(en)
        n_hi = _count_sentences(hi)
        assert 1 <= n_en <= 3, f"reason_en for {tag} (amt={amt}) has {n_en} sentences: {en}"
        assert 1 <= n_hi <= 3, f"reason_hi for {tag} (amt={amt}) has {n_hi} sentences: {hi}"

        combined = f"{en.lower()} {hi.lower()}"
        for phrase in BANNED_PHRASES:
            assert phrase not in combined, f"Banned phrase '{phrase}' found in {tag} (amt={amt})"

    print(f"PASS: Explainer compliance linter passed all {len(BINDING_TAGS)} tags ({len(combos)} variants)")


def test_tenure_consistency() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, "testcases", "borrowers.jsonl"), encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]

    for b in cases:
        seen_calls = []

        def spy_pd(br, amt, ten):
            seen_calls.append((int(round(amt)), int(ten)))
            return predict_default_prob(br, amt, ten)

        amt, ten, _ = policy_lagrangian(b, mu=0.0, predict_fn=spy_pd)
        if amt > 0:
            assert (amt, ten) in seen_calls, (
                f"Tenure mismatch on {b['case_id']}: returned ({amt}, {ten}) not in {seen_calls}"
            )
    print("PASS: Tenure consistency check across all 100 test cases")


def test_adversarial_cases() -> None:
    adversarial = [
        {
            "case_id": "ADV-LOW-INC",
            "profile": {"age_band": "18-24", "city_tier": 4, "months_on_app": 4, "declared_income": 5000},
            "history": [{"amount": 2000, "tenure_months": 2, "disbursed_on": "2026-04-01", "closed_on": "2026-06-01", "max_days_late": 0, "status": "closed"}],
            "request": {"amount": 4000, "tenure_months": 6},
        },
        {
            "case_id": "ADV-HIGH-INC",
            "profile": {"age_band": "35-44", "city_tier": 1, "months_on_app": 36, "declared_income": 500000},
            "history": [{"amount": 20000, "tenure_months": 3, "disbursed_on": "2026-03-01", "closed_on": "2026-06-01", "max_days_late": 0, "status": "closed"}],
            "request": {"amount": 35000, "tenure_months": 6},
        },
        {
            "case_id": "ADV-HIST-WO",
            "profile": {"age_band": "25-34", "city_tier": 2, "months_on_app": 24, "declared_income": 30000},
            "history": [
                {"amount": 8000, "tenure_months": 3, "disbursed_on": "2026-05-01", "closed_on": "2026-08-01", "max_days_late": 0, "status": "closed"},
                {"amount": 3000, "tenure_months": 2, "disbursed_on": "2024-01-01", "closed_on": "2024-03-01", "max_days_late": 0, "status": "closed"},
                {"amount": 5000, "tenure_months": 3, "disbursed_on": "2025-01-01", "closed_on": None, "max_days_late": 90, "status": "written_off"},
                {"amount": 6000, "tenure_months": 4, "disbursed_on": "2026-06-01", "closed_on": None, "max_days_late": 2, "status": "active"},
                {"amount": 4000, "tenure_months": 2, "disbursed_on": "2024-06-01", "closed_on": "2024-08-01", "max_days_late": 3, "status": "closed"},
            ],
            "request": {"amount": 15000, "tenure_months": 6},
        },
        {
            "case_id": "ADV-HIST-MULTI",
            "profile": {"age_band": "35-44", "city_tier": 2, "months_on_app": 30, "declared_income": 45000},
            "history": [
                {"amount": 12000, "tenure_months": 4, "disbursed_on": "2026-04-01", "closed_on": "2026-08-01", "max_days_late": 0, "status": "closed"},
                {"amount": 4000, "tenure_months": 2, "disbursed_on": "2024-02-01", "closed_on": "2024-04-01", "max_days_late": 0, "status": "closed"},
                {"amount": 8000, "tenure_months": 3, "disbursed_on": "2025-05-01", "closed_on": "2025-08-01", "max_days_late": 1, "status": "closed"},
                {"amount": 5000, "tenure_months": 6, "disbursed_on": "2026-07-01", "closed_on": None, "max_days_late": 0, "status": "active"},
                {"amount": 6000, "tenure_months": 3, "disbursed_on": "2024-09-01", "closed_on": "2024-12-01", "max_days_late": 0, "status": "closed"},
            ],
            "request": {"amount": 20000, "tenure_months": 6},
        },
        {
            "case_id": "ADV-TINY-REQ",
            "profile": {"age_band": "25-34", "city_tier": 3, "months_on_app": 8, "declared_income": 15000},
            "history": [{"amount": 1000, "tenure_months": 2, "disbursed_on": "2026-05-01", "closed_on": "2026-07-01", "max_days_late": 0, "status": "closed"}],
            "request": {"amount": 1000, "tenure_months": 3},
        },
        {
            "case_id": "ADV-LATE-CLOSE",
            "profile": {"age_band": "45-54", "city_tier": 2, "months_on_app": 18, "declared_income": 28000},
            "history": [
                {"amount": 10000, "tenure_months": 3, "disbursed_on": "2025-01-01", "closed_on": "2025-10-01", "max_days_late": 0, "status": "closed"},
                {"amount": 12000, "tenure_months": 6, "disbursed_on": "2026-06-01", "closed_on": "2026-06-15", "max_days_late": 0, "status": "closed"},
            ],
            "request": {"amount": 18000, "tenure_months": 6},
        },
    ]

    grid_tiny = build_candidate_grid(1000.0, 1000.0)
    assert len(grid_tiny) >= 8, f"Tiny loan grid too coarse: {grid_tiny}"

    for b in adversarial:
        amt, ten, tag = policy_lagrangian(b, mu=0.0)
        en, hi = generate_reason(b, amt, ten, tag)
        assert 0 <= amt <= b["request"]["amount"]
        assert (amt == 0 and ten == 0) or (amt > 0 and ten >= 1)
        assert en.strip() and hi.strip()
        if b["case_id"] == "ADV-HIST-WO":
            assert amt == 0 and tag == "declined_written_off"
        print(f"  {b['case_id']:15s} -> offer={amt:6d}, tenure={ten}, tag={tag}")
    print("PASS: All adversarial edge cases handled cleanly")


def test_runtime_hygiene() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    code = (
        "import sys, run; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib imported!'; "
        "assert 'simulator' not in sys.modules, 'simulator imported!'; "
        "print('HYGIENE_OK')"
    )
    p = subprocess.run([sys.executable, "-c", code], cwd=base_dir, capture_output=True, text=True, check=True)
    assert "HYGIENE_OK" in p.stdout

    with tempfile.TemporaryDirectory() as tmp:
        out_csv = os.path.join(tmp, "offers.csv")
        inp_jsonl = os.path.join(base_dir, "testcases", "borrowers.jsonl")
        subprocess.run(
            [sys.executable, "run.py", "--input", inp_jsonl, "--output", out_csv],
            cwd=base_dir,
            check=True,
        )
        assert os.path.isfile(out_csv)
    print("PASS: Runtime hygiene (no matplotlib/simulator import, clean standalone run.py)")


if __name__ == "__main__":
    test_joint_monotonicity()
    test_explainer_compliance()
    test_tenure_consistency()
    test_adversarial_cases()
    test_runtime_hygiene()
