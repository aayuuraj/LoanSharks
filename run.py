#!/usr/bin/env python3
"""PS-03 The Second Loan: Risk-Based Lagrangian Policy Entry.

Usage:
    python run.py --input borrowers.jsonl --output offers.csv
"""
import argparse
import csv
import json
import os

from explainer import generate_reason
from policies import policy_lagrangian


def load_policy_config(base_dir: str) -> dict:
    cfg_path = os.path.join(base_dir, "models", "policy_config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            return json.load(f)
    return {"mu": 0.50, "emi_cap_ratio": 0.40, "accept_k": 9.0, "accept_r0": 0.62}


def decide(borrower: dict, cfg: dict) -> tuple[int, int, str, str]:
    offer_amount, offer_tenure, binding_reason = policy_lagrangian(
        borrower,
        mu=float(cfg.get("mu", 0.50)),
        emi_cap_ratio=float(cfg.get("emi_cap_ratio", 0.40)),
        accept_k=float(cfg.get("accept_k", 9.0)),
        accept_r0=float(cfg.get("accept_r0", 0.62)),
    )
    reason_en, reason_hi = generate_reason(borrower, offer_amount, offer_tenure, binding_reason)
    return offer_amount, offer_tenure, reason_en, reason_hi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    cfg = load_policy_config(base_dir)

    rows = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                borrower = json.loads(line)
                amt, ten, en, hi = decide(borrower, cfg)
                rows.append((borrower["case_id"], amt, ten, en, hi))

    rows.sort(key=lambda r: r[0])
    with open(args.output, "w", newline="", encoding="utf-8") as out:
        w = csv.writer(out)
        w.writerow(["case_id", "offer_amount", "offer_tenure_months", "reason_en", "reason_hi"])
        for row in rows:
            w.writerow(row)


if __name__ == "__main__":
    main()
