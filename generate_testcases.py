"""Generate 100 diverse, schema-valid PS-03 test cases in testcases/borrowers.jsonl."""
import json
import os

from simulator import generate_cohort


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(base_dir, "testcases", "borrowers.jsonl")

    # Balanced mix: 45 clean repeaters + 35 standard baseline + 20 stressed active/late/risk traps
    part_clean = generate_cohort(
        n=45,
        seed=2025,
        capacity_scale=1.30,
        active_loan_prob=0.03,
        written_off_prob=0.0,
        late_prob_scale=0.15,
        prefix="T03-CLN",
    )
    part_base = generate_cohort(
        n=35,
        seed=2026,
        active_loan_prob=0.14,
        written_off_prob=0.03,
        late_prob_scale=1.0,
        prefix="T03-STD",
    )
    part_stress = generate_cohort(
        n=20,
        seed=2027,
        capacity_scale=0.80,
        active_loan_prob=0.45,
        written_off_prob=0.08,
        late_prob_scale=1.35,
        prefix="T03-STR",
    )

    cases = part_clean + part_base + part_stress
    for idx, c in enumerate(cases, 1):
        c["case_id"] = f"TB-{idx:03d}"

    with open(out_path, "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Wrote {len(cases)} test cases to {out_path}")


if __name__ == "__main__":
    main()
