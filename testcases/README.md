# How we built our test cases

We generated 100 distinct synthetic Indian small-ticket repeat borrowers (`TB-001` to `TB-100`) using a fixed-seed structural simulator (`generate_testcases.py`, `simulator.py`).

## Profile & History Distribution

- **Income & Requests**: Monthly declared income spans ₹10,000–₹60,000 across city tiers 1–4 and age bands `18-24` through `55+`. Loan requests range from ₹3,000 to ₹50,000 across 3–12 month tenures, scaled realistically to income with 20% stretched asks.
- **Loan Histories**: Each borrower has 1–4 prior loans with at least one `closed` loan, spanning on-time repayers, moderate/severe delinquency (`max_days_late` up to 40+ days), active concurrent loans, and written-off accounts.
- **Balanced Mix**: 45 clean repeaters, 35 baseline borrowers, and 20 stressed borrowers (45% active-loan share, higher late/write-off incidence), ensuring neither blind lending (`P_ladder = -₹1.89L`) nor declining everyone (`floor = 63.0`) wins.

## Ground Truth & Realism

- `repays_up_to` is bounded jointly by disposable monthly cashflow `(0.35 * income - active_emi) * min(tenure, 6)` and proven credit progression `max_closed * (2.65 + 0.35 * min(closed - 1, 3))`, discounted by `max_days_late` and active obligations with log-normal shocks, capped at `1.25 * request.amount` on conservative asks (`<= 0.65 * income`) and `1.0 * request.amount` otherwise.
- `accepts_from` draws from a Beta distribution centered near 55–75% of `request.amount`, clamped to `(0, request.amount]`.
- Every case has a unique `(profile, history, request)` tuple and complies with all PS-03 schema invariants.
