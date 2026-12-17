#!/usr/bin/env python3
"""Deterministic English and Hindi loan decision explanations for PS-03."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def _split_sentences(text: str) -> list[str]:
    """Split text on sentence endings while ignoring decimal points."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?।])\s+", cleaned)
    return [p.strip() for p in parts if p.strip()]


def _validate_sentences(text: str, label: str) -> str:
    """Ensure explanation is non-empty and within 1 to 3 sentences."""
    sentences = _split_sentences(text)
    if not sentences:
        raise ValueError(f"{label} explanation cannot be empty.")
    if len(sentences) > 3:
        sentences = sentences[:3]
    return " ".join(sentences)


def summarize_history(history: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract simple, non-sensitive repayment signals from loan history."""
    closed_loans = [loan for loan in history if loan.get("status") == "closed"]
    active_loans = [loan for loan in history if loan.get("status") == "active"]
    written_off_loans = [loan for loan in history if loan.get("status") == "written_off"]

    max_late_days = max((int(loan.get("max_days_late", 0)) for loan in history), default=0)
    last_closed_amount = 0
    if closed_loans:
        latest_closed = max(closed_loans, key=lambda loan: loan.get("disbursed_on") or "")
        last_closed_amount = int(latest_closed.get("amount", 0))

    return {
        "closed_count": len(closed_loans),
        "active_count": len(active_loans),
        "written_off_count": len(written_off_loans),
        "has_active_loan": len(active_loans) > 0,
        "has_written_off": len(written_off_loans) > 0,
        "max_late_days": max_late_days,
        "last_closed_amount": last_closed_amount,
    }


def explain_decision(
    borrower: dict[str, Any],
    offer_amount: int,
    offer_tenure_months: int,
) -> tuple[str, str]:
    """Return deterministic (reason_en, reason_hi), 1-3 plain sentences each."""
    request = borrower.get("request", {})
    requested_amount = int(request.get("amount", 0))
    tenure = int(offer_tenure_months or request.get("tenure_months", 1))
    signals = summarize_history(borrower.get("history", []))

    offer = int(offer_amount)
    has_active = signals["has_active_loan"]
    has_writeoff = signals["has_written_off"]
    late_days = signals["max_late_days"]

    if offer <= 0:
        if has_active:
            reason_en = (
                "We cannot offer a new loan right now while your current loan is still active. "
                "Please finish repaying your active loan on time, and you can apply again to build toward a higher limit."
            )
            reason_hi = (
                "आपका मौजूदा लोन अभी चल रहा है, इसलिए अभी नया लोन नहीं दिया जा सकता। "
                "कृपया वर्तमान लोन समय पर पूरा करें, उसके बाद आप अगली बार बेहतर सीमा के लिए फिर आवेदन कर सकते हैं।"
            )
        elif has_writeoff or late_days >= 15:
            reason_en = (
                "We cannot offer a new loan at this stage because a past loan had a notable delay or settlement gap. "
                "Making timely payments on future obligations and keeping steady account activity can help you qualify next time."
            )
            reason_hi = (
                "पिछले लोन में काफ़ी देरी या बकाया स्थिति के कारण अभी नया लोन नहीं दिया जा सकता। "
                "आगे समय पर भुगतान और नियमित खाता गतिविधि से अगली बार पात्रता बेहतर हो सकती है।"
            )
        else:
            reason_en = (
                "We are unable to approve a new loan offer based on your current repayment record. "
                "Paying upcoming dues on time and maintaining regular activity can help improve your limit next time."
            )
            reason_hi = (
                "आपके मौजूदा भुगतान रिकॉर्ड के आधार पर अभी नया लोन नहीं दिया जा सकता। "
                "आगे की किस्तें समय पर चुकाने और नियमित गतिविधि रखने से अगली बार सीमा बढ़ने में मदद मिल सकती है।"
            )
        return (
            _validate_sentences(reason_en, "reason_en"),
            _validate_sentences(reason_hi, "reason_hi"),
        )

    if offer < requested_amount:
        if late_days > 0:
            en_middle = "Because there was a past payment delay, we are starting with a smaller step-up offer."
            hi_middle = "पिछले भुगतान में देरी होने के कारण अभी हम थोड़ी कम बढ़त के साथ लोन दे रहे हैं।"
        elif has_active:
            en_middle = "Since you have an active loan running, we are offering a measured amount for now."
            hi_middle = "आपका एक लोन पहले से चल रहा है, इसलिए अभी हम सीमित राशि का प्रस्ताव दे रहे हैं।"
        else:
            en_middle = "We raise credit limits gradually so monthly repayments stay manageable."
            hi_middle = "मासिक किस्तें आसानी से चुक सकें, इसलिए हम लोन की सीमा धीरे-धीरे बढ़ाते हैं।"

        reason_en = (
            f"We can offer {offer} rupees for {tenure} months instead of the {requested_amount} rupees requested. "
            f"{en_middle} Repaying this loan on time helps you work toward a higher limit next time."
        )
        reason_hi = (
            f"आपके माँगे गए {requested_amount} रुपये के बजाय अभी हम {tenure} महीनों के लिए {offer} रुपये दे सकते हैं। "
            f"{hi_middle} इस लोन को समय पर चुकाने से अगली बार ज़्यादा सीमा पाने में मदद मिलेगी।"
        )
        return (
            _validate_sentences(reason_en, "reason_en"),
            _validate_sentences(reason_hi, "reason_hi"),
        )

    en_extra = (
        "Keeping payments on schedule even after a minor past delay helps support future limit increases."
        if late_days > 0
        else "Continuing to repay on time supports higher limits on future requests."
    )
    hi_extra = (
        "पिछली छोटी देरी के बाद भी समय पर भुगतान जारी रखने से आगे सीमा बढ़ाने में मदद मिलती है।"
        if late_days > 0
        else "समय पर भुगतान जारी रखने से आगे के आवेदनों में ज़्यादा सीमा मिल सकती है।"
    )

    reason_en = (
        f"We can offer the full {offer} rupees you requested for {tenure} months. "
        f"{en_extra}"
    )
    reason_hi = (
        f"हम आपको {tenure} महीनों के लिए माँगी गई पूरी राशि {offer} रुपये दे सकते हैं। "
        f"{hi_extra}"
    )
    return (
        _validate_sentences(reason_en, "reason_en"),
        _validate_sentences(reason_hi, "reason_hi"),
    )


def generate_reason(
    borrower: dict[str, Any],
    offer_amount: float,
    offer_tenure: int,
    binding_reason: str,
) -> tuple[str, str]:
    """Track 1 policy compatibility wrapper returning validated (reason_en, reason_hi)."""
    req_amt = int(round(float(borrower["request"]["amount"])))
    amt = int(round(float(offer_amount)))
    ten = int(offer_tenure)

    if binding_reason == "full_approval" and amt > 0:
        en, hi = explain_decision(borrower, amt, ten)
        return en, hi

    if binding_reason == "declined_written_off":
        en = (
            f"We are unable to approve your request for {req_amt} rupees right now because a previous loan on your account was written off. "
            "Clearing any pending dues and maintaining regular on-time payments on active credit can help rebuild eligibility over time."
        )
        hi = (
            f"आपके खाते में पहले एक लोन राइट-ऑफ होने के कारण हम अभी {req_amt} रुपये का अनुरोध मंज़ूर नहीं कर पा रहे हैं। "
            "बकाया राशि चुकाने और अन्य सक्रिय खातों में नियमित समय पर भुगतान करने से समय के साथ पात्रता सुधर सकती है।"
        )
        return _validate_sentences(en, "reason_en"), _validate_sentences(hi, "reason_hi")

    if amt <= 0:
        if binding_reason == "active_loan_cap":
            en = (
                f"We cannot offer a new loan against your {req_amt} rupees request while an active loan already takes up your monthly repayment capacity. "
                "Closing or paying down your current active loan on time can help you qualify for a fresh offer next time."
            )
            hi = (
                f"मौजूदा सक्रिय लोन के कारण अभी आपकी मासिक भुगतान क्षमता सीमित है, इसलिए हम {req_amt} रुपये का नया लोन नहीं दे पा रहे हैं। "
                "अपना मौजूदा सक्रिय लोन समय पर पूरा करने या कम करने से अगली बार नए ऑफर की संभावना बढ़ सकती है।"
            )
        elif binding_reason == "late_history_cap":
            en = (
                f"We are unable to approve your {req_amt} rupees request right now due to past payment delays in your loan history. "
                "Completing future repayments without delay and applying for a smaller amount later can help improve your eligibility."
            )
            hi = (
                f"पिछले लोन में देरी से भुगतान के कारण हम अभी {req_amt} रुपये का अनुरोध मंज़ूर नहीं कर सकते। "
                "आगे समय पर भुगतान पूरा करने और कम राशि के लिए आवेदन करने से आपकी पात्रता बेहतर हो सकती है।"
            )
        elif binding_reason == "income_emi_cap":
            en = (
                f"We cannot approve {req_amt} rupees right now because the monthly EMI would exceed a safe share of your declared income. "
                "Applying for a smaller loan amount or reducing existing monthly obligations can help you qualify next time."
            )
            hi = (
                f"मासिक ईएमआई आपकी घोषित आय के सुरक्षित हिस्से से अधिक होने के कारण हम अभी {req_amt} रुपये मंज़ूर नहीं कर सकते। "
                "कम लोन राशि चुनने या मौजूदा मासिक देनदारियाँ घटाने से अगली बार पात्रता मिल सकती है।"
            )
        else:
            return explain_decision(borrower, 0, ten)
        return _validate_sentences(en, "reason_en"), _validate_sentences(hi, "reason_hi")

    if binding_reason == "active_loan_cap":
        en = (
            f"We can offer {amt} rupees for {ten} months instead of the {req_amt} rupees you asked for, because you already have an active loan. "
            "Paying down your active loan and repaying this offer on time can help unlock a higher limit next time."
        )
        hi = (
            f"आपका एक लोन पहले से सक्रिय होने के कारण हम माँगे गए {req_amt} रुपये के बजाय {ten} महीने के लिए {amt} रुपये दे सकते हैं। "
            "मौजूदा सक्रिय लोन चुकाने और इस लोन की समय पर अदायगी करने से अगली बार ज़्यादा सीमा मिल सकती है।"
        )
    elif binding_reason == "late_history_cap":
        en = (
            f"We can offer {amt} rupees for {ten} months against your {req_amt} rupees request, as earlier late payments limit the amount we can extend today. "
            "Paying every installment on time on this loan is the best way to build toward a higher limit next time."
        )
        hi = (
            f"पिछले लोन में भुगतान देरी के कारण हम आपके {req_amt} रुपये के अनुरोध पर अभी {ten} महीने के लिए {amt} रुपये दे सकते हैं। "
            "इस लोन की सभी किस्तें समय पर चुकाने से अगली बार आपकी सीमा बढ़ने में मदद मिलेगी।"
        )
    elif binding_reason == "income_emi_cap":
        en = (
            f"We can offer {amt} rupees for {ten} months instead of {req_amt} rupees so that your total monthly EMI stays comfortable relative to your income. "
            "Repaying this loan on time and keeping monthly commitments low can help support a larger limit next time."
        )
        hi = (
            f"आपकी मासिक ईएमआई आपकी आय के अनुसार सुरक्षित रखने के लिए हम {req_amt} रुपये के बजाय {ten} महीने के लिए {amt} रुपये दे सकते हैं। "
            "इस लोन को समय पर चुकाने और मासिक देनदारी कम रखने से अगली बार बड़ी सीमा मिल सकती है।"
        )
    else:
        return explain_decision(borrower, amt, ten)

    return _validate_sentences(en, "reason_en"), _validate_sentences(hi, "reason_hi")


def preview_on_sample(sample_path: str = "sample/borrowers.jsonl") -> None:
    """Quick smoke test using sample/borrowers.jsonl with a simple placeholder policy."""
    path = Path(sample_path)
    if not path.exists():
        print(f"Sample file not found: {sample_path}")
        return

    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            b = json.loads(line)
            sig = summarize_history(b["history"])
            req_amt = int(b["request"]["amount"])
            req_ten = int(b["request"]["tenure_months"])

            if sig["has_active_loan"] or sig["max_late_days"] >= 15:
                amt = 0
            elif sig["max_late_days"] > 0:
                amt = min(req_amt, max(1000, int(sig["last_closed_amount"] * 1.2)))
            else:
                amt = min(req_amt, sig["last_closed_amount"] * 2)

            en, hi = explain_decision(b, amt, req_ten)
            print(f"=== {b['case_id']} -> offer={amt}, tenure={req_ten}m ===")
            print("EN:", en)
            print("HI:", hi)
            print()


if __name__ == "__main__":
    preview_on_sample()
