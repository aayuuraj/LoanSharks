"""Interface 2: Bilingual (English & Hindi) borrower decision explainer stub.

Frozen signature:
    generate_reason(
        borrower: dict, offer_amount: float, offer_tenure: int, binding_reason: str
    ) -> tuple[str, str]

Replace with Teammate B's final Hindi/English templates later with zero refactoring.
"""


def generate_reason(
    borrower: dict, offer_amount: float, offer_tenure: int, binding_reason: str
) -> tuple[str, str]:
    """Returns (reason_en, reason_hi), 1-3 plain sentences each, non-empty."""
    req_amt = int(round(float(borrower["request"]["amount"])))
    amt = int(round(float(offer_amount)))
    ten = int(offer_tenure)

    if binding_reason == "full_approval" and amt > 0:
        en = (
            f"We can offer the full Rs {amt:,} you requested for {ten} months based on your repayment record. "
            "Paying every EMI on or before the due date helps keep you eligible for higher limits in the future."
        )
        hi = (
            f"आपके पिछले भुगतान रिकॉर्ड के आधार पर हम आपको माँगी गई पूरी राशि ₹{amt:,} {ten} महीने के लिए दे सकते हैं। "
            "हर ईएमआई समय पर चुकाने से भविष्य में आपकी लोन सीमा बढ़ाने की पात्रता बनी रहेगी।"
        )
        return en, hi

    if binding_reason == "declined_written_off" or (amt == 0 and binding_reason == "declined_written_off"):
        en = (
            f"We are unable to approve your request for Rs {req_amt:,} right now because a previous loan on your account was written off. "
            "Clearing any pending dues and maintaining regular on-time payments on active credit can help rebuild eligibility over time."
        )
        hi = (
            f"आपके खाते में पहले एक लोन राइट-ऑफ होने के कारण हम अभी ₹{req_amt:,} का अनुरोध मंज़ूर नहीं कर पा रहे हैं। "
            "बकाया राशि चुकाने और अन्य सक्रिय खातों में नियमित समय पर भुगतान करने से समय के साथ पात्रता सुधर सकती है।"
        )
        return en, hi

    if amt == 0:
        if binding_reason == "active_loan_cap":
            en = (
                f"We cannot offer a new loan against your Rs {req_amt:,} request while an active loan already takes up your monthly repayment capacity. "
                "Closing or paying down your current active loan on time can help you qualify for a fresh offer next time."
            )
            hi = (
                f"मौजूदा सक्रिय लोन के कारण अभी आपकी मासिक भुगतान क्षमता सीमित है, इसलिए हम ₹{req_amt:,} का नया लोन नहीं दे पा रहे हैं। "
                "अपना मौजूदा सक्रिय लोन समय पर पूरा करने या कम करने से अगली बार नए ऑफर की संभावना बढ़ सकती है।"
            )
            return en, hi
        if binding_reason == "late_history_cap":
            en = (
                f"We are unable to approve your Rs {req_amt:,} request right now due to past payment delays in your loan history. "
                "Completing future repayments without delay and applying for a smaller amount later can help improve your eligibility."
            )
            hi = (
                f"पिछले लोन में देरी से भुगतान के कारण हम अभी ₹{req_amt:,} का अनुरोध मंज़ूर नहीं कर सकते। "
                "आगे समय पर भुगतान पूरा करने और कम राशि के लिए आवेदन करने से आपकी पात्रता बेहतर हो सकती है।"
            )
            return en, hi
        if binding_reason == "income_emi_cap":
            en = (
                f"We cannot approve Rs {req_amt:,} right now because the monthly EMI would exceed a safe share of your declared income. "
                "Applying for a smaller loan amount or reducing existing monthly obligations can help you qualify next time."
            )
            hi = (
                f"मासिक ईएमआई आपकी घोषित आय के सुरक्षित हिस्से से अधिक होने के कारण हम अभी ₹{req_amt:,} मंज़ूर नहीं कर सकते। "
                "कम लोन राशि चुनने या मौजूदा मासिक देनदारियाँ घटाने से अगली बार पात्रता मिल सकती है।"
            )
            return en, hi
        en = (
            f"We cannot approve your request for Rs {req_amt:,} at this time based on our current affordability and risk assessment. "
            "Keeping existing obligations low and requesting a smaller loan amount after steady on-time payments can help you qualify next time."
        )
        hi = (
            f"वर्तमान आय और जोखिम मूल्यांकन के आधार पर हम अभी ₹{req_amt:,} का लोन मंज़ूर नहीं कर पा रहे हैं। "
            "मौजूदा देनदारियाँ कम रखने और समय पर भुगतान के बाद छोटी राशि का अनुरोध करने से अगली बार पात्रता बन सकती है।"
        )
        return en, hi

    if binding_reason == "active_loan_cap":
        en = (
            f"We can offer Rs {amt:,} for {ten} months instead of the Rs {req_amt:,} you asked for, because you already have an active loan. "
            "Paying down your active loan and repaying this offer on time can help unlock a higher limit next time."
        )
        hi = (
            f"आपका एक लोन पहले से सक्रिय होने के कारण हम माँगे गए ₹{req_amt:,} के बजाय {ten} महीने के लिए ₹{amt:,} दे सकते हैं। "
            "मौजूदा सक्रिय लोन चुकाने और इस लोन की समय पर अदायगी करने से अगली बार ज़्यादा सीमा मिल सकती है।"
        )
    elif binding_reason == "late_history_cap":
        en = (
            f"We can offer Rs {amt:,} for {ten} months against your Rs {req_amt:,} request, as earlier late payments limit the amount we can extend today. "
            "Paying every installment on time on this loan is the best way to build toward a higher limit next time."
        )
        hi = (
            f"पिछले लोन में भुगतान देरी के कारण हम आपके ₹{req_amt:,} के अनुरोध पर अभी {ten} महीने के लिए ₹{amt:,} दे सकते हैं। "
            "इस लोन की सभी किस्तें समय पर चुकाने से अगली बार आपकी सीमा बढ़ने में मदद मिलेगी।"
        )
    elif binding_reason == "income_emi_cap":
        en = (
            f"We can offer Rs {amt:,} for {ten} months instead of Rs {req_amt:,} so that your total monthly EMI stays comfortable relative to your income. "
            "Repaying this loan on time and keeping monthly commitments low can help support a larger limit next time."
        )
        hi = (
            f"आपकी मासिक ईएमआई आपकी आय के अनुसार सुरक्षित रखने के लिए हम ₹{req_amt:,} के बजाय {ten} महीने के लिए ₹{amt:,} दे सकते हैं। "
            "इस लोन को समय पर चुकाने और मासिक देनदारी कम रखने से अगली बार बड़ी सीमा मिल सकती है।"
        )
    else:  # step_up_cap or fallback partial approval
        en = (
            f"We can offer Rs {amt:,} for {ten} months instead of Rs {req_amt:,}, as your credit limit increases gradually from your previous closed loan. "
            "Repaying this loan on schedule can help you qualify for a higher amount on your next application."
        )
        hi = (
            f"पिछले बंद लोन की तुलना में आपकी क्रेडिट सीमा धीरे-धीरे बढ़ती है, इसलिए हम ₹{req_amt:,} के बजाय {ten} महीने के लिए ₹{amt:,} दे सकते हैं। "
            "इस लोन को तय समय पर चुकाने से अगले आवेदन में अधिक राशि की पात्रता बन सकती है।"
        )
    return en, hi
