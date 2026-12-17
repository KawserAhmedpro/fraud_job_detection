"""Contextual rule-based scam warning engine and overall safety assessment.

Strictly separated from ML model probabilities and learned linear feature weights.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WHITESPACE_RE = re.compile(r"\s+")

# Contextual negation / legitimate policy guards
_FEE_NEGATION_RE = re.compile(
    r"\b(?:never\s+(?:charge|ask|require)|do\s+not\s+(?:charge|require)|does\s+not\s+(?:charge|require)|"
    r"no\s+(?:upfront\s+)?(?:application|recruitment|training|processing|onboarding|registration)?\s*fees?|"
    r"without\s+(?:any\s+)?fees?|zero\s+(?:cost|fees?)|free\s+of\s+charge)\b",
    re.IGNORECASE,
)
_FREE_EQUIPMENT_RE = re.compile(
    r"\b(?:provided\s+(?:free(?:\s+of\s+charge)?|by\s+(?:the\s+)?company|at\s+no\s+cost)|"
    r"company\s+(?:provides|supplies|issues)\s+(?:all\s+)?(?:necessary\s+)?(?:equipment|laptop|hardware)|"
    r"supplied\s+at\s+no\s+(?:cost|charge))\b",
    re.IGNORECASE,
)
_POST_HIRE_BANK_RE = re.compile(
    r"\b(?:after\s+(?:hiring|you\s+are\s+hired|offer\s+acceptance|signing|onboarding)|"
    r"once\s+(?:hired|employed|an\s+offer\s+is\s+accepted)|"
    r"upon\s+(?:hiring|formal\s+offer|start\s+date)|"
    r"post[-\s]?offer|for\s+payroll\s+(?:setup|purposes)?\s*(?:after|once|upon))\b",
    re.IGNORECASE,
)
_BANK_AFTER_HIRE_PHRASE_RE = re.compile(
    r"\b(?:collected|requested|needed|submitted|completed)\s+(?:only\s+)?(?:after\s+hiring|once\s+hired|upon\s+hiring|post[-\s]?offer)\b",
    re.IGNORECASE,
)

# Rule patterns evaluated per sentence
_UPFRONT_FEE_RE = re.compile(
    r"\b(?:(?:application|registration|training|processing|onboarding|verification|background\s+check|administrative|security)\s+"
    r"(?:fee|deposit|charge|payment)|"
    r"(?:pay|submit|send|cover|remit)\s+(?:a\s+|an\s+)?(?:small\s+|refundable\s+)?(?:\$?\d+\s+)?(?:fee|deposit|charge))\b",
    re.IGNORECASE,
)

_MANDATORY_EQUIP_RE = re.compile(
    r"\b(?:(?:required|must|need|asked|expected)\s+to\s+(?:purchase|buy|order|procure|pay\s+for)\s+"
    r"(?:(?:your|their|the|an?)\s+)?(?:own\s+)?(?:equipment|laptop|workstation|tablet|phone|software|hardware|starter\s+kit|home\s+office\s+(?:setup|equipment))|"
    r"(?:purchase|buy)\s+(?:equipment|software|materials|kit|workstation)\s+(?:before|prior\s+to)\s+(?:onboarding|starting|orientation|training))\b",
    re.IGNORECASE,
)

_DESIGNATED_VENDOR_RE = re.compile(
    r"\b(?:(?:designated|approved|authorized|accredited|company[-\s]?selected|specified)\s+"
    r"(?:vendor|supplier|distributor|merchant|dealer|portal)|"
    r"(?:order|purchase|buy)\s+(?:directly\s+)?(?:from|through|via)\s+(?:our|the)\s+"
    r"(?:designated|approved|authorized|partner)\s+(?:vendor|supplier|store|portal))\b",
    re.IGNORECASE,
)

_REIMBURSEMENT_SPEND_RE = re.compile(
    r"\b(?:(?:reimbursed|refunded)\s+(?:on\s+your\s+first\s+paycheck|after\s+(?:onboarding|training|starting|receipt|verification)|later|in\s+full)|"
    r"(?:full|100%)\s+reimbursement\s+(?:after|upon)|"
    r"spend\s+your\s+own\s+(?:money|funds).*?reimburs)\b",
    re.IGNORECASE,
)

_BANKING_MENTION_RE = re.compile(
    r"\b(?:bank\s+account|routing\s+number|account\s+number|\biban\b|\bswift\b|direct\s+deposit\s+(?:form|details|info|credentials)|banking\s+(?:details|information))\b",
    re.IGNORECASE,
)
_PRE_OFFER_TIMING_RE = re.compile(
    r"\b(?:with\s+your\s+application|during\s+(?:the\s+)?(?:application|interview|screening)|"
    r"before\s+(?:onboarding|an?\s+(?:offer|interview|employment\s+agreement)|starting)|"
    r"prior\s+to\s+(?:the\s+)?(?:offer|agreement|interview)|upfront|immediately|right\s+away|to\s+proceed)\b",
    re.IGNORECASE,
)

_SENSITIVE_PII_RE = re.compile(
    r"\b(?:social\s+security(?:\s+number)?|\bssn\b|credit\s+card\s+(?:number|details|info)|"
    r"debit\s+card\s+(?:number|details|pin)|\bcvv\b|passport\s+(?:copy|scan|photo)|"
    r"driver'?s?\s+license\s+(?:copy|scan|photo)|tax\s+id\s+(?:copy|upfront))\b",
    re.IGNORECASE,
)

_CRYPTO_WIRE_RE = re.compile(
    r"\b(?:western\s+union|moneygram|"
    r"(?:pay|send|transfer|deposit|purchase|remit|buy|submit|accept)\b[^.!?\n]{0,45}\b"
    r"(?:bitcoin|\bbtc\b|\busdt\b|ethereum|crypto(?:currency)?|gift\s+cards?|wire\s+transfer|\bzelle\b|\bcash\s*app\b|\bvenmo\b)|"
    r"(?:bitcoin|\bbtc\b|\busdt\b|crypto(?:currency)?|gift\s+cards?|wire\s+transfer)\s+(?:payment|transfer|deposit|fee|only))\b",
    re.IGNORECASE,
)

_NO_INTERVIEW_RE = re.compile(
    r"\b(?:no\s+interview\s+(?:required|needed|necessary)|without\s+(?:any\s+)?(?:formal\s+)?interview|"
    r"guaranteed\s+(?:selection|hiring|job\s+offer|placement)|hired\s+(?:on\s+the\s+spot|automatically|immediately\s+without)|"
    r"skip\s+(?:the\s+)?interview)\b",
    re.IGNORECASE,
)

_UNREALISTIC_EARNINGS_RE = re.compile(
    r"\b(?:guaranteed\s+(?:daily|weekly)?\s*(?:income|pay|earnings|salary)|"
    r"(?:earn|make)\s+\$?\d{3,5}\s*(?:a|per)\s*(?:day|week)|"
    r"(?:earn|make)\s+\$?\d{3,5}\s*(?:daily|weekly)|"
    r"get\s+paid\s+daily.*?(?:minimal|no\s+experience|from\s+home)|"
    r"(?:\$\d{3,4}\s*/\s*(?:day|wk)|minimal\s+work.*?\$\d{3,4}))\b",
    re.IGNORECASE,
)
_MINIMAL_EFFORT_RE = re.compile(
    r"\b(?:no\s+experience\s+(?:needed|required)|minimal\s+(?:effort|work)|1-?2\s+hours\s+(?:a|per)\s+day|easy\s+money)\b",
    re.IGNORECASE,
)

_MESSAGING_ONLY_RE = re.compile(
    r"\b(?:(?:via|on|through|over)\s+(?:whatsapp|telegram|signal|google\s+hangouts|skype\s+text)|"
    r"(?:whatsapp|telegram)\s+(?:interview|only|recruiter|hr)|"
    r"[A-Za-z0-9._%+-]+@(?:gmail|yahoo|hotmail|outlook|aol|protonmail)\.com)\b",
    re.IGNORECASE,
)

_URGENCY_RE = re.compile(
    r"\b(?:within\s+\d+\s+hours|immediately|right\s+away|today\s+only|urgent(?:ly)?\s+(?:complete|send|submit|pay))\b",
    re.IGNORECASE,
)
_PAYMENT_ACTION_RE = re.compile(
    r"\b(?:pay\s+(?:a|an|the|this|your|upfront)|payment|make\s+a\s+deposit|wire\s+(?:funds|money)|"
    r"transfer\s+(?:funds|money)|send\s+(?:money|funds|payment)|submit\s+(?:bank|banking|a\s+fee)|upfront\s+fee)\b",
    re.IGNORECASE,
)

_CHECK_FORWARD_RE = re.compile(
    r"\b(?:(?:cash|deposit|mobile\s+deposit)\s+(?:a|the|an)?\s*check.*?(?:forward|send|wire|transfer|vendor|back|portion)|"
    r"forward\s+(?:the\s+)?(?:remaining|excess|funds)|check\s+reimbursement\s+scheme)\b",
    re.IGNORECASE,
)


def _split_sentences(text: str) -> list[str]:
    if not text:
        return []
    parts = _SENTENCE_SPLIT_RE.split(text)
    return [_WHITESPACE_RE.sub(" ", p).strip() for p in parts if p and p.strip()]


def _clip_evidence(sentence: str, max_len: int = 240) -> str:
    return sentence if len(sentence) <= max_len else sentence[: max_len - 3].rstrip() + "..."


def _add_warning(
    found: dict[str, dict[str, str]],
    rule_id: str,
    title: str,
    severity: str,
    matched_text: str,
    sentence: str,
    description: str,
    recommendation: str,
) -> None:
    if rule_id in found:
        return
    found[rule_id] = {
        "id": rule_id,
        "title": title,
        "severity": severity,
        "matched_text": matched_text,
        "matched_evidence": _clip_evidence(sentence),
        "description": description,
        "recommendation": recommendation,
    }


def detect_warning_indicators(
    raw_fields: Mapping[str, Any],
    mode: str = "quick",
) -> list[dict[str, str]]:
    """Detect contextual heuristic warning indicators without modifying ML scores."""
    text_parts = [
        str(raw_fields.get(k) or "")
        for k in ("full_text", "title", "company_profile", "description", "requirements", "benefits", "salary_range")
    ]
    combined_raw = "\n".join(part for part in text_parts if part.strip())
    sentences = _split_sentences(combined_raw)
    found: dict[str, dict[str, str]] = {}

    for sent in sentences:
        # 1. Upfront application, registration or training fees (with negation guard)
        m = _UPFRONT_FEE_RE.search(sent)
        if m and not _FEE_NEGATION_RE.search(sent):
            _add_warning(
                found,
                rule_id="upfront_fees",
                title="Upfront Fee or Deposit Requirement",
                severity="high",
                matched_text=m.group(0),
                sentence=sent,
                description="The posting mentions an application, registration, training, or processing fee paid by the candidate.",
                recommendation="Legitimate employers bear recruitment and onboarding costs; decline any job asking for upfront fees.",
            )

        # 2. Mandatory equipment purchases before onboarding (with free-equipment guard)
        m = _MANDATORY_EQUIP_RE.search(sent)
        if m and not _FREE_EQUIPMENT_RE.search(sent):
            _add_warning(
                found,
                rule_id="mandatory_equipment_purchase",
                title="Pre-Onboarding Equipment Purchase Required",
                severity="high",
                matched_text=m.group(0),
                sentence=sent,
                description="Candidates are instructed to buy laptops, software, or starter kits prior to formal onboarding.",
                recommendation="Confirm with the verified corporate HR team; never purchase equipment out-of-pocket before employment begins.",
            )

        # 3. Purchases through employer-designated vendors
        m = _DESIGNATED_VENDOR_RE.search(sent)
        if m:
            _add_warning(
                found,
                rule_id="designated_vendor_purchase",
                title="Employer-Designated Vendor Purchase",
                severity="high",
                matched_text=m.group(0),
                sentence=sent,
                description="Directing applicants to buy supplies from a specific 'approved' vendor is a hallmark of advance-fee job scams.",
                recommendation="Do not send money to third-party vendors recommended during recruitment.",
            )

        # 4. Reimbursement promises after employee spending
        m = _REIMBURSEMENT_SPEND_RE.search(sent)
        if m and not _FREE_EQUIPMENT_RE.search(sent):
            _add_warning(
                found,
                rule_id="reimbursement_after_spending",
                title="Spend-First Reimbursement Promise",
                severity="high",
                matched_text=m.group(0),
                sentence=sent,
                description="Promising reimbursement on a future paycheck after candidate spending transfers financial risk to the applicant.",
                recommendation="Refuse arrangements requiring personal funds upfront with promised reimbursement later.",
            )

        # 5. Banking details requested before employment agreement (guarded against post-hire payroll statements)
        m = _BANKING_MENTION_RE.search(sent)
        if m:
            is_post_hire = bool(_POST_HIRE_BANK_RE.search(sent) or _BANK_AFTER_HIRE_PHRASE_RE.search(sent))
            if not is_post_hire and _PRE_OFFER_TIMING_RE.search(sent):
                _add_warning(
                    found,
                    rule_id="pre_offer_banking_details",
                    title="Pre-Offer Banking Information Request",
                    severity="high",
                    matched_text=m.group(0),
                    sentence=sent,
                    description="Bank account or direct-deposit details appear to be requested prior to a signed employment offer.",
                    recommendation="Only provide payroll banking information through an authenticated HR portal after receiving a signed offer.",
                )

        # 6. Sensitive financial / identity PII requests
        m = _SENSITIVE_PII_RE.search(sent)
        if m and not _POST_HIRE_BANK_RE.search(sent):
            _add_warning(
                found,
                rule_id="sensitive_financial_pii",
                title="Sensitive Identity or Card Information Request",
                severity="high",
                matched_text=m.group(0),
                sentence=sent,
                description="Requests for SSN, passport scans, credit/debit card numbers, or CVV in a job circular pose identity-theft risk.",
                recommendation="Never share government ID scans, SSN, or card details via email or unverified application forms.",
            )

        # 7. Cryptocurrency, gift card or wire payments
        m = _CRYPTO_WIRE_RE.search(sent)
        if m:
            _add_warning(
                found,
                rule_id="crypto_giftcard_wire_payment",
                title="Irreversible Payment Method Mentioned",
                severity="high",
                matched_text=m.group(0),
                sentence=sent,
                description="References to cryptocurrency, gift cards, wire transfers, or peer-to-peer payment apps during hiring are high-risk.",
                recommendation="Never pay or receive recruitment-related funds via crypto, gift cards, or wire services.",
            )

        # 8. Guaranteed selection without interview
        m = _NO_INTERVIEW_RE.search(sent)
        if m:
            _add_warning(
                found,
                rule_id="guaranteed_no_interview",
                title="Guaranteed Hiring Without Interview",
                severity="high",
                matched_text=m.group(0),
                sentence=sent,
                description="Claiming guaranteed selection or an immediate job offer without an interview bypasses normal vetting.",
                recommendation="Verify the hiring process directly on the company's official careers site.",
            )

        # 9. Unrealistic earnings with minimal work
        m = _UNREALISTIC_EARNINGS_RE.search(sent)
        if m:
            sev = "high" if _MINIMAL_EFFORT_RE.search(sent) else "medium"
            _add_warning(
                found,
                rule_id="unrealistic_earnings",
                title="Unrealistic Guaranteed Compensation",
                severity=sev,
                matched_text=m.group(0),
                sentence=sent,
                description="Promised daily or weekly payouts appear disproportionate to minimal stated qualifications or effort.",
                recommendation="Benchmark the advertised pay against standard market salaries for this role.",
            )

        # 10. Messaging-app-only or free webmail recruitment
        m = _MESSAGING_ONLY_RE.search(sent)
        if m:
            _add_warning(
                found,
                rule_id="messaging_app_only_hiring",
                title="Off-Platform Messaging or Free Webmail Contact",
                severity="medium",
                matched_text=m.group(0),
                sentence=sent,
                description="Conducting hiring through chat apps or free webmail domains makes recruiter identity harder to verify.",
                recommendation="Verify the recruiter using an official corporate email domain and company directory.",
            )

        # 11. Urgent payment pressure
        m_urg = _URGENCY_RE.search(sent)
        m_pay = _PAYMENT_ACTION_RE.search(sent)
        if m_urg and m_pay and not _FEE_NEGATION_RE.search(sent) and not _POST_HIRE_BANK_RE.search(sent):
            _add_warning(
                found,
                rule_id="urgent_payment_pressure",
                title="Urgent Financial Action Pressure",
                severity="high",
                matched_text=f"{m_urg.group(0)} ... {m_pay.group(0)}",
                sentence=sent,
                description="Combining strict time pressure with requests for funds or financial details is a common social-engineering tactic.",
                recommendation="Pause and independently verify the organization before acting on any urgent payment deadline.",
            )

        # 12. Check deposit and money forwarding schemes
        m = _CHECK_FORWARD_RE.search(sent)
        if m:
            _add_warning(
                found,
                rule_id="check_deposit_forwarding",
                title="Check Deposit & Money Forwarding Pattern",
                severity="high",
                matched_text=m.group(0),
                sentence=sent,
                description="Asking an employee to deposit a check and forward funds elsewhere is a classic counterfeit-check scam.",
                recommendation="Never cash checks and transfer funds to third parties on behalf of an employer.",
            )

    if mode == "detailed":
        company_profile = str(raw_fields.get("company_profile") or "").strip()
        if not company_profile:
            _add_warning(
                found,
                rule_id="missing_company_profile",
                title="Missing Company Profile",
                severity="medium",
                matched_text="(empty company_profile)",
                sentence="No company profile background was provided in the structured posting.",
                description="Structured listings lacking verifiable company background warrant independent employer research.",
                recommendation="Confirm the employer's legal registration, official website, and active LinkedIn presence.",
            )

    # Sort highest severity first for clean UI presentation
    sev_order = {"high": 0, "medium": 1, "low": 2}
    return sorted(found.values(), key=lambda w: sev_order.get(w["severity"], 3))


def compute_overall_assessment(
    ml_predicted_label: int,
    ml_risk_level: str,
    warnings: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Combine ML model classification and contextual rules into a separate overall assessment.

    Preserves ML outputs untouched and explicitly explains any ML vs. heuristic disagreement.
    """
    high_warnings = [w for w in warnings if w.get("severity") == "high"]
    medium_warnings = [w for w in warnings if w.get("severity") == "medium"]

    if ml_predicted_label == 1 or ml_risk_level == "High" or len(high_warnings) > 0:
        overall = "High concern"
        if ml_predicted_label == 1 and len(high_warnings) > 0:
            reason = (
                f"Both the ML classifier (High risk) and {len(high_warnings)} high-severity contextual "
                f"rule(s) indicate significant fraud risk."
            )
        elif ml_predicted_label == 1:
            reason = "The ML classifier exceeded the calibrated fraud decision threshold."
        else:
            reason = (
                f"Detected {len(high_warnings)} high-severity contextual warning(s) "
                f"({', '.join(w['title'] for w in high_warnings[:2])})."
            )
    elif ml_risk_level == "Moderate" or len(medium_warnings) > 0:
        overall = "Review recommended"
        if ml_risk_level == "Moderate" and len(medium_warnings) > 0:
            reason = "Elevated ML risk score combined with medium-severity contextual warning indicators."
        elif ml_risk_level == "Moderate":
            reason = "ML risk score falls in the moderate caution band below the fraud threshold."
        else:
            reason = (
                f"Detected {len(medium_warnings)} medium-severity contextual warning(s) "
                f"warranting manual employer verification."
            )
    else:
        overall = "Low concern"
        reason = "Low ML fraud probability and no material contextual warning indicators detected."

    # Explicit ML vs. heuristic disagreement analysis
    disagreement_detected = False
    disagreement_note: str | None = None

    if ml_predicted_label == 0 and (len(high_warnings) > 0 or len(medium_warnings) > 0):
        disagreement_detected = True
        disagreement_note = (
            "ML vs. Contextual Rule Disagreement: The ML text classifier scored the posting's overall "
            "wording below its fraud threshold (common when a suspicious posting uses polished corporate phrasing), "
            "but contextual rules flagged explicit onboarding, payment, or recruitment red flags."
        )
    elif ml_predicted_label == 1 and len(warnings) == 0:
        disagreement_detected = True
        disagreement_note = (
            "ML vs. Contextual Rule Note: The ML classifier flagged statistical similarity to historical "
            "fraudulent postings, while no explicit payment or off-platform heuristic rule matched."
        )

    return {
        "overall_assessment": overall,
        "overall_assessment_reason": reason,
        "disagreement_detected": disagreement_detected,
        "disagreement_note": disagreement_note,
    }
