"""Regression tests for contextual warning rules, negations, and hybrid overall assessment."""

import joblib
import pandas as pd

from ml.config import QUICK_MODEL_PATH
from ml.preprocessing import clean_record
from ml.warnings import compute_overall_assessment, detect_warning_indicators


def test_professionally_worded_suspicious_posting_triggers_high_concern_despite_low_ml() -> None:
    """Polished corporate scam phrasing must trigger contextual high warnings and disagreement."""
    polished_scam = (
        "Northbridge Global Logistics is expanding its remote procurement operations team. "
        "Successful applicants are required to purchase their own workstation and starter kit "
        "through our designated vendor prior to onboarding; expenses will be reimbursed on your "
        "first paycheck. Please provide your bank account and routing number with your application "
        "to expedite setup, and submit a $65 administrative fee immediately to complete registration."
    )
    warnings = detect_warning_indicators({"full_text": polished_scam}, mode="quick")
    rule_ids = {w["id"] for w in warnings}

    assert "mandatory_equipment_purchase" in rule_ids
    assert "designated_vendor_purchase" in rule_ids
    assert "reimbursement_after_spending" in rule_ids
    assert "pre_offer_banking_details" in rule_ids
    assert "upfront_fees" in rule_ids
    assert all(w["matched_evidence"] and w["recommendation"] for w in warnings)

    # Confirm ML probability itself remains untouched (separate from rules)
    pipe = joblib.load(QUICK_MODEL_PATH)
    ml_prob = float(pipe.predict_proba(pd.DataFrame([clean_record({"title": "", "description": polished_scam})]))[0, 1])
    assert 0.0 <= ml_prob <= 1.0

    assessment = compute_overall_assessment(
        ml_predicted_label=0,
        ml_risk_level="Low",
        warnings=warnings,
    )
    assert assessment["overall_assessment"] == "High concern"
    assert assessment["disagreement_detected"] is True
    assert "polished corporate phrasing" in (assessment["disagreement_note"] or "")


def test_negated_and_post_hire_legitimate_statements_do_not_false_positive() -> None:
    """Negated fees, free equipment, and post-hire payroll statements must produce zero warnings."""
    benign_text = (
        "We are hiring a Software Engineer for our platform team. "
        "We never charge recruitment fees or training charges to candidates. "
        "Equipment is provided free of charge, and a company laptop is supplied at no cost. "
        "Bank details are collected after hiring for payroll setup through our HR portal."
    )
    warnings = detect_warning_indicators({"full_text": benign_text}, mode="quick")
    assert warnings == []

    assessment = compute_overall_assessment(
        ml_predicted_label=0,
        ml_risk_level="Low",
        warnings=warnings,
    )
    assert assessment["overall_assessment"] == "Low concern"
    assert assessment["disagreement_detected"] is False


def test_ambiguous_medium_warnings_produce_review_recommended() -> None:
    """Medium-severity off-platform hiring with low ML score triggers Review recommended."""
    ambiguous = (
        "Customer Operations Associate needed for flexible remote support shifts. "
        "Please send your resume to hiring.team@gmail.com or reach out via WhatsApp interview."
    )
    warnings = detect_warning_indicators({"full_text": ambiguous}, mode="quick")
    assert len(warnings) == 1
    assert warnings[0]["id"] == "messaging_app_only_hiring"
    assert warnings[0]["severity"] == "medium"

    assessment = compute_overall_assessment(
        ml_predicted_label=0,
        ml_risk_level="Low",
        warnings=warnings,
    )
    assert assessment["overall_assessment"] == "Review recommended"
    assert assessment["disagreement_detected"] is True


def test_all_twelve_contextual_rules_covered() -> None:
    """Verify crypto/wire, no-interview, urgent payment, check-forwarding, and PII rules."""
    samples = [
        ("Pay via Bitcoin or wire transfer today.", "crypto_giftcard_wire_payment"),
        ("Guaranteed selection with no interview required.", "guaranteed_no_interview"),
        ("You must pay the fee within 24 hours immediately.", "urgent_payment_pressure"),
        ("Deposit a check and forward the remaining funds to our vendor.", "check_deposit_forwarding"),
        ("Send your SSN and passport copy upfront.", "sensitive_financial_pii"),
        ("Earn $500 daily with minimal effort and no experience needed.", "unrealistic_earnings"),
    ]
    for text, expected_id in samples:
        ids = {w["id"] for w in detect_warning_indicators({"full_text": text}, mode="quick")}
        assert expected_id in ids, f"Expected {expected_id} in {ids} for: {text}"
