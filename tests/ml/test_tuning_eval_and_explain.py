"""Tests for Phase 5 tuning/calibration artifacts and Phase 6 evaluation/XAI/warnings."""

import json

import joblib
import numpy as np

from ml.config import (
    DETAILED_MODEL_PATH,
    METRICS_SUMMARY_PATH,
    MODEL_METADATA_PATH,
    QUICK_MODEL_PATH,
    TUNING_SUMMARY_PATH,
)
from ml.explain import explain_prediction
from ml.preprocessing import clean_record
from ml.warnings import detect_warning_indicators


def test_phase5_and_phase6_artifacts_exist_and_separate_val_test() -> None:
    """Verify persisted models, metadata, tuning summary, and val/test separation."""
    for p in (
        TUNING_SUMMARY_PATH,
        MODEL_METADATA_PATH,
        METRICS_SUMMARY_PATH,
        DETAILED_MODEL_PATH,
        QUICK_MODEL_PATH,
    ):
        assert p.exists(), f"Missing artifact: {p}"

    metrics = json.loads(METRICS_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert "validation_calibrated_oof" in metrics
    assert "held_out_test_evaluation" in metrics
    assert metrics["split"]["group_overlap_count"] == 0
    assert metrics["split"]["test_rows"] == 3576

    for mode in ("detailed", "quick"):
        test_m = metrics["held_out_test_evaluation"][mode]
        assert test_m["test_rows"] == 3576
        assert 0.0 < test_m["average_precision"] <= 1.0
        assert 0.0 < test_m["roc_auc"] <= 1.0
        assert len(test_m["confusion_matrix"]) == 2


def test_explainability_matches_deployed_estimators_and_highlights_phrases() -> None:
    """Verify local linear margin sum matches deployed estimators' decision_function."""
    quick_pipe = joblib.load(QUICK_MODEL_PATH)
    detailed_pipe = joblib.load(DETAILED_MODEL_PATH)

    scam_input = {
        "title": "Remote Data Entry Clerk",
        "description": (
            "Earn $500 daily working from home! Apply immediately via WhatsApp or scammer@gmail.com. "
            "Upfront $50 registration fee required for training kit."
        ),
    }
    legit_input = {
        "title": "Senior Backend Software Engineer",
        "company_profile": "Acme Cloud builds distributed developer tools globally.",
        "description": "Design and operate Python and PostgreSQL microservices in production.",
        "requirements": "5+ years Python, SQL, Docker, automated testing.",
        "benefits": "Health insurance, 401k, paid time off.",
        "employment_type": "Full-time",
        "required_experience": "Mid-Senior level",
        "required_education": "Bachelor's Degree",
        "industry": "Computer Software",
        "function": "Engineering",
        "telecommuting": 0,
        "has_company_logo": 1,
        "has_questions": 1,
    }

    exp_scam = explain_prediction(quick_pipe, scam_input, mode="quick", display_text=scam_input["description"])
    exp_legit = explain_prediction(detailed_pipe, legit_input, mode="detailed", display_text=legit_input["description"])

    # Mathematical identity: reconstructed_margin == mean_linear_margin
    assert abs(exp_scam["mean_linear_margin"] - exp_scam["reconstructed_margin"]) < 1e-4
    assert abs(exp_legit["mean_linear_margin"] - exp_legit["reconstructed_margin"]) < 1e-4

    # Realistic directional separation on unseen examples
    assert exp_scam["fraud_probability"] > exp_legit["fraud_probability"]
    assert len(exp_scam["top_positive_features"]) > 0
    assert len(exp_legit["top_negative_features"]) > 0
    assert len(exp_scam["highlighted_phrases"]) > 0


def test_independent_warning_indicators_detect_scam_patterns() -> None:
    """Verify heuristic warning flags fire independently on scam red flags and stay clean on legit input."""
    scam_text = {
        "description": "Earn $500 daily! Send registration fee via wire transfer to hr@gmail.com and share SSN."
    }
    flags = detect_warning_indicators(scam_text, mode="quick")
    ids = {w["id"] for w in flags}
    assert "upfront_fees" in ids
    assert "messaging_app_only_hiring" in ids
    assert "unrealistic_earnings" in ids
    assert "sensitive_financial_pii" in ids
    assert "crypto_giftcard_wire_payment" in ids

    legit_detailed = {
        "company_profile": "Established software firm.",
        "description": "Build REST APIs in Python and PostgreSQL.",
    }
    assert detect_warning_indicators(legit_detailed, mode="detailed") == []
