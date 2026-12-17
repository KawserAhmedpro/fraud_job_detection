"""Prediction, threshold classification, explainability, and warning service."""

from __future__ import annotations

import re
import time
from typing import Any

from backend.app.schemas.predict import PredictRequest
from backend.app.services.model_registry import ModelRegistry
from ml.explain import explain_prediction
from ml.warnings import compute_overall_assessment, detect_warning_indicators

ACADEMIC_DISCLAIMER = (
    "Estimate Only: This score reflects a Platt-calibrated Machine Learning output trained on the "
    "historical EMSCAD dataset and independent pattern checks. It does not establish legal proof "
    "that an employer or job circular is genuinely fraudulent."
)


def _derive_display_title(req: PredictRequest) -> str:
    if req.title and req.title.strip():
        return req.title.strip()[:120]
    if req.full_text:
        for line in req.full_text.splitlines():
            clean_line = line.strip()
            if clean_line:
                return clean_line[:120]
    return "Untitled Job Circular"


def _build_recommendations(
    overall_assessment: str,
    warnings: list[dict[str, str]],
) -> list[str]:
    recs: list[str] = []
    for w in warnings:
        rec = w.get("recommendation", "").strip()
        if rec:
            recs.append(rec)

    if overall_assessment == "High concern":
        recs.extend([
            "Independently verify the employer's domain registration, corporate address, and official careers page before applying.",
            "Do not send funds, cash checks, or disclose banking/government ID credentials before a verified formal contract.",
        ])
    elif overall_assessment == "Review recommended":
        recs.extend([
            "Confirm the job listing directly on the employer's official website and check recent employee or candidate reviews.",
            "Verify recruiter contact details against the company's official domain before sharing personal information.",
        ])
    else:
        recs.append("Apply standard job-search hygiene: confirm the listing on the company's official domain before sharing personal documents.")

    seen: set[str] = set()
    unique_recs: list[str] = []
    for r in recs:
        if r not in seen:
            seen.add(r)
            unique_recs.append(r)
    return unique_recs[:6]


def _find_rule_evidence_spans(
    display_text: str,
    warnings: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Locate non-overlapping character spans in display_text for rule-matched evidence."""
    if not display_text or not warnings:
        return []

    spans: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []
    for w in warnings:
        phrase = (w.get("matched_text") or "").strip()
        if not phrase or phrase.startswith("("):
            continue
        # Handle multi-part matches like "immediately ... transfer"
        tokens = [p.strip() for p in phrase.split("...") if p.strip()]
        for part in tokens:
            for match in re.finditer(re.escape(part), display_text, flags=re.IGNORECASE):
                start, end = match.span()
                if any(not (end <= s or start >= e) for s, e in occupied):
                    continue
                occupied.append((start, end))
                spans.append({
                    "rule_id": w["id"],
                    "title": w["title"],
                    "severity": w["severity"],
                    "phrase": match.group(0),
                    "start": int(start),
                    "end": int(end),
                })
                break

    spans.sort(key=lambda s: s["start"])
    return spans


def execute_prediction(req: PredictRequest, registry: ModelRegistry) -> dict[str, Any]:
    """Run deterministic preprocessing, inference, XAI attribution, and warning checks."""
    t0 = time.perf_counter()
    mode = req.scan_mode
    pipeline = registry.get_pipeline(mode)
    threshold = registry.get_threshold(mode)
    model_name = registry.get_model_name(mode)
    model_version = registry.get_model_version()

    if mode == "quick":
        raw_input: dict[str, Any] = {
            "title": (req.title or "").strip(),
            "description": (req.full_text or "").strip(),
        }
        display_text = (req.full_text or "").strip()
        warning_input = {**raw_input, "full_text": display_text}
    else:
        raw_input = {
            "title": (req.title or "").strip(),
            "company_profile": req.company_profile or "",
            "description": (req.description or "").strip(),
            "requirements": req.requirements or "",
            "benefits": req.benefits or "",
            "location": req.location or "",
            "department": req.department or "",
            "salary_range": req.salary_range or "",
            "employment_type": req.employment_type or "",
            "required_experience": req.required_experience or "",
            "required_education": req.required_education or "",
            "industry": req.industry or "",
            "function": req.function or "",
            "telecommuting": req.telecommuting,
            "has_company_logo": req.has_company_logo,
            "has_questions": req.has_questions,
        }
        display_text = (req.description or "").strip()
        warning_input = raw_input

    explanation = explain_prediction(
        pipeline=pipeline,
        raw_input=raw_input,
        mode=mode,
        top_k=8,
        display_text=display_text,
    )
    warnings = detect_warning_indicators(warning_input, mode=mode)

    # Use full-precision calibrated probability from deployed pipeline
    prob = float(explanation["fraud_probability"])

    predicted_label = 1 if prob >= threshold else 0
    classification = "Potentially Fraudulent" if predicted_label == 1 else "Likely Legitimate"

    moderate_floor = max(0.15, round(threshold * 0.60, 4))
    if predicted_label == 1:
        risk_level = "High"
    elif prob >= moderate_floor:
        risk_level = "Moderate"
    else:
        risk_level = "Low"

    processing_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    display_title = _derive_display_title(req)
    assessment = compute_overall_assessment(predicted_label, risk_level, warnings)
    rule_spans = _find_rule_evidence_spans(display_text, warnings)

    return {
        "scan_mode": mode,
        "model_version": model_version,
        "model_name": model_name,
        "classification": classification,
        "predicted_label": predicted_label,
        "fraud_probability": prob,
        "risk_score": round(prob * 100.0, 4),
        "risk_level": risk_level,
        "overall_assessment": assessment["overall_assessment"],
        "overall_assessment_reason": assessment["overall_assessment_reason"],
        "disagreement_detected": assessment["disagreement_detected"],
        "disagreement_note": assessment["disagreement_note"],
        "threshold_used": threshold,
        "mean_linear_margin": explanation["mean_linear_margin"],
        "processing_time_ms": processing_time_ms,
        "display_title": display_title,
        "display_text": display_text,
        "top_positive_features": explanation["top_positive_features"],
        "top_negative_features": explanation["top_negative_features"],
        "highlighted_phrases": explanation["highlighted_phrases"],
        "rule_evidence_spans": rule_spans,
        "independent_warnings": warnings,
        "verification_recommendations": _build_recommendations(assessment["overall_assessment"], warnings),
        "disclaimer": ACADEMIC_DISCLAIMER,
        "explanation_note": explanation["explanation_note"],
    }
