"""Pydantic schemas for prediction requests and explainable responses."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

from backend.app.core.config import settings


class PredictRequest(BaseModel):
    """Input payload supporting both Quick Scan (default) and Detailed Scan."""

    scan_mode: Literal["quick", "detailed"] = Field(
        default="quick",
        description="Inference mode: 'quick' for pasted circular text or 'detailed' for structured metadata + text.",
    )
    save_history: bool = Field(
        default=True,
        description="Whether to persist the prediction in local SQLite history.",
    )

    # Quick Scan input
    full_text: Optional[str] = Field(
        default=None,
        max_length=settings.MAX_FULL_TEXT_CHARS,
        description="Complete pasted job circular text (required for Quick Scan).",
    )

    # Detailed Scan & shared structured inputs
    title: Optional[str] = Field(default=None, max_length=settings.MAX_TITLE_CHARS)
    company_profile: Optional[str] = Field(default=None, max_length=settings.MAX_FIELD_CHARS)
    description: Optional[str] = Field(default=None, max_length=settings.MAX_FIELD_CHARS)
    requirements: Optional[str] = Field(default=None, max_length=settings.MAX_FIELD_CHARS)
    benefits: Optional[str] = Field(default=None, max_length=settings.MAX_FIELD_CHARS)
    location: Optional[str] = Field(default=None, max_length=300)
    department: Optional[str] = Field(default=None, max_length=300)
    salary_range: Optional[str] = Field(default=None, max_length=300)
    employment_type: Optional[str] = Field(default=None, max_length=120)
    required_experience: Optional[str] = Field(default=None, max_length=120)
    required_education: Optional[str] = Field(default=None, max_length=120)
    industry: Optional[str] = Field(default=None, max_length=160)
    function: Optional[str] = Field(default=None, max_length=160)
    telecommuting: int = Field(default=0, ge=0, le=1)
    has_company_logo: int = Field(default=0, ge=0, le=1)
    has_questions: int = Field(default=0, ge=0, le=1)

    @model_validator(mode="after")
    def validate_mode_inputs(self) -> "PredictRequest":
        if self.scan_mode == "quick":
            text = (self.full_text or "").strip()
            if len(text) < settings.MIN_TEXT_CHARS:
                raise ValueError(
                    f"Quick Scan requires 'full_text' with at least {settings.MIN_TEXT_CHARS} non-whitespace characters."
                )
        else:
            title_clean = (self.title or "").strip()
            desc_clean = (self.description or "").strip()
            if len(title_clean) < 2:
                raise ValueError("Detailed Scan requires a non-blank 'title' (at least 2 characters).")
            if len(desc_clean) < settings.MIN_TEXT_CHARS:
                raise ValueError(
                    f"Detailed Scan requires 'description' with at least {settings.MIN_TEXT_CHARS} non-whitespace characters."
                )
        return self


class FeatureContribution(BaseModel):
    feature: str
    raw_feature: str
    category: str
    feature_value: float
    weight: float
    margin_contribution: float
    direction: Literal["increases_risk", "decreases_risk"]


class HighlightedPhrase(BaseModel):
    phrase: str
    term: str
    start: int
    end: int
    direction: Literal["increases_risk", "decreases_risk"]
    margin_contribution: float


class WarningIndicator(BaseModel):
    id: str
    title: str
    severity: Literal["high", "medium", "low"]
    matched_text: str
    matched_evidence: str = ""
    description: str
    recommendation: str = ""


class RuleEvidenceSpan(BaseModel):
    rule_id: str
    title: str
    severity: Literal["high", "medium", "low"]
    phrase: str
    start: int
    end: int


class PredictResponse(BaseModel):
    history_id: Optional[int] = None
    saved_to_history: bool
    scan_mode: Literal["quick", "detailed"]
    model_version: str
    model_name: str
    classification: Literal["Potentially Fraudulent", "Likely Legitimate"]
    predicted_label: Literal[0, 1]
    fraud_probability: float
    risk_score: float
    risk_level: Literal["High", "Moderate", "Low"]
    overall_assessment: Literal["High concern", "Review recommended", "Low concern"]
    overall_assessment_reason: str
    disagreement_detected: bool
    disagreement_note: Optional[str] = None
    threshold_used: float
    mean_linear_margin: float
    processing_time_ms: float
    display_title: str
    display_text: str
    top_positive_features: list[FeatureContribution]
    top_negative_features: list[FeatureContribution]
    highlighted_phrases: list[HighlightedPhrase]
    rule_evidence_spans: list[RuleEvidenceSpan] = []
    independent_warnings: list[WarningIndicator]
    verification_recommendations: list[str]
    disclaimer: str
    explanation_note: str
