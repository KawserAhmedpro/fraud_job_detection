"""Pydantic schemas for health and live database analytics."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from backend.app.schemas.history import HistorySummaryItem


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app_name: str
    model_version: str
    loaded_modes: list[str]
    thresholds: dict[str, float]
    database_connected: bool


class RiskDistributionItem(BaseModel):
    risk_level: Literal["High", "Moderate", "Low"]
    count: int


class AssessmentDistributionItem(BaseModel):
    overall_assessment: Literal["High concern", "Review recommended", "Low concern"]
    count: int


class ModeBreakdownItem(BaseModel):
    scan_mode: Literal["quick", "detailed"]
    count: int


class DailyTrendItem(BaseModel):
    date: str
    total: int
    fraudulent: int
    legitimate: int
    avg_risk_score: float


class AnalyticsResponse(BaseModel):
    is_empty: bool
    total_analyzed: int
    fraudulent_count: int
    legitimate_count: int
    avg_risk_score: float
    risk_distribution: list[RiskDistributionItem]
    assessment_distribution: list[AssessmentDistributionItem] = []
    mode_breakdown: list[ModeBreakdownItem]
    daily_trends: list[DailyTrendItem]
    recent_predictions: list[HistorySummaryItem]
