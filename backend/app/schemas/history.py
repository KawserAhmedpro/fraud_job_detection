"""Pydantic schemas for prediction history endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel


class HistorySummaryItem(BaseModel):
    id: int
    created_at: datetime
    scan_mode: Literal["quick", "detailed"]
    title: str
    company_hint: str
    input_excerpt: str
    predicted_label: int
    classification: str
    fraud_probability: float
    risk_score: float
    risk_level: Literal["High", "Moderate", "Low"]
    overall_assessment: Literal["High concern", "Review recommended", "Low concern"] = "Low concern"
    threshold_used: float
    model_version: str
    warning_count: int
    processing_time_ms: float


class HistoryListResponse(BaseModel):
    items: list[HistorySummaryItem]
    total: int
    page: int
    page_size: int
    total_pages: int


class HistoryDetailResponse(HistorySummaryItem):
    input_payload: dict[str, Any]
    result_payload: dict[str, Any]


class DeleteHistoryResponse(BaseModel):
    deleted: bool
    deleted_count: int
    message: str
