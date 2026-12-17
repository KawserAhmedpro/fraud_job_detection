"""Modular REST API routes for JobShield AI."""

from __future__ import annotations

import re
from typing import Literal, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.logging_config import logger
from backend.app.db.database import get_db
from backend.app.schemas.analytics import AnalyticsResponse, HealthResponse
from backend.app.schemas.history import (
    DeleteHistoryResponse,
    HistoryDetailResponse,
    HistoryListResponse,
)
from backend.app.schemas.predict import PredictRequest, PredictResponse
from backend.app.services.history_service import (
    clear_history,
    compute_analytics,
    delete_history_item,
    get_history_detail,
    list_history,
    save_prediction_record,
)
from backend.app.services.model_registry import ModelRegistry, model_registry
from backend.app.services.predictor import execute_prediction

router = APIRouter(prefix="/api", tags=["JobShield AI"])

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_UNAUTHENTICATED_PUBLIC_SCOPE = "__unscoped_public_session__"


def get_session_scope(
    x_jobshield_session: Optional[str] = Header(default=None),
) -> Optional[str]:
    """Return active session scope when PUBLIC_ISOLATION_MODE is enabled, else None."""
    if not settings.PUBLIC_ISOLATION_MODE:
        return None
    if x_jobshield_session and _SESSION_ID_RE.match(x_jobshield_session.strip()):
        return x_jobshield_session.strip()
    return _UNAUTHENTICATED_PUBLIC_SCOPE


def get_registry() -> ModelRegistry:
    """Dependency returning the startup-loaded ModelRegistry."""
    if not model_registry.loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML models are not loaded yet.",
        )
    return model_registry


@router.get("/health", response_model=HealthResponse, summary="Health and model readiness check")
def health_check(
    db: Session = Depends(get_db),
    registry: ModelRegistry = Depends(get_registry),
) -> HealthResponse:
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connectivity check failed.",
        )

    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        model_version=registry.get_model_version(),
        loaded_modes=sorted(registry.pipelines.keys()),
        thresholds=registry.get_thresholds_map(),
        database_connected=db_ok,
    )


@router.post("/predict", response_model=PredictResponse, summary="Analyze a job posting for fraud risk")
def predict_job_posting(
    payload: PredictRequest,
    db: Session = Depends(get_db),
    registry: ModelRegistry = Depends(get_registry),
    session_scope: Optional[str] = Depends(get_session_scope),
) -> PredictResponse:
    result = execute_prediction(payload, registry)
    history_id: Optional[int] = None
    saved = False

    can_persist = payload.save_history and (session_scope != _UNAUTHENTICATED_PUBLIC_SCOPE)
    if can_persist:
        rec = save_prediction_record(
            db,
            payload,
            result,
            session_id=session_scope or "local",
        )
        history_id = rec.id
        saved = True

    logger.info(
        "predict mode=%s label=%s risk=%.2f saved=%s latency_ms=%.2f",
        result["scan_mode"],
        result["predicted_label"],
        result["risk_score"],
        saved,
        result["processing_time_ms"],
    )

    return PredictResponse(
        history_id=history_id,
        saved_to_history=saved,
        **result,
    )


@router.get("/models", summary="Return deployed model metadata and configuration")
def get_models(registry: ModelRegistry = Depends(get_registry)) -> dict:
    return registry.metadata


@router.get("/metrics", summary="Return actual CV, calibration, and held-out test metrics")
def get_metrics(registry: ModelRegistry = Depends(get_registry)) -> dict:
    return registry.metrics


@router.get("/analytics", response_model=AnalyticsResponse, summary="Return live analytics from stored predictions")
def get_analytics(
    db: Session = Depends(get_db),
    session_scope: Optional[str] = Depends(get_session_scope),
) -> AnalyticsResponse:
    return compute_analytics(db, session_id=session_scope)


@router.get("/history", response_model=HistoryListResponse, summary="List stored prediction history")
def get_history_list(
    search: Optional[str] = Query(default=None, max_length=200),
    classification: Optional[Literal["Potentially Fraudulent", "Likely Legitimate"]] = None,
    risk_level: Optional[Literal["High", "Moderate", "Low"]] = None,
    scan_mode: Optional[Literal["quick", "detailed"]] = None,
    sort_by: Literal["created_at", "risk_score", "title"] = "created_at",
    sort_order: Literal["asc", "desc"] = "desc",
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db),
    session_scope: Optional[str] = Depends(get_session_scope),
) -> HistoryListResponse:
    return list_history(
        db=db,
        search=search,
        classification=classification,
        risk_level=risk_level,
        scan_mode=scan_mode,
        sort_by=sort_by,
        sort_order=sort_order,
        page=page,
        page_size=page_size,
        session_id=session_scope,
    )


@router.get("/history/{record_id}", response_model=HistoryDetailResponse, summary="Get full prediction history record")
def get_history_record(
    record_id: int,
    db: Session = Depends(get_db),
    session_scope: Optional[str] = Depends(get_session_scope),
) -> HistoryDetailResponse:
    detail = get_history_detail(db, record_id, session_id=session_scope)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"History record {record_id} not found.",
        )
    return detail


@router.delete("/history/{record_id}", response_model=DeleteHistoryResponse, summary="Delete a single history record")
def remove_history_record(
    record_id: int,
    db: Session = Depends(get_db),
    session_scope: Optional[str] = Depends(get_session_scope),
) -> DeleteHistoryResponse:
    deleted = delete_history_item(db, record_id, session_id=session_scope)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"History record {record_id} not found.",
        )
    logger.info("history_delete id=%s", record_id)
    return DeleteHistoryResponse(
        deleted=True,
        deleted_count=1,
        message=f"Deleted prediction record {record_id}.",
    )


@router.delete("/history", response_model=DeleteHistoryResponse, summary="Clear all stored prediction history")
def clear_all_history(
    db: Session = Depends(get_db),
    session_scope: Optional[str] = Depends(get_session_scope),
) -> DeleteHistoryResponse:
    count = clear_history(db, session_id=session_scope)
    logger.info("history_clear count=%s", count)
    return DeleteHistoryResponse(
        deleted=True,
        deleted_count=count,
        message=f"Cleared {count} prediction record(s).",
    )
