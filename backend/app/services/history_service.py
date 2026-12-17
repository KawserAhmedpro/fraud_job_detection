"""Database persistence, history query, and analytics aggregation service."""

from __future__ import annotations

import json
import math
from typing import Optional

from sqlalchemy import asc, desc, func, or_, select
from sqlalchemy.orm import Session

from backend.app.db.models import PredictionRecord
from backend.app.schemas.analytics import (
    AnalyticsResponse,
    AssessmentDistributionItem,
    DailyTrendItem,
    ModeBreakdownItem,
    RiskDistributionItem,
)
from backend.app.schemas.history import (
    HistoryDetailResponse,
    HistoryListResponse,
    HistorySummaryItem,
)
from backend.app.schemas.predict import PredictRequest
from ml.warnings import compute_overall_assessment


def _to_summary_item(rec: PredictionRecord) -> HistorySummaryItem:
    overall = getattr(rec, "overall_assessment", None) or "Low concern"
    return HistorySummaryItem(
        id=rec.id,
        created_at=rec.created_at,
        scan_mode=rec.scan_mode,  # type: ignore[arg-type]
        title=rec.title,
        company_hint=rec.company_hint,
        input_excerpt=rec.input_excerpt,
        predicted_label=rec.predicted_label,
        classification=rec.classification,
        fraud_probability=rec.fraud_probability,
        risk_score=rec.risk_score,
        risk_level=rec.risk_level,  # type: ignore[arg-type]
        overall_assessment=overall,  # type: ignore[arg-type]
        threshold_used=rec.threshold_used,
        model_version=rec.model_version,
        warning_count=rec.warning_count,
        processing_time_ms=rec.processing_time_ms,
    )


def save_prediction_record(
    db: Session,
    req: PredictRequest,
    result: dict,
    session_id: str = "local",
) -> PredictionRecord:
    """Persist prediction inputs, outputs, and summary metrics to SQLite."""
    excerpt_src = (req.full_text if req.scan_mode == "quick" else req.description) or ""
    excerpt = " ".join(excerpt_src.split())[:280]

    company_hint = (
        (req.industry or "").strip()
        or (req.location or "").strip()
        or "Unspecified"
    )[:200]

    record = PredictionRecord(
        session_id=session_id,
        scan_mode=result["scan_mode"],
        title=result["display_title"][:300],
        company_hint=company_hint,
        input_excerpt=excerpt,
        input_payload_json=req.model_dump_json(),
        result_payload_json=json.dumps(result),
        predicted_label=result["predicted_label"],
        classification=result["classification"],
        fraud_probability=result["fraud_probability"],
        risk_score=result["risk_score"],
        risk_level=result["risk_level"],
        overall_assessment=result["overall_assessment"],
        threshold_used=result["threshold_used"],
        model_version=result["model_version"],
        warning_count=len(result["independent_warnings"]),
        processing_time_ms=result["processing_time_ms"],
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def list_history(
    db: Session,
    search: Optional[str] = None,
    classification: Optional[str] = None,
    risk_level: Optional[str] = None,
    scan_mode: Optional[str] = None,
    sort_by: str = "created_at",
    sort_order: str = "desc",
    page: int = 1,
    page_size: int = 10,
    session_id: Optional[str] = None,
) -> HistoryListResponse:
    """Query persisted prediction history with search, filters, sorting, and pagination."""
    stmt = select(PredictionRecord)
    if session_id is not None:
        stmt = stmt.where(PredictionRecord.session_id == session_id)

    if search and search.strip():
        term = f"%{search.strip()}%"
        stmt = stmt.where(
            or_(
                PredictionRecord.title.ilike(term),
                PredictionRecord.company_hint.ilike(term),
                PredictionRecord.input_excerpt.ilike(term),
                PredictionRecord.classification.ilike(term),
            )
        )

    if classification and classification.strip():
        stmt = stmt.where(PredictionRecord.classification == classification.strip())
    if risk_level and risk_level.strip():
        stmt = stmt.where(PredictionRecord.risk_level == risk_level.strip())
    if scan_mode and scan_mode.strip():
        stmt = stmt.where(PredictionRecord.scan_mode == scan_mode.strip())

    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0

    sort_col_map = {
        "created_at": PredictionRecord.created_at,
        "risk_score": PredictionRecord.risk_score,
        "title": PredictionRecord.title,
    }
    sort_col = sort_col_map.get(sort_by, PredictionRecord.created_at)
    order_fn = asc if sort_order.lower() == "asc" else desc

    offset = (page - 1) * page_size
    rows = db.scalars(
        stmt.order_by(order_fn(sort_col), desc(PredictionRecord.id))
        .offset(offset)
        .limit(page_size)
    ).all()

    total_pages = math.ceil(total / page_size) if total > 0 else 0
    return HistoryListResponse(
        items=[_to_summary_item(r) for r in rows],
        total=int(total),
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


def get_history_detail(
    db: Session,
    record_id: int,
    session_id: Optional[str] = None,
) -> Optional[HistoryDetailResponse]:
    """Fetch complete persisted input + prediction detail by ID."""
    rec = db.get(PredictionRecord, record_id)
    if rec is None:
        return None
    if session_id is not None and rec.session_id != session_id:
        return None
    summary = _to_summary_item(rec)
    result_payload = json.loads(rec.result_payload_json)
    if "overall_assessment" not in result_payload:
        assessment = compute_overall_assessment(
            rec.predicted_label,
            rec.risk_level,
            result_payload.get("independent_warnings", []),
        )
        result_payload.update(assessment)
        result_payload.setdefault("rule_evidence_spans", [])
    return HistoryDetailResponse(
        **summary.model_dump(),
        input_payload=json.loads(rec.input_payload_json),
        result_payload=result_payload,
    )


def delete_history_item(
    db: Session,
    record_id: int,
    session_id: Optional[str] = None,
) -> bool:
    """Delete a single prediction record by ID (scoped to session when public isolation is enabled)."""
    rec = db.get(PredictionRecord, record_id)
    if rec is None:
        return False
    if session_id is not None and rec.session_id != session_id:
        return False
    db.delete(rec)
    db.commit()
    return True


def clear_history(db: Session, session_id: Optional[str] = None) -> int:
    """Delete stored prediction records (scoped to session when public isolation is enabled)."""
    query = db.query(PredictionRecord)
    if session_id is not None:
        query = query.filter(PredictionRecord.session_id == session_id)
    count = query.delete()
    db.commit()
    return int(count)


def compute_analytics(db: Session, session_id: Optional[str] = None) -> AnalyticsResponse:
    """Compute real-time analytics strictly from stored SQLite prediction records."""
    base_filter = (
        (PredictionRecord.session_id == session_id,)
        if session_id is not None
        else ()
    )
    total = int(db.scalar(select(func.count(PredictionRecord.id)).where(*base_filter)) or 0)
    if total == 0:
        return AnalyticsResponse(
            is_empty=True,
            total_analyzed=0,
            fraudulent_count=0,
            legitimate_count=0,
            avg_risk_score=0.0,
            risk_distribution=[
                RiskDistributionItem(risk_level="High", count=0),
                RiskDistributionItem(risk_level="Moderate", count=0),
                RiskDistributionItem(risk_level="Low", count=0),
            ],
            assessment_distribution=[
                AssessmentDistributionItem(overall_assessment="High concern", count=0),
                AssessmentDistributionItem(overall_assessment="Review recommended", count=0),
                AssessmentDistributionItem(overall_assessment="Low concern", count=0),
            ],
            mode_breakdown=[
                ModeBreakdownItem(scan_mode="quick", count=0),
                ModeBreakdownItem(scan_mode="detailed", count=0),
            ],
            daily_trends=[],
            recent_predictions=[],
        )

    fraud_count = int(
        db.scalar(
            select(func.count(PredictionRecord.id))
            .where(*base_filter, PredictionRecord.predicted_label == 1)
        )
        or 0
    )
    legit_count = total - fraud_count
    avg_risk = float(
        db.scalar(select(func.avg(PredictionRecord.risk_score)).where(*base_filter)) or 0.0
    )

    risk_rows = db.execute(
        select(PredictionRecord.risk_level, func.count(PredictionRecord.id))
        .where(*base_filter)
        .group_by(PredictionRecord.risk_level)
    ).all()
    risk_map = {lvl: int(cnt) for lvl, cnt in risk_rows}

    assess_rows = db.execute(
        select(PredictionRecord.overall_assessment, func.count(PredictionRecord.id))
        .where(*base_filter)
        .group_by(PredictionRecord.overall_assessment)
    ).all()
    assess_map = {a: int(cnt) for a, cnt in assess_rows}

    mode_rows = db.execute(
        select(PredictionRecord.scan_mode, func.count(PredictionRecord.id))
        .where(*base_filter)
        .group_by(PredictionRecord.scan_mode)
    ).all()
    mode_map = {m: int(cnt) for m, cnt in mode_rows}

    # Aggregate daily trends cleanly in Python from UTC timestamps for SQLite portability
    all_rows = db.execute(
        select(
            PredictionRecord.created_at,
            PredictionRecord.predicted_label,
            PredictionRecord.risk_score,
        )
        .where(*base_filter)
        .order_by(asc(PredictionRecord.created_at))
    ).all()

    daily_buckets: dict[str, dict[str, float]] = {}
    for dt, label, r_score in all_rows:
        day_key = dt.strftime("%Y-%m-%d")
        bucket = daily_buckets.setdefault(day_key, {"total": 0, "fraud": 0, "legit": 0, "risk_sum": 0.0})
        bucket["total"] += 1
        if label == 1:
            bucket["fraud"] += 1
        else:
            bucket["legit"] += 1
        bucket["risk_sum"] += float(r_score)

    daily_trends = [
        DailyTrendItem(
            date=day,
            total=int(vals["total"]),
            fraudulent=int(vals["fraud"]),
            legitimate=int(vals["legit"]),
            avg_risk_score=round(vals["risk_sum"] / vals["total"], 4),
        )
        for day, vals in sorted(daily_buckets.items())
    ]

    recent = db.scalars(
        select(PredictionRecord)
        .where(*base_filter)
        .order_by(desc(PredictionRecord.created_at), desc(PredictionRecord.id))
        .limit(8)
    ).all()

    return AnalyticsResponse(
        is_empty=False,
        total_analyzed=total,
        fraudulent_count=fraud_count,
        legitimate_count=legit_count,
        avg_risk_score=round(avg_risk, 4),
        risk_distribution=[
            RiskDistributionItem(risk_level="High", count=risk_map.get("High", 0)),
            RiskDistributionItem(risk_level="Moderate", count=risk_map.get("Moderate", 0)),
            RiskDistributionItem(risk_level="Low", count=risk_map.get("Low", 0)),
        ],
        assessment_distribution=[
            AssessmentDistributionItem(overall_assessment="High concern", count=assess_map.get("High concern", 0)),
            AssessmentDistributionItem(overall_assessment="Review recommended", count=assess_map.get("Review recommended", 0)),
            AssessmentDistributionItem(overall_assessment="Low concern", count=assess_map.get("Low concern", 0)),
        ],
        mode_breakdown=[
            ModeBreakdownItem(scan_mode="quick", count=mode_map.get("quick", 0)),
            ModeBreakdownItem(scan_mode="detailed", count=mode_map.get("detailed", 0)),
        ],
        daily_trends=daily_trends,
        recent_predictions=[_to_summary_item(r) for r in recent],
    )
