"""Mathematically valid local linear explainability and phrase highlighting."""

from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ml.preprocessing import clean_record


def _format_feature_label(raw_name: str) -> tuple[str, str]:
    """Map sklearn ColumnTransformer feature names to human-readable labels and categories."""
    if "__" in raw_name:
        prefix, inner = raw_name.split("__", 1)
    else:
        prefix, inner = "feature", raw_name

    if prefix in {"text_tfidf", "combined_tfidf"}:
        return f'Text phrase: "{inner}"', "text_phrase"
    if prefix == "title_tfidf":
        return f'Title phrase: "{inner}"', "title_phrase"
    if prefix == "text_stats":
        nice = inner.replace("_", " ").title()
        return f"Text stat: {nice}", "text_stat"
    if prefix == "missing_flags":
        nice = inner.replace("_missing", "").replace("_", " ").title()
        return f"Missing field: {nice}", "metadata"
    if prefix == "binary_flags":
        nice = inner.replace("_", " ").title()
        return f"Posting flag: {nice}", "metadata"
    if prefix == "categorical_ohe":
        return f"Category: {inner.replace('_', ' ')}", "metadata"
    return raw_name, "other"


def extract_mean_linear_params(pipeline: Pipeline) -> tuple[np.ndarray, float, list[Any]]:
    """Extract averaged coefficients and intercept across deployed CalibratedClassifierCV folds."""
    cal_clf = pipeline.named_steps["clf"]
    if not hasattr(cal_clf, "calibrated_classifiers_"):
        raise ValueError("Expected fitted CalibratedClassifierCV as 'clf' pipeline step.")

    base_estimators = [cc.estimator for cc in cal_clf.calibrated_classifiers_]
    coefs = np.mean([est.coef_.ravel() for est in base_estimators], axis=0)
    intercept = float(np.mean([est.intercept_.ravel()[0] for est in base_estimators]))
    return coefs, intercept, base_estimators


def find_highlighted_phrases(
    text: str,
    contributions: list[dict[str, Any]],
    max_highlights: int = 16,
) -> list[dict[str, Any]]:
    """Find non-overlapping character spans in text for top influential TF-IDF phrases."""
    if not text:
        return []

    phrase_items = [
        item for item in contributions
        if item["category"] in {"text_phrase", "title_phrase"} and item["raw_term"] not in {"tok_url", "tok_email", "tok_phone"}
    ]
    # Prioritize larger absolute contributions and longer phrases (bigrams before unigrams)
    phrase_items.sort(
        key=lambda d: (abs(d["margin_contribution"]), len(d["raw_term"])),
        reverse=True,
    )

    spans: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []

    for item in phrase_items:
        if len(spans) >= max_highlights:
            break
        term = item["raw_term"]
        tokens = term.split()
        pattern_str = r"\b" + r"\s+".join(re.escape(t) for t in tokens) + r"\b"
        for match in re.finditer(pattern_str, text, flags=re.IGNORECASE):
            start, end = match.span()
            if any(not (end <= s or start >= e) for s, e in occupied):
                continue
            occupied.append((start, end))
            spans.append({
                "phrase": match.group(0),
                "term": term,
                "start": int(start),
                "end": int(end),
                "direction": item["direction"],
                "margin_contribution": item["margin_contribution"],
            })
            if len(spans) >= max_highlights:
                break

    spans.sort(key=lambda s: s["start"])
    return spans


def explain_prediction(
    pipeline: Pipeline,
    raw_input: Mapping[str, Any],
    mode: str,
    top_k: int = 8,
    display_text: str | None = None,
) -> dict[str, Any]:
    """Compute exact local linear margin contributions x_j * w_j and phrase highlights."""
    cleaned = clean_record(raw_input)
    df_one = pd.DataFrame([cleaned])

    feat_transformer = pipeline.named_steps["features"]
    X_sparse = feat_transformer.transform(df_one)
    feat_names = feat_transformer.get_feature_names_out()
    coefs, intercept, base_estimators = extract_mean_linear_params(pipeline)

    # Exact calibrated probability from deployed CalibratedClassifierCV
    fraud_probability = float(pipeline.predict_proba(df_one)[0, 1])

    # Exact mean decision margin check across deployed base linear estimators
    fold_margins = [float(est.decision_function(X_sparse)[0]) for est in base_estimators]
    mean_decision_margin = float(np.mean(fold_margins))

    row = X_sparse.getrow(0)
    indices = row.indices
    values = row.data

    all_contribs: list[dict[str, Any]] = []
    margin_sum = intercept
    for idx, val in zip(indices, values):
        w = float(coefs[idx])
        c = float(val * w)
        margin_sum += c
        if abs(c) < 1e-9:
            continue
        raw_name = str(feat_names[idx])
        label, category = _format_feature_label(raw_name)
        raw_term = raw_name.split("__", 1)[1] if "__" in raw_name else raw_name
        all_contribs.append({
            "feature": label,
            "raw_feature": raw_name,
            "raw_term": raw_term,
            "category": category,
            "feature_value": round(float(val), 6),
            "weight": round(w, 6),
            "margin_contribution": round(c, 6),
            "direction": "increases_risk" if c > 0 else "decreases_risk",
        })

    pos_contribs = sorted(
        [d for d in all_contribs if d["margin_contribution"] > 0],
        key=lambda d: d["margin_contribution"],
        reverse=True,
    )[:top_k]

    neg_contribs = sorted(
        [d for d in all_contribs if d["margin_contribution"] < 0],
        key=lambda d: d["margin_contribution"],
    )[:top_k]

    target_text = display_text if display_text is not None else cleaned["combined_text"]
    highlights = find_highlighted_phrases(target_text, pos_contribs + neg_contribs)

    return {
        "mode": mode,
        "fraud_probability": float(fraud_probability),
        "risk_score": round(fraud_probability * 100.0, 4),
        "mean_linear_margin": float(mean_decision_margin),
        "reconstructed_margin": float(margin_sum),
        "intercept": float(intercept),
        "top_positive_features": pos_contribs,
        "top_negative_features": neg_contribs,
        "highlighted_phrases": highlights,
        "explanation_note": (
            "Feature contributions represent local linear margin shifts (x_j * w_j) averaged across "
            "the calibrated ensemble's linear base estimators, whereas Risk Score reflects the "
            "Platt-sigmoid calibrated probability output."
        ),
    }
