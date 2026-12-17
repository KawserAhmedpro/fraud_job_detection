"""Leakage-safe, group-aware stratified train/test splitting utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ml.config import RANDOM_SEED, SPLIT_MANIFEST_PATH, TARGET_COLUMN, TEST_N_SPLITS


def analyze_duplicates(df_clean: pd.DataFrame) -> dict[str, Any]:
    """Analyze exact duplicates, normalized content groups, and label conflicts."""
    content_cols = [
        "title", "location", "department", "salary_range",
        "company_profile", "description", "requirements", "benefits",
        "telecommuting", "has_company_logo", "has_questions",
        "employment_type", "required_experience", "required_education",
        "industry", "function",
    ]
    exact_dup_mask = df_clean.duplicated(subset=content_cols, keep="first")
    group_sizes = df_clean["content_group_id"].value_counts()
    multi_groups = group_sizes[group_sizes > 1]

    # Check if any content_group_id has conflicting labels (both 0 and 1)
    label_nunique = df_clean.groupby("content_group_id")[TARGET_COLUMN].nunique()
    conflicting_groups = label_nunique[label_nunique > 1]
    conflicting_rows = int(
        df_clean[df_clean["content_group_id"].isin(conflicting_groups.index)].shape[0]
    )

    return {
        "total_rows": int(len(df_clean)),
        "exact_cleaned_duplicate_rows": int(exact_dup_mask.sum()),
        "unique_content_groups": int(df_clean["content_group_id"].nunique()),
        "groups_with_multiple_postings": int(len(multi_groups)),
        "rows_in_multi_posting_groups": int(multi_groups.sum()),
        "max_group_size": int(group_sizes.max()),
        "conflicting_label_groups": int(len(conflicting_groups)),
        "rows_in_conflicting_label_groups": conflicting_rows,
    }


def create_grouped_stratified_split(
    df_clean: pd.DataFrame,
    n_splits: int = TEST_N_SPLITS,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Create a reproducible ~80/20 grouped, stratified development/test split.

    Selects the fold whose test proportion and positive-class rate most closely
    match the overall dataset target ratio while guaranteeing zero group overlap.
    """
    y = df_clean[TARGET_COLUMN].to_numpy()
    groups = df_clean["content_group_id"].to_numpy()
    overall_pos_rate = float(y.mean())
    target_ratio = 1.0 / n_splits

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    best_fold = 0
    best_score = float("inf")
    best_dev_idx = np.array([], dtype=int)
    best_test_idx = np.array([], dtype=int)
    fold_summaries = []

    for fold_idx, (dev_idx, test_idx) in enumerate(splitter.split(df_clean, y, groups)):
        test_ratio = len(test_idx) / len(df_clean)
        test_pos_rate = float(y[test_idx].mean())
        score = abs(test_ratio - target_ratio) + 5.0 * abs(test_pos_rate - overall_pos_rate)
        fold_summaries.append({
            "fold": fold_idx,
            "dev_rows": int(len(dev_idx)),
            "test_rows": int(len(test_idx)),
            "test_ratio": round(test_ratio, 6),
            "test_fraud_count": int(y[test_idx].sum()),
            "test_fraud_rate": round(test_pos_rate, 6),
        })
        if score < best_score:
            best_score = score
            best_fold = fold_idx
            best_dev_idx = dev_idx
            best_test_idx = test_idx

    dev_df = df_clean.iloc[best_dev_idx].copy()
    test_df = df_clean.iloc[best_test_idx].copy()

    # Strict leakage assertion
    dev_groups = set(dev_df["content_group_id"])
    test_groups = set(test_df["content_group_id"])
    overlap = dev_groups.intersection(test_groups)
    if overlap:
        raise RuntimeError(f"Group leakage detected across split: {len(overlap)} overlapping groups")

    manifest = {
        "random_state": random_state,
        "n_splits": n_splits,
        "selected_test_fold": best_fold,
        "total_rows": int(len(df_clean)),
        "dev_rows": int(len(dev_df)),
        "test_rows": int(len(test_df)),
        "dev_ratio": round(len(dev_df) / len(df_clean), 6),
        "test_ratio": round(len(test_df) / len(df_clean), 6),
        "dev_fraud_count": int(dev_df[TARGET_COLUMN].sum()),
        "dev_fraud_rate": round(float(dev_df[TARGET_COLUMN].mean()), 6),
        "test_fraud_count": int(test_df[TARGET_COLUMN].sum()),
        "test_fraud_rate": round(float(test_df[TARGET_COLUMN].mean()), 6),
        "group_overlap_count": len(overlap),
        "dev_job_ids": [int(x) for x in dev_df["job_id"].tolist()],
        "test_job_ids": [int(x) for x in test_df["job_id"].tolist()],
        "fold_candidates": fold_summaries,
    }
    return dev_df, test_df, manifest


def save_split_manifest(manifest: dict[str, Any], path: Path = SPLIT_MANIFEST_PATH) -> None:
    """Persist split manifest JSON with dev/test job_ids and split verification metrics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def load_split_manifest(path: Path = SPLIT_MANIFEST_PATH) -> dict[str, Any]:
    """Load persisted split manifest JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
