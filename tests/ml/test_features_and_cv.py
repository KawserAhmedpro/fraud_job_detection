"""Tests for Phase 3 feature engineering and Phase 4 CV split & pipeline integrity."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from ml.config import TARGET_COLUMN
from ml.features import build_feature_transformer
from ml.preprocessing import clean_record, preprocess_dataframe
from ml.splitting import load_split_manifest
from ml.train import get_dev_cv_splits, load_development_dataframe


def _sample_records() -> list[dict]:
    return [
        {
            "job_id": 101,
            "title": "Senior Python Engineer",
            "company_profile": "Established software company with global teams.",
            "description": "Build scalable APIs and data pipelines in Python.",
            "requirements": "3+ years Python experience",
            "benefits": "Health insurance, 401k",
            "location": "US, NY, New York",
            "department": "Engineering",
            "salary_range": "120000-150000",
            "employment_type": "Full-time",
            "required_experience": "Mid-Senior level",
            "required_education": "Bachelor's Degree",
            "industry": "Computer Software",
            "function": "Engineering",
            "telecommuting": 0,
            "has_company_logo": 1,
            "has_questions": 1,
            "fraudulent": 0,
        },
        {
            "job_id": 102,
            "title": "Remote Data Entry Clerk - Earn $500 Daily!",
            "company_profile": "",
            "description": "Urgent work from home! Contact hr@fastcash.example or #PHONE_123#.",
            "requirements": "",
            "benefits": "",
            "location": "",
            "department": "",
            "salary_range": "",
            "employment_type": "",
            "required_experience": "",
            "required_education": "",
            "industry": "",
            "function": "",
            "telecommuting": 1,
            "has_company_logo": 0,
            "has_questions": 0,
            "fraudulent": 1,
        },
        {
            "job_id": 103,
            "title": "Backend Developer",
            "company_profile": "Established software company with global teams.",
            "description": "Build scalable APIs and microservices.",
            "requirements": "Python, SQL, Docker",
            "benefits": "Remote flexibility",
            "location": "US, CA, San Francisco",
            "department": "Engineering",
            "salary_range": "",
            "employment_type": "Full-time",
            "required_experience": "Associate",
            "required_education": "Bachelor's Degree",
            "industry": "Computer Software",
            "function": "Engineering",
            "telecommuting": 0,
            "has_company_logo": 1,
            "has_questions": 0,
            "fraudulent": 0,
        },
        {
            "job_id": 104,
            "title": "Immediate Hire Data Entry Assistant",
            "company_profile": "",
            "description": "Earn $500 daily working from home! Apply now https://scam.example",
            "requirements": "",
            "benefits": "",
            "location": "",
            "department": "",
            "salary_range": "",
            "employment_type": "Part-time",
            "required_experience": "Entry level",
            "required_education": "",
            "industry": "",
            "function": "Administrative",
            "telecommuting": 1,
            "has_company_logo": 0,
            "has_questions": 0,
            "fraudulent": 1,
        },
    ]


def test_feature_transformers_are_sparse_non_negative_and_leak_free() -> None:
    """Verify Quick and Detailed pipelines output non-negative sparse matrices without IDs/target."""
    df = preprocess_dataframe(pd.DataFrame(_sample_records()))

    for mode in ("quick", "detailed"):
        tf = build_feature_transformer(mode=mode, min_df=1, max_features=500)
        X = tf.fit_transform(df)
        assert sparse.issparse(X)
        if X.nnz > 0:
            assert X.data.min() >= 0.0

        names = list(tf.get_feature_names_out())
        assert not any("job_id" in n or "fraudulent" in n or "content_group_id" in n for n in names)

        # Verify MultinomialNB fits without non-negative value errors
        pipe = Pipeline([
            ("features", build_feature_transformer(mode=mode, min_df=1, max_features=500)),
            ("clf", MultinomialNB()),
        ])
        pipe.fit(df, df[TARGET_COLUMN])
        proba = pipe.predict_proba(df)
        assert proba.shape == (len(df), 2)


def test_quick_scan_is_invariant_to_unavailable_metadata() -> None:
    """Verify Quick Scan ignores structured metadata fields to avoid training-serving skew."""
    rec_a = clean_record({
        "title": "Cloud Support Analyst",
        "description": "Support production cloud workloads and customer tickets.",
        "has_company_logo": 1,
        "has_questions": 1,
        "employment_type": "Full-time",
    })
    rec_b = clean_record({
        "title": "Cloud Support Analyst",
        "description": "Support production cloud workloads and customer tickets.",
        "has_company_logo": 0,
        "has_questions": 0,
        "employment_type": "missing",
    })

    tf = build_feature_transformer(mode="quick", min_df=1, max_features=200)
    X = tf.fit_transform(pd.DataFrame([rec_a, rec_b]))
    diff = np.abs((X[0] - X[1]).toarray()).max()
    assert diff == 0.0


def test_dev_cv_splits_exclude_held_out_test_and_have_zero_group_overlap() -> None:
    """Verify Phase 4 CV loads only dev rows and enforces group isolation in every fold."""
    manifest = load_split_manifest()
    dev_df = load_development_dataframe()

    assert len(dev_df) == manifest["dev_rows"]
    assert len(set(dev_df["job_id"]).intersection(set(manifest["test_job_ids"]))) == 0

    splits = get_dev_cv_splits(dev_df)
    assert len(splits) == 5
    groups = dev_df["content_group_id"].to_numpy()
    for tr_idx, va_idx in splits:
        assert len(set(tr_idx).intersection(set(va_idx))) == 0
        assert len(set(groups[tr_idx]).intersection(set(groups[va_idx]))) == 0
