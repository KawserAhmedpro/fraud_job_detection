"""Startup artifact loader and read-only registry for models, metadata, and metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from backend.app.core.config import settings
from backend.app.core.logging_config import logger


class ModelRegistry:
    """Holds persisted ML pipelines, metadata, and experiment metrics loaded at startup."""

    def __init__(self, artifacts_dir: Path | None = None) -> None:
        self.artifacts_dir = artifacts_dir or settings.ARTIFACTS_DIR
        self.pipelines: dict[str, Pipeline] = {}
        self.metadata: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self.loaded: bool = False

    def load(self) -> None:
        """Load persisted Joblib pipelines, model_metadata.json, and metrics_summary.json."""
        meta_path = self.artifacts_dir / "model_metadata.json"
        metrics_path = self.artifacts_dir / "metrics_summary.json"
        detailed_path = self.artifacts_dir / "detailed_model_pipeline.joblib"
        quick_path = self.artifacts_dir / "quick_model_pipeline.joblib"

        for req_path in (meta_path, metrics_path, detailed_path, quick_path):
            if not req_path.exists():
                raise FileNotFoundError(f"Required ML artifact not found: {req_path}")

        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.pipelines = {
            "detailed": joblib.load(detailed_path),
            "quick": joblib.load(quick_path),
        }
        self.loaded = True
        logger.info(
            "Loaded ML artifacts v%s (modes=%s, thresholds=%s)",
            self.metadata.get("model_version", "unknown"),
            list(self.pipelines.keys()),
            {m: self.get_threshold(m) for m in self.pipelines},
        )

    def get_pipeline(self, mode: str) -> Pipeline:
        if not self.loaded or mode not in self.pipelines:
            raise RuntimeError(f"Model pipeline for mode={mode!r} is not loaded.")
        return self.pipelines[mode]

    def get_threshold(self, mode: str) -> float:
        return float(self.metadata["models"][mode]["selected_threshold"])

    def get_model_name(self, mode: str) -> str:
        return str(self.metadata["models"][mode]["model"])

    def get_model_version(self) -> str:
        return str(self.metadata.get("model_version", "1.0.0"))

    def get_thresholds_map(self) -> dict[str, float]:
        return {m: self.get_threshold(m) for m in self.pipelines}


model_registry = ModelRegistry()
