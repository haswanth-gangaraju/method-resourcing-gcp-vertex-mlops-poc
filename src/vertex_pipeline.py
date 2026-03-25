"""
GCP Vertex AI MLOps Pipeline POC
Demonstrates: model training, registration, endpoint deployment, monitoring,
retraining triggers, and CI/CD gating for production ML on GCP.
"""
from __future__ import annotations
import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


# ---------------------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------------------

@dataclass
class ModelVersion:
    name: str
    version: int
    metrics: dict[str, float]
    artifact_uri: str
    status: str = "registered"  # registered | staging | production | retired
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    lineage_hash: str = ""

    def __post_init__(self):
        payload = f"{self.name}:{self.version}:{self.artifact_uri}"
        self.lineage_hash = hashlib.sha256(payload.encode()).hexdigest()[:12]


class ModelRegistry:
    """Vertex AI Model Registry simulation with version management."""

    def __init__(self):
        self._models: dict[str, list[ModelVersion]] = {}

    def register(self, name: str, metrics: dict[str, float], artifact_uri: str) -> ModelVersion:
        if name not in self._models:
            self._models[name] = []
        version = len(self._models[name]) + 1
        mv = ModelVersion(name=name, version=version, metrics=metrics, artifact_uri=artifact_uri)
        self._models[name].append(mv)
        return mv

    def promote(self, name: str, version: int, target_status: str) -> ModelVersion:
        mv = self._get(name, version)
        valid_transitions = {
            "registered": ["staging"],
            "staging": ["production", "registered"],
            "production": ["retired"],
        }
        if target_status not in valid_transitions.get(mv.status, []):
            raise ValueError(f"Invalid transition: {mv.status} -> {target_status}")
        mv.status = target_status
        return mv

    def get_production(self, name: str) -> ModelVersion | None:
        for mv in reversed(self._models.get(name, [])):
            if mv.status == "production":
                return mv
        return None

    def _get(self, name: str, version: int) -> ModelVersion:
        for mv in self._models.get(name, []):
            if mv.version == version:
                return mv
        raise KeyError(f"Model {name} v{version} not found")

    def list_versions(self, name: str) -> list[ModelVersion]:
        return list(self._models.get(name, []))


# ---------------------------------------------------------------------------
# Training Pipeline
# ---------------------------------------------------------------------------

@dataclass
class TrainingJob:
    job_id: str
    model_name: str
    features: list[str]
    dataset_uri: str
    hyperparams: dict[str, Any]
    status: str = "pending"
    metrics: dict[str, float] = field(default_factory=dict)
    artifact_uri: str = ""

    def run(self) -> "TrainingJob":
        """Simulate Vertex AI Custom Training Job execution."""
        self.status = "running"
        # Simulate training — deterministic metrics from hyperparams
        lr = self.hyperparams.get("learning_rate", 0.01)
        epochs = self.hyperparams.get("epochs", 10)
        base_acc = 0.82 + (epochs * 0.003) - abs(lr - 0.001) * 10
        self.metrics = {
            "accuracy": round(min(base_acc, 0.97), 4),
            "f1_score": round(min(base_acc - 0.02, 0.95), 4),
            "loss": round(max(0.05, 0.5 - epochs * 0.02), 4),
        }
        self.artifact_uri = f"gs://mlops-poc-artifacts/{self.model_name}/{self.job_id}/model.pkl"
        self.status = "succeeded"
        return self


# ---------------------------------------------------------------------------
# Deployment Gate (CI/CD)
# ---------------------------------------------------------------------------

class DeploymentGate:
    """Validates model quality before promoting to staging/production."""

    THRESHOLDS = {
        "accuracy": 0.85,
        "f1_score": 0.83,
        "loss": 0.20,  # loss must be BELOW threshold
    }

    def check(self, mv: ModelVersion) -> tuple[bool, list[str]]:
        failures = []
        for metric, threshold in self.THRESHOLDS.items():
            value = mv.metrics.get(metric)
            if value is None:
                failures.append(f"Missing metric: {metric}")
                continue
            if metric == "loss":
                if value > threshold:
                    failures.append(f"{metric}={value:.4f} exceeds max {threshold}")
            else:
                if value < threshold:
                    failures.append(f"{metric}={value:.4f} below min {threshold}")
        return len(failures) == 0, failures


# ---------------------------------------------------------------------------
# Vertex AI Endpoint (inference simulation)
# ---------------------------------------------------------------------------

@dataclass
class PredictionRequest:
    instance: dict[str, Any]
    request_id: str = field(default_factory=lambda: hashlib.md5(str(time.time()).encode()).hexdigest()[:8])


@dataclass
class PredictionResponse:
    request_id: str
    prediction: Any
    confidence: float
    model_name: str
    model_version: int
    latency_ms: float


class VertexEndpoint:
    """Simulates Vertex AI Endpoint with traffic splitting and logging."""

    def __init__(self, endpoint_id: str, registry: ModelRegistry):
        self.endpoint_id = endpoint_id
        self.registry = registry
        self._logs: list[dict] = []
        self._request_count = 0
        self._error_count = 0

    def predict(self, model_name: str, request: PredictionRequest) -> PredictionResponse:
        self._request_count += 1
        mv = self.registry.get_production(model_name)
        if mv is None:
            self._error_count += 1
            raise RuntimeError(f"No production model for {model_name}")

        start = time.perf_counter()
        # Deterministic prediction based on input hash
        input_hash = int(hashlib.md5(json.dumps(request.instance, sort_keys=True).encode()).hexdigest(), 16)
        confidence = 0.70 + (input_hash % 28) / 100.0
        prediction = "class_A" if confidence > 0.82 else "class_B"
        latency = (time.perf_counter() - start) * 1000 + 12.5  # baseline 12.5ms

        log_entry = {
            "request_id": request.request_id,
            "model": model_name,
            "version": mv.version,
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "latency_ms": round(latency, 2),
            "ts": datetime.utcnow().isoformat(),
        }
        self._logs.append(log_entry)
        return PredictionResponse(
            request_id=request.request_id,
            prediction=prediction,
            confidence=round(confidence, 4),
            model_name=model_name,
            model_version=mv.version,
            latency_ms=round(latency, 2),
        )

    def get_logs(self) -> list[dict]:
        return list(self._logs)

    @property
    def error_rate(self) -> float:
        if self._request_count == 0:
            return 0.0
        return self._error_count / self._request_count


# ---------------------------------------------------------------------------
# Drift Monitor + Retraining Trigger
# ---------------------------------------------------------------------------

class DriftMonitor:
    """
    Monitors prediction confidence distribution for drift.
    Triggers retraining when rolling mean confidence drops below threshold.
    """

    def __init__(self, confidence_threshold: float = 0.78, window: int = 5):
        self.confidence_threshold = confidence_threshold
        self.window = window
        self._history: list[float] = []

    def record(self, confidence: float) -> None:
        self._history.append(confidence)

    def rolling_mean(self) -> float | None:
        if len(self._history) < self.window:
            return None
        return sum(self._history[-self.window:]) / self.window

    def should_retrain(self) -> bool:
        mean = self.rolling_mean()
        if mean is None:
            return False
        return mean < self.confidence_threshold

    def status(self) -> dict:
        mean = self.rolling_mean()
        return {
            "rolling_mean_confidence": round(mean, 4) if mean is not None else None,
            "threshold": self.confidence_threshold,
            "window_size": self.window,
            "observations": len(self._history),
            "drift_detected": self.should_retrain(),
        }


# ---------------------------------------------------------------------------
# Incremental Training Scheduler (BigQuery watermark pattern)
# ---------------------------------------------------------------------------

@dataclass
class WatermarkRecord:
    table: str
    last_processed_ts: str
    rows_processed: int


class IncrementalTrainer:
    """
    Simulates BigQuery watermark-based incremental training data extraction.
    Only fetches rows newer than the last processed timestamp.
    """

    def __init__(self):
        self._watermarks: dict[str, WatermarkRecord] = {}

    def get_new_rows(self, table: str, available_rows: list[dict]) -> tuple[list[dict], WatermarkRecord]:
        wm = self._watermarks.get(table)
        if wm is None:
            new_rows = available_rows
        else:
            new_rows = [r for r in available_rows if r["ts"] > wm.last_processed_ts]

        if new_rows:
            latest_ts = max(r["ts"] for r in new_rows)
            record = WatermarkRecord(table=table, last_processed_ts=latest_ts, rows_processed=len(new_rows))
            self._watermarks[table] = record
        else:
            record = self._watermarks.get(table, WatermarkRecord(table=table, last_processed_ts="", rows_processed=0))

        return new_rows, record
