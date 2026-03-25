"""
Tests for GCP Vertex AI MLOps Pipeline POC
Covers: model registry, training jobs, deployment gates, endpoint inference,
drift monitoring, and incremental training with BigQuery watermark pattern.
"""
import pytest
from src.vertex_pipeline import (
    ModelRegistry, ModelVersion, TrainingJob, DeploymentGate,
    VertexEndpoint, PredictionRequest, DriftMonitor, IncrementalTrainer,
    WatermarkRecord,
)


# ---------------------------------------------------------------------------
# ModelRegistry Tests
# ---------------------------------------------------------------------------

class TestModelRegistry:

    def test_register_creates_version_1(self):
        reg = ModelRegistry()
        mv = reg.register("fraud_model", {"accuracy": 0.91, "f1_score": 0.89, "loss": 0.12}, "gs://bucket/v1")
        assert mv.version == 1
        assert mv.name == "fraud_model"
        assert mv.status == "registered"

    def test_register_increments_version(self):
        reg = ModelRegistry()
        reg.register("fraud_model", {"accuracy": 0.91, "f1_score": 0.89, "loss": 0.12}, "gs://bucket/v1")
        mv2 = reg.register("fraud_model", {"accuracy": 0.93, "f1_score": 0.91, "loss": 0.10}, "gs://bucket/v2")
        assert mv2.version == 2

    def test_lineage_hash_is_deterministic(self):
        reg = ModelRegistry()
        mv = reg.register("fraud_model", {"accuracy": 0.91, "f1_score": 0.89, "loss": 0.12}, "gs://bucket/v1")
        assert len(mv.lineage_hash) == 12
        # Same inputs produce same hash
        import hashlib
        expected = hashlib.sha256(f"fraud_model:1:gs://bucket/v1".encode()).hexdigest()[:12]
        assert mv.lineage_hash == expected

    def test_promote_registered_to_staging(self):
        reg = ModelRegistry()
        mv = reg.register("churn_model", {"accuracy": 0.88, "f1_score": 0.86, "loss": 0.15}, "gs://bucket/v1")
        promoted = reg.promote("churn_model", 1, "staging")
        assert promoted.status == "staging"

    def test_promote_staging_to_production(self):
        reg = ModelRegistry()
        reg.register("churn_model", {"accuracy": 0.88, "f1_score": 0.86, "loss": 0.15}, "gs://bucket/v1")
        reg.promote("churn_model", 1, "staging")
        mv = reg.promote("churn_model", 1, "production")
        assert mv.status == "production"

    def test_invalid_promotion_raises(self):
        reg = ModelRegistry()
        reg.register("churn_model", {"accuracy": 0.88, "f1_score": 0.86, "loss": 0.15}, "gs://bucket/v1")
        with pytest.raises(ValueError, match="Invalid transition"):
            reg.promote("churn_model", 1, "production")  # must go registered->staging first

    def test_get_production_returns_latest_production(self):
        reg = ModelRegistry()
        reg.register("model", {"accuracy": 0.88, "f1_score": 0.86, "loss": 0.15}, "gs://v1")
        reg.promote("model", 1, "staging")
        reg.promote("model", 1, "production")
        reg.register("model", {"accuracy": 0.90, "f1_score": 0.88, "loss": 0.12}, "gs://v2")
        reg.promote("model", 2, "staging")
        reg.promote("model", 2, "production")
        prod = reg.get_production("model")
        assert prod.version == 2

    def test_get_production_returns_none_if_no_production(self):
        reg = ModelRegistry()
        reg.register("model", {"accuracy": 0.88, "f1_score": 0.86, "loss": 0.15}, "gs://v1")
        assert reg.get_production("model") is None

    def test_list_versions(self):
        reg = ModelRegistry()
        reg.register("model", {"accuracy": 0.88, "f1_score": 0.86, "loss": 0.15}, "gs://v1")
        reg.register("model", {"accuracy": 0.90, "f1_score": 0.88, "loss": 0.12}, "gs://v2")
        versions = reg.list_versions("model")
        assert len(versions) == 2

    def test_missing_model_raises(self):
        reg = ModelRegistry()
        with pytest.raises(KeyError):
            reg.promote("nonexistent", 1, "staging")


# ---------------------------------------------------------------------------
# TrainingJob Tests
# ---------------------------------------------------------------------------

class TestTrainingJob:

    def _make_job(self, lr=0.001, epochs=10):
        return TrainingJob(
            job_id="job-001",
            model_name="fraud_model",
            features=["amount", "merchant", "hour"],
            dataset_uri="bq://project.dataset.table",
            hyperparams={"learning_rate": lr, "epochs": epochs},
        )

    def test_job_runs_and_succeeds(self):
        job = self._make_job()
        job.run()
        assert job.status == "succeeded"

    def test_job_produces_metrics(self):
        job = self._make_job()
        job.run()
        assert "accuracy" in job.metrics
        assert "f1_score" in job.metrics
        assert "loss" in job.metrics

    def test_more_epochs_improves_accuracy(self):
        j5 = self._make_job(epochs=5).run()
        j20 = self._make_job(epochs=20).run()
        assert j20.metrics["accuracy"] >= j5.metrics["accuracy"]

    def test_artifact_uri_generated(self):
        job = self._make_job().run()
        assert job.artifact_uri.startswith("gs://")
        assert "fraud_model" in job.artifact_uri

    def test_status_starts_pending(self):
        job = self._make_job()
        assert job.status == "pending"


# ---------------------------------------------------------------------------
# DeploymentGate Tests
# ---------------------------------------------------------------------------

class TestDeploymentGate:

    def _make_mv(self, acc=0.90, f1=0.88, loss=0.10):
        return ModelVersion(
            name="model", version=1,
            metrics={"accuracy": acc, "f1_score": f1, "loss": loss},
            artifact_uri="gs://bucket/v1"
        )

    def test_passing_model_gates(self):
        gate = DeploymentGate()
        ok, failures = gate.check(self._make_mv())
        assert ok
        assert failures == []

    def test_low_accuracy_fails_gate(self):
        gate = DeploymentGate()
        ok, failures = gate.check(self._make_mv(acc=0.80))
        assert not ok
        assert any("accuracy" in f for f in failures)

    def test_low_f1_fails_gate(self):
        gate = DeploymentGate()
        ok, failures = gate.check(self._make_mv(f1=0.80))
        assert not ok
        assert any("f1_score" in f for f in failures)

    def test_high_loss_fails_gate(self):
        gate = DeploymentGate()
        ok, failures = gate.check(self._make_mv(loss=0.30))
        assert not ok
        assert any("loss" in f for f in failures)

    def test_missing_metric_fails_gate(self):
        gate = DeploymentGate()
        mv = ModelVersion(name="m", version=1, metrics={"accuracy": 0.90}, artifact_uri="gs://v1")
        ok, failures = gate.check(mv)
        assert not ok
        assert any("Missing metric" in f for f in failures)

    def test_multiple_failures_reported(self):
        gate = DeploymentGate()
        ok, failures = gate.check(self._make_mv(acc=0.70, f1=0.68, loss=0.50))
        assert not ok
        assert len(failures) >= 3


# ---------------------------------------------------------------------------
# VertexEndpoint Tests
# ---------------------------------------------------------------------------

class TestVertexEndpoint:

    def _setup(self):
        reg = ModelRegistry()
        mv = reg.register("churn", {"accuracy": 0.90, "f1_score": 0.88, "loss": 0.10}, "gs://v1")
        reg.promote("churn", 1, "staging")
        reg.promote("churn", 1, "production")
        endpoint = VertexEndpoint("endpoint-001", reg)
        return endpoint, reg

    def test_predict_returns_response(self):
        endpoint, _ = self._setup()
        req = PredictionRequest(instance={"amount": 150.0, "merchant": "Amazon", "hour": 14})
        resp = endpoint.predict("churn", req)
        assert resp.prediction in ("class_A", "class_B")
        assert 0.0 <= resp.confidence <= 1.0

    def test_predict_logs_entry(self):
        endpoint, _ = self._setup()
        req = PredictionRequest(instance={"amount": 150.0, "merchant": "Amazon", "hour": 14})
        endpoint.predict("churn", req)
        logs = endpoint.get_logs()
        assert len(logs) == 1
        assert logs[0]["model"] == "churn"

    def test_predict_no_production_raises(self):
        reg = ModelRegistry()
        reg.register("churn", {"accuracy": 0.90, "f1_score": 0.88, "loss": 0.10}, "gs://v1")
        endpoint = VertexEndpoint("ep", reg)
        req = PredictionRequest(instance={"amount": 100.0})
        with pytest.raises(RuntimeError, match="No production model"):
            endpoint.predict("churn", req)

    def test_error_rate_tracked(self):
        reg = ModelRegistry()
        reg.register("churn", {"accuracy": 0.90, "f1_score": 0.88, "loss": 0.10}, "gs://v1")
        endpoint = VertexEndpoint("ep", reg)
        req = PredictionRequest(instance={"amount": 100.0})
        try:
            endpoint.predict("churn", req)
        except RuntimeError:
            pass
        assert endpoint.error_rate == 1.0

    def test_deterministic_predictions(self):
        endpoint, _ = self._setup()
        req = PredictionRequest(instance={"amount": 150.0, "merchant": "Amazon", "hour": 14},
                                request_id="fixed-id")
        r1 = endpoint.predict("churn", req)
        r2 = endpoint.predict("churn", req)
        assert r1.prediction == r2.prediction
        assert r1.confidence == r2.confidence

    def test_latency_positive(self):
        endpoint, _ = self._setup()
        req = PredictionRequest(instance={"amount": 100.0})
        resp = endpoint.predict("churn", req)
        assert resp.latency_ms > 0


# ---------------------------------------------------------------------------
# DriftMonitor Tests
# ---------------------------------------------------------------------------

class TestDriftMonitor:

    def test_no_drift_initially(self):
        monitor = DriftMonitor(confidence_threshold=0.78, window=5)
        assert not monitor.should_retrain()

    def test_rolling_mean_none_before_window(self):
        monitor = DriftMonitor(window=5)
        for _ in range(4):
            monitor.record(0.90)
        assert monitor.rolling_mean() is None

    def test_rolling_mean_computed_after_window(self):
        monitor = DriftMonitor(window=3)
        for conf in [0.85, 0.87, 0.88]:
            monitor.record(conf)
        mean = monitor.rolling_mean()
        assert abs(mean - 0.8667) < 0.001

    def test_drift_detected_when_below_threshold(self):
        monitor = DriftMonitor(confidence_threshold=0.78, window=3)
        for conf in [0.70, 0.72, 0.71]:  # all below threshold
            monitor.record(conf)
        assert monitor.should_retrain()

    def test_no_drift_when_above_threshold(self):
        monitor = DriftMonitor(confidence_threshold=0.78, window=3)
        for conf in [0.85, 0.88, 0.90]:
            monitor.record(conf)
        assert not monitor.should_retrain()

    def test_status_returns_correct_structure(self):
        monitor = DriftMonitor(confidence_threshold=0.78, window=3)
        for conf in [0.80, 0.82, 0.81]:
            monitor.record(conf)
        status = monitor.status()
        assert "rolling_mean_confidence" in status
        assert "drift_detected" in status
        assert status["threshold"] == 0.78

    def test_window_uses_only_last_n(self):
        monitor = DriftMonitor(confidence_threshold=0.78, window=3)
        for conf in [0.95, 0.95, 0.95, 0.70, 0.70, 0.70]:  # last 3 are low
            monitor.record(conf)
        assert monitor.should_retrain()  # recent drift should trigger


# ---------------------------------------------------------------------------
# IncrementalTrainer (BigQuery Watermark) Tests
# ---------------------------------------------------------------------------

class TestIncrementalTrainer:

    def _make_rows(self, timestamps):
        return [{"ts": ts, "feature": i} for i, ts in enumerate(timestamps)]

    def test_first_run_returns_all_rows(self):
        trainer = IncrementalTrainer()
        rows = self._make_rows(["2026-01-01T10:00", "2026-01-01T11:00", "2026-01-01T12:00"])
        new_rows, wm = trainer.get_new_rows("features_table", rows)
        assert len(new_rows) == 3

    def test_second_run_returns_only_new_rows(self):
        trainer = IncrementalTrainer()
        batch1 = self._make_rows(["2026-01-01T10:00", "2026-01-01T11:00"])
        trainer.get_new_rows("features_table", batch1)

        batch2 = self._make_rows(["2026-01-01T10:00", "2026-01-01T11:00",
                                   "2026-01-01T12:00", "2026-01-01T13:00"])
        new_rows, wm = trainer.get_new_rows("features_table", batch2)
        assert len(new_rows) == 2
        assert all(r["ts"] > "2026-01-01T11:00" for r in new_rows)

    def test_watermark_updated_after_each_run(self):
        trainer = IncrementalTrainer()
        rows = self._make_rows(["2026-01-01T10:00", "2026-01-01T11:00", "2026-01-01T12:00"])
        _, wm = trainer.get_new_rows("features_table", rows)
        assert wm.last_processed_ts == "2026-01-01T12:00"

    def test_no_new_rows_returns_empty(self):
        trainer = IncrementalTrainer()
        rows = self._make_rows(["2026-01-01T10:00", "2026-01-01T11:00"])
        trainer.get_new_rows("features_table", rows)
        new_rows, _ = trainer.get_new_rows("features_table", rows)  # same batch again
        assert len(new_rows) == 0

    def test_watermark_count_correct(self):
        trainer = IncrementalTrainer()
        rows = self._make_rows(["2026-01-01T10:00", "2026-01-01T11:00", "2026-01-01T12:00"])
        _, wm = trainer.get_new_rows("features_table", rows)
        assert wm.rows_processed == 3

    def test_independent_watermarks_per_table(self):
        trainer = IncrementalTrainer()
        rows_a = self._make_rows(["2026-01-01T10:00", "2026-01-01T11:00"])
        rows_b = self._make_rows(["2026-01-01T08:00"])
        trainer.get_new_rows("table_a", rows_a)
        trainer.get_new_rows("table_b", rows_b)

        new_a = self._make_rows(["2026-01-01T12:00"])
        fetched_a, _ = trainer.get_new_rows("table_a", rows_a + new_a)
        assert len(fetched_a) == 1
        assert fetched_a[0]["ts"] == "2026-01-01T12:00"


# ---------------------------------------------------------------------------
# End-to-End MLOps Lifecycle Test
# ---------------------------------------------------------------------------

class TestEndToEndMLOpsLifecycle:

    def test_full_train_gate_promote_serve_monitor_retrain(self):
        # 1. Train
        reg = ModelRegistry()
        job = TrainingJob(
            job_id="e2e-001",
            model_name="llm_classifier",
            features=["text_embedding", "token_count"],
            dataset_uri="bq://proj.ds.table",
            hyperparams={"learning_rate": 0.001, "epochs": 15},
        ).run()
        assert job.status == "succeeded"

        # 2. Register
        mv = reg.register("llm_classifier", job.metrics, job.artifact_uri)
        assert mv.version == 1

        # 3. Gate check
        gate = DeploymentGate()
        ok, failures = gate.check(mv)
        assert ok, f"Gate failed: {failures}"

        # 4. Promote to production
        reg.promote("llm_classifier", 1, "staging")
        reg.promote("llm_classifier", 1, "production")
        assert reg.get_production("llm_classifier").version == 1

        # 5. Serve predictions
        endpoint = VertexEndpoint("ep-e2e", reg)
        monitor = DriftMonitor(confidence_threshold=0.78, window=3)

        for i in range(5):
            req = PredictionRequest(instance={"text_embedding": [0.1 * i, 0.2 * i], "token_count": 128 + i})
            resp = endpoint.predict("llm_classifier", req)
            monitor.record(resp.confidence)

        assert len(endpoint.get_logs()) == 5

        # 6. Check drift (with good confidences, should not retrain)
        # Override monitor with low confidence values to test retraining path
        low_monitor = DriftMonitor(confidence_threshold=0.95, window=3)
        for conf in [0.72, 0.70, 0.71]:
            low_monitor.record(conf)
        assert low_monitor.should_retrain()

        # 7. Retrain with incremental data
        trainer = IncrementalTrainer()
        new_data = [{"ts": f"2026-03-{d:02d}T10:00", "label": d % 2} for d in range(1, 6)]
        fetched, wm = trainer.get_new_rows("training_table", new_data)
        assert len(fetched) == 5

        # 8. New training job with more data
        job2 = TrainingJob(
            job_id="e2e-002",
            model_name="llm_classifier",
            features=["text_embedding", "token_count"],
            dataset_uri="bq://proj.ds.table",
            hyperparams={"learning_rate": 0.001, "epochs": 20},
        ).run()
        mv2 = reg.register("llm_classifier", job2.metrics, job2.artifact_uri)
        assert mv2.version == 2
        assert mv2.metrics["accuracy"] >= mv.metrics["accuracy"]
