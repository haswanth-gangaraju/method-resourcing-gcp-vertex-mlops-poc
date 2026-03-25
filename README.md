# GCP Vertex AI MLOps Pipeline POC

**Role:** Contract Machine Learning Engineer (LLM & GCP)
**Company:** Method Resourcing (RSG Plc)
**Rate:** £500–£600/day | Outside IR35 | London | 6 months

---

## What This Demonstrates

End-to-end production ML lifecycle on GCP using Vertex AI patterns:

| Component | What It Does |
|-----------|-------------|
| **ModelRegistry** | Version management with lineage hashing, status transitions (registered → staging → production → retired) |
| **TrainingJob** | Vertex AI Custom Training Job simulation with hyperparameter-driven metrics |
| **DeploymentGate** | CI/CD quality gate — blocks promotion if accuracy/F1/loss thresholds not met |
| **VertexEndpoint** | Online prediction endpoint with request logging and error rate tracking |
| **DriftMonitor** | Rolling confidence window monitor — triggers retraining when drift detected |
| **IncrementalTrainer** | BigQuery watermark-based incremental training data extraction |

## Stack

- **GCP:** Vertex AI, BigQuery, Cloud Run, Cloud Functions, Cloud Storage, Pub/Sub, GKE
- **MLOps:** MLflow-style model registry, CI/CD gates, drift monitoring, retraining automation
- **Python:** Pure Python, no external ML deps — testable anywhere

## Run Tests

```bash
pip install pytest
pytest tests/ -v
```

## Architecture

```
TrainingJob (Vertex AI Custom Training)
    ↓
ModelRegistry (version + lineage)
    ↓
DeploymentGate (CI/CD quality check)
    ↓
VertexEndpoint (online prediction + logging)
    ↓
DriftMonitor (rolling confidence window)
    ↓
IncrementalTrainer (BigQuery watermark → retrain trigger)
```
