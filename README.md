# AI-Driven Self-Healing Kubernetes Platform

An intelligent Kubernetes observability, anomaly detection, and automated self-healing platform built with **Python**, **Kubernetes API**, **Scikit-Learn (Isolation Forest)**, **Plotly**, and **Streamlit**.

## Architecture
`Monitor -> Detect -> Diagnose -> Recover -> Verify`

- **Cluster Client (`src/cluster_client.py`)**: Connects to a live Kubernetes cluster (e.g., KIND on Docker) via `kubeconfig`, or seamlessly falls back to a built-in **Local Cluster Simulator** if no cluster is running.
- **ML Anomaly Detector (`src/anomaly_detector.py`)**: Uses an **Isolation Forest** model trained on baseline pod telemetry (CPU %, Memory %, Restarts, Latency, Error Rate) combined with deterministic Kubernetes health rules.
- **Self-Healing Engine (`src/healing_engine.py`)**: Executes allowlisted recovery actions (`Replace Pod`, `Scale Up Deployment`, `Restart Pod`), verifies replacement pod readiness, and records MTTR in the Incident Audit Log.
- **Operations Dashboard (`app.py`)**: Interactive Streamlit UI for live monitoring, chaos/failure simulation, ML anomaly scoring, and CSV incident reporting.

## Quick Start (Demo)

### 1. Run the Dashboard Immediately
```bash
streamlit run app.py
```

### 2. (Optional) Connect to a Live KIND Cluster
If Docker Desktop & `kind` are installed:
```bash
kind create cluster --name self-healing-demo
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
streamlit run app.py
```
The dashboard automatically detects your `kubeconfig` and switches to **Live Kubernetes (KIND)** mode.
