"""ML-based Anomaly Detection (Isolation Forest) + Rule-Based Root-Cause Diagnosis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from sklearn.ensemble import IsolationForest

from src.cluster_client import PodInfo


@dataclass
class DiagnosisResult:
    """Result of evaluating a pod or cluster state."""

    pod_name: str
    is_anomaly: bool
    anomaly_score: float  # 0.0 (normal) to 1.0 (severe anomaly)
    failure_class: str
    root_cause: str
    recommended_action: str
    severity: str  # Healthy, Warning, Critical


class AnomalyDetector:
    """Combines an Isolation Forest model with deterministic Kubernetes health rules."""

    def __init__(self, random_state: int = 42):
        self.model = IsolationForest(
            n_estimators=100,
            contamination=0.05,
            random_state=random_state,
        )
        self._fit_baseline()

    def _fit_baseline(self) -> None:
        """Train Isolation Forest on synthetic normal Kubernetes pod telemetry."""
        rng = np.random.default_rng(42)
        n_samples = 400
        cpu = rng.normal(22.0, 6.0, n_samples).clip(5.0, 50.0)
        mem = rng.normal(35.0, 7.0, n_samples).clip(12.0, 60.0)
        restarts = rng.choice([0, 0, 0, 0, 1], size=n_samples)
        latency = rng.normal(30.0, 8.0, n_samples).clip(10.0, 75.0)
        err_rate = rng.normal(0.15, 0.1, n_samples).clip(0.0, 1.0)
        X_train = np.column_stack([cpu, mem, restarts, latency, err_rate])
        self.model.fit(X_train)

    def evaluate_pod(self, pod: PodInfo) -> DiagnosisResult:
        """Evaluate a single pod using both ML anomaly scoring and Kubernetes state rules."""
        features = np.array([[pod.cpu_pct, pod.memory_pct, pod.restarts, pod.latency_ms, pod.error_rate]])
        raw_score = float(self.model.decision_function(features)[0])
        # Map decision_function (typically [-0.35, +0.25]) to [0, 1] anomaly probability
        anomaly_score = round(float(np.clip(0.5 - raw_score * 1.8, 0.0, 1.0)), 3)
        ml_flagged = self.model.predict(features)[0] == -1

        if pod.phase in ("CrashLoopBackOff", "Error", "Failed") or (not pod.ready and pod.restarts >= 3):
            return DiagnosisResult(
                pod_name=pod.name,
                is_anomaly=True,
                anomaly_score=max(anomaly_score, 0.92),
                failure_class="CrashLoopBackOff",
                root_cause="Container repeatedly crashing after startup (exit/probe failure).",
                recommended_action="Replace Pod",
                severity="Critical",
            )

        # Allow startup grace period (20s) for newly scheduled Kubernetes pods
        if pod.phase in ("Pending", "ContainerCreating", "PodInitializing", "Terminating") or (
            pod.phase == "Running" and not pod.ready and pod.age_seconds < 20 and pod.restarts == 0
        ):
            return DiagnosisResult(
                pod_name=pod.name,
                is_anomaly=False,
                anomaly_score=0.25,
                failure_class="Starting / Reconciling",
                root_cause=f"Pod in '{pod.phase}' within startup grace period ({pod.age_seconds}s).",
                recommended_action="None",
                severity="Healthy",
            )

        if pod.cpu_pct >= 85.0 or pod.memory_pct >= 85.0:
            return DiagnosisResult(
                pod_name=pod.name,
                is_anomaly=True,
                anomaly_score=max(anomaly_score, 0.86),
                failure_class="Resource Pressure (CPU/Memory)",
                root_cause=f"High resource utilization (CPU {pod.cpu_pct}%, Mem {pod.memory_pct}%) causing latency spike ({pod.latency_ms} ms).",
                recommended_action="Scale Up Deployment",
                severity="Critical",
            )

        if pod.phase != "Running" or not pod.ready:
            return DiagnosisResult(
                pod_name=pod.name,
                is_anomaly=True,
                anomaly_score=max(anomaly_score, 0.78),
                failure_class="Pod Unhealthy / Not Ready",
                root_cause=f"Pod in phase '{pod.phase}' and failing readiness checks.",
                recommended_action="Replace Pod",
                severity="Warning",
            )

        if ml_flagged and anomaly_score >= 0.65:
            return DiagnosisResult(
                pod_name=pod.name,
                is_anomaly=True,
                anomaly_score=anomaly_score,
                failure_class="ML Telemetry Anomaly",
                root_cause="Isolation Forest detected multivariate deviation from baseline.",
                recommended_action="Monitor / Restart Pod",
                severity="Warning",
            )

        return DiagnosisResult(
            pod_name=pod.name,
            is_anomaly=False,
            anomaly_score=min(anomaly_score, 0.35),
            failure_class="Healthy",
            root_cause="Operating within normal baseline.",
            recommended_action="None",
            severity="Healthy",
        )

    def evaluate_cluster(self, pods: List[PodInfo], desired_replicas: int) -> List[DiagnosisResult]:
        """Evaluate all pods plus replica-count availability."""
        results = [self.evaluate_pod(p) for p in pods]
        running_ready = sum(1 for p in pods if p.phase == "Running" and p.ready)
        if running_ready < desired_replicas:
            results.insert(
                0,
                DiagnosisResult(
                    pod_name="deployment/healing-demo",
                    is_anomaly=True,
                    anomaly_score=0.95,
                    failure_class="Replica Deficit (A < R)",
                    root_cause=f"Only {running_ready}/{desired_replicas} healthy replicas running.",
                    recommended_action="Replace Pod",
                    severity="Critical",
                ),
            )
        return results
