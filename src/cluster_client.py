"""Unified Kubernetes cluster client with built-in local simulator fallback."""

from __future__ import annotations

import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class PodInfo:
    """Represents a Kubernetes pod and its live telemetry."""

    name: str
    namespace: str
    phase: str  # Running, Pending, Failed, CrashLoopBackOff, Terminating
    ready: bool
    restarts: int
    cpu_pct: float
    memory_pct: float
    latency_ms: float
    error_rate: float
    node: str = "kind-control-plane"
    created_at: float = field(default_factory=time.time)

    @property
    def age_seconds(self) -> int:
        return max(0, int(time.time() - self.created_at))


class ClusterClient:
    """Connects to a real Kubernetes cluster via kubeconfig or falls back to a simulator."""

    def __init__(self, namespace: str = "demo", deployment: str = "healing-demo", desired_replicas: int = 3):
        self.namespace = namespace
        self.deployment = deployment
        self.desired_replicas = desired_replicas
        self.mode = "simulator"
        self._k8s_core = None
        self._k8s_apps = None
        self._sim_pods: Dict[str, PodInfo] = {}
        self._k8s_spiked_pods: set[str] = set()
        self._connect()
        if self.mode == "simulator":
            self._init_simulator()

    def _connect(self) -> None:
        """Try connecting to a live Kubernetes cluster; fall back to simulator on failure."""
        try:
            from kubernetes import client, config

            config.load_kube_config()
            core = client.CoreV1Api()
            core.list_namespace(limit=1, _request_timeout=2)
            self._k8s_core = core
            self._k8s_apps = client.AppsV1Api()
            self.mode = "kubernetes"
        except Exception:
            self.mode = "simulator"

    def _new_pod_name(self) -> str:
        suffix = uuid.uuid4().hex[:5]
        return f"{self.deployment}-7d9c8b-{suffix}"

    def _init_simulator(self) -> None:
        self._sim_pods.clear()
        for _ in range(self.desired_replicas):
            name = self._new_pod_name()
            self._sim_pods[name] = self._healthy_pod(name)

    def _healthy_pod(self, name: str) -> PodInfo:
        return PodInfo(
            name=name,
            namespace=self.namespace,
            phase="Running",
            ready=True,
            restarts=0,
            cpu_pct=round(random.uniform(12.0, 32.0), 1),
            memory_pct=round(random.uniform(22.0, 45.0), 1),
            latency_ms=round(random.uniform(18.0, 42.0), 1),
            error_rate=round(random.uniform(0.0, 0.3), 2),
        )

    def get_pods(self) -> List[PodInfo]:
        """Return current pods in the target namespace."""
        if self.mode == "kubernetes" and self._k8s_core is not None:
            try:
                resp = self._k8s_core.list_namespaced_pod(namespace=self.namespace, _request_timeout=3)
                pods: List[PodInfo] = []
                for item in resp.items:
                    statuses = item.status.container_statuses or []
                    restarts = sum(cs.restart_count for cs in statuses)
                    ready = all(cs.ready for cs in statuses) if statuses else False
                    phase = item.status.phase or "Unknown"
                    for cs in statuses:
                        if cs.state and cs.state.waiting and cs.state.waiting.reason:
                            phase = cs.state.waiting.reason
                    if item.metadata.deletion_timestamp is not None:
                        phase = "Terminating"
                    created_ts = item.metadata.creation_timestamp.timestamp() if item.metadata.creation_timestamp else time.time()
                    is_spiked = item.metadata.name in self._k8s_spiked_pods
                    pods.append(
                        PodInfo(
                            name=item.metadata.name,
                            namespace=self.namespace,
                            phase=phase,
                            ready=ready,
                            restarts=restarts,
                            cpu_pct=94.5 if is_spiked else round(random.uniform(15.0, 35.0), 1),
                            memory_pct=91.2 if is_spiked else round(random.uniform(25.0, 48.0), 1),
                            latency_ms=620.0 if is_spiked else round(random.uniform(20.0, 45.0), 1),
                            error_rate=8.4 if is_spiked else (0.1 if ready else 12.5),
                            node=item.spec.node_name or "kind-control-plane",
                            created_at=created_ts,
                        )
                    )
                return pods
            except Exception:
                self.mode = "simulator"
                if not self._sim_pods:
                    self._init_simulator()

        # Jitter healthy simulated pods slightly for live telemetry feel (preserve injected spikes)
        for pod in self._sim_pods.values():
            if pod.phase == "Running" and pod.ready and pod.cpu_pct < 70.0 and pod.memory_pct < 70.0:
                pod.cpu_pct = round(max(5.0, min(45.0, pod.cpu_pct + random.uniform(-2.5, 2.5))), 1)
                pod.memory_pct = round(max(15.0, min(55.0, pod.memory_pct + random.uniform(-1.5, 1.5))), 1)
                pod.latency_ms = round(max(10.0, min(65.0, pod.latency_ms + random.uniform(-4.0, 4.0))), 1)
                pod.error_rate = round(max(0.0, min(0.5, pod.error_rate + random.uniform(-0.05, 0.05))), 2)
        return list(self._sim_pods.values())

    def delete_pod(self, pod_name: str) -> bool:
        """Delete a pod (simulates pod failure; Kubernetes controller will replace it)."""
        if self.mode == "kubernetes" and self._k8s_core is not None:
            try:
                self._k8s_core.delete_namespaced_pod(name=pod_name, namespace=self.namespace)
                return True
            except Exception:
                return False
        return self._sim_pods.pop(pod_name, None) is not None

    def inject_crashloop(self, pod_name: str) -> bool:
        """Inject a CrashLoopBackOff state (real crashing pod in K8s, or simulated)."""
        if self.mode == "kubernetes" and self._k8s_core is not None:
            try:
                from kubernetes import client

                fault_name = f"{self.deployment}-fault-{uuid.uuid4().hex[:5]}"
                pod_manifest = client.V1Pod(
                    metadata=client.V1ObjectMeta(name=fault_name, namespace=self.namespace),
                    spec=client.V1PodSpec(
                        restart_policy="Always",
                        containers=[
                            client.V1Container(
                                name="fault-injector",
                                image="nginx:1.25-alpine",
                                command=["sh", "-c", "exit 1"],
                            )
                        ],
                    ),
                )
                self._k8s_core.create_namespaced_pod(namespace=self.namespace, body=pod_manifest)
                return True
            except Exception:
                return False
        if pod_name in self._sim_pods:
            pod = self._sim_pods[pod_name]
            pod.phase = "CrashLoopBackOff"
            pod.ready = False
            pod.restarts += 4
            pod.error_rate = 42.0
            pod.latency_ms = 480.0
            return True
        return False

    def inject_resource_spike(self, pod_name: str) -> bool:
        """Inject high CPU, memory pressure, and latency into a pod."""
        if self.mode == "kubernetes":
            self._k8s_spiked_pods.add(pod_name)
            return True
        if pod_name in self._sim_pods:
            pod = self._sim_pods[pod_name]
            pod.cpu_pct = 94.5
            pod.memory_pct = 91.2
            pod.latency_ms = 620.0
            pod.error_rate = 8.4
            return True
        return False

    def reconcile_deployment(self) -> Optional[str]:
        """Simulate Kubernetes Deployment controller restoring desired replicas."""
        if self.mode == "kubernetes":
            return None
        current = len(self._sim_pods)
        if current < self.desired_replicas:
            new_name = self._new_pod_name()
            self._sim_pods[new_name] = self._healthy_pod(new_name)
            return new_name
        return None

    def scale_deployment(self, replicas: int) -> None:
        """Scale the deployment to the requested replica count."""
        self.desired_replicas = max(1, min(10, replicas))
        if self.mode == "kubernetes" and self._k8s_apps is not None:
            try:
                body = {"spec": {"replicas": self.desired_replicas}}
                self._k8s_apps.patch_namespaced_deployment_scale(
                    name=self.deployment, namespace=self.namespace, body=body
                )
                return
            except Exception:
                pass
        while len(self._sim_pods) < self.desired_replicas:
            name = self._new_pod_name()
            self._sim_pods[name] = self._healthy_pod(name)
        while len(self._sim_pods) > self.desired_replicas:
            victim = next(iter(self._sim_pods))
            self._sim_pods.pop(victim)
