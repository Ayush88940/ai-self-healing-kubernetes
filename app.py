"""AI-Driven Self-Healing Kubernetes Platform — Live Streamlit Operations Dashboard."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st

from src.anomaly_detector import AnomalyDetector
from src.cluster_client import ClusterClient
from src.healing_engine import HealingEngine

st.set_page_config(
    page_title="AI Self-Healing Kubernetes Platform",
    page_icon="🛡️",
    layout="wide",
)

# Initialize session state
if "client" not in st.session_state:
    st.session_state.client = ClusterClient(namespace="demo", deployment="healing-demo", desired_replicas=3)
if "detector" not in st.session_state:
    st.session_state.detector = AnomalyDetector()
if "engine" not in st.session_state:
    st.session_state.engine = HealingEngine(st.session_state.client, st.session_state.detector)
if "auto_heal" not in st.session_state:
    st.session_state.auto_heal = True
if "live_stream" not in st.session_state:
    st.session_state.live_stream = True
if "telemetry_history" not in st.session_state:
    st.session_state.telemetry_history = []

client: ClusterClient = st.session_state.client
detector: AnomalyDetector = st.session_state.detector
engine: HealingEngine = st.session_state.engine

# Sidebar controls
with st.sidebar:
    st.header("⚙️ Control Plane")
    mode_label = "🟢 Live Kubernetes (KIND)" if client.mode == "kubernetes" else "🔵 Local Cluster Simulator"
    st.info(f"**Mode:** {mode_label}\n\n**Namespace:** `{client.namespace}`\n\n**Deployment:** `{client.deployment}`")

    st.session_state.live_stream = st.toggle("📡 Live Streaming (2s)", value=st.session_state.live_stream)
    st.session_state.auto_heal = st.toggle("🤖 Auto-Heal Enabled", value=st.session_state.auto_heal)

    desired = st.slider("Desired Replicas", min_value=1, max_value=6, value=client.desired_replicas)
    if desired != client.desired_replicas:
        client.scale_deployment(desired)

    st.divider()
    st.subheader("🧪 Failure Simulation")
    pods_now = client.get_pods()
    pod_names = [p.name for p in pods_now]
    selected_pod = st.selectbox("Target Pod", pod_names) if pod_names else None

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        if st.button("💥 Delete Pod", use_container_width=True, disabled=not selected_pod):
            client.delete_pod(selected_pod)
            st.toast(f"Deleted pod {selected_pod}", icon="💥")
    with col_s2:
        if st.button("🔁 CrashLoop", use_container_width=True, disabled=not selected_pod):
            client.inject_crashloop(selected_pod)
            st.toast(f"Injected CrashLoopBackOff on {selected_pod}", icon="🔁")

    if st.button("🔥 Inject CPU/Memory Spike", use_container_width=True, disabled=not selected_pod):
        client.inject_resource_spike(selected_pod)
        st.toast(f"Injected resource spike on {selected_pod}", icon="🔥")

    st.divider()
    if st.button("🩺 Run Self-Healing Cycle", type="primary", use_container_width=True):
        engine.run_healing_cycle()
    if st.button("🔄 Refresh Now", use_container_width=True):
        st.rerun()

# Header
st.title("🛡️ AI-Driven Self-Healing Kubernetes Platform")
st.caption("Intelligent Failure Detection (Isolation Forest ML), Root-Cause Diagnosis & Automated Recovery Verification")


def render_live_dashboard() -> None:
    """Render live telemetry, ML anomaly detection, healing loop, and incident history."""
    if st.session_state.auto_heal:
        diagnoses = engine.run_healing_cycle()
    else:
        pods_snapshot = client.get_pods()
        diagnoses = detector.evaluate_cluster(pods_snapshot, client.desired_replicas)

    pods = client.get_pods()
    running_pods = [p for p in pods if p.phase == "Running" and p.ready]
    failed_pods = [p for p in pods if p.phase != "Running" or not p.ready]
    anomalies = [d for d in diagnoses if d.is_anomaly]

    # Record rolling telemetry history (keep last 30 samples)
    avg_cpu = round(sum(p.cpu_pct for p in pods) / len(pods), 1) if pods else 0.0
    avg_mem = round(sum(p.memory_pct for p in pods) / len(pods), 1) if pods else 0.0
    max_anom = round(max((d.anomaly_score for d in diagnoses), default=0.0) * 100, 1)
    st.session_state.telemetry_history.append(
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Avg CPU (%)": avg_cpu,
            "Avg Memory (%)": avg_mem,
            "Peak Anomaly (%)": max_anom,
        }
    )
    st.session_state.telemetry_history = st.session_state.telemetry_history[-30:]

    # Top KPI Cards
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Cluster Status",
        "Healthy" if not anomalies else "Degraded",
        delta="Normal" if not anomalies else f"{len(anomalies)} Alert(s)",
        delta_color="normal" if not anomalies else "inverse",
    )
    k2.metric("Running Pods", f"{len(running_pods)} / {client.desired_replicas}")
    k3.metric("Failed / Unhealthy", len(failed_pods))
    k4.metric("ML Engine", "Isolation Forest", delta="Live" if st.session_state.live_stream else "Paused")
    avg_mttr = round(sum(i.mttr_seconds for i in engine.incidents) / len(engine.incidents), 2) if engine.incidents else 0.0
    k5.metric("Avg MTTR", f"{avg_mttr}s", delta=f"{len(engine.incidents)} healed")

    st.divider()

    # Main 2-column layout: Live Pods + Self-Healing Loop
    left_col, right_col = st.columns([1.3, 1.0])

    with left_col:
        st.subheader("📦 Live Workload & Pod Telemetry")
        if pods:
            pod_df = pd.DataFrame(
                [
                    {
                        "Pod Name": p.name,
                        "Phase": p.phase,
                        "Ready": "✅" if p.ready else "❌",
                        "Restarts": p.restarts,
                        "CPU (%)": p.cpu_pct,
                        "Memory (%)": p.memory_pct,
                        "Latency (ms)": p.latency_ms,
                        "Age (s)": p.age_seconds,
                    }
                    for p in pods
                ]
            )
            st.dataframe(pod_df, use_container_width=True, hide_index=True)

            tab_bar, tab_trend = st.tabs(["📊 Pod Resource Usage", "📈 Live Cluster Telemetry Trend"])
            with tab_bar:
                fig = px.bar(
                    pod_df,
                    x="Pod Name",
                    y=["CPU (%)", "Memory (%)"],
                    barmode="group",
                    height=260,
                )
                fig.update_layout(margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig, use_container_width=True)
            with tab_trend:
                hist_df = pd.DataFrame(st.session_state.telemetry_history)
                fig_trend = px.line(
                    hist_df,
                    x="Time",
                    y=["Avg CPU (%)", "Avg Memory (%)", "Peak Anomaly (%)"],
                    height=260,
                )
                fig_trend.update_layout(margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_trend, use_container_width=True)
        else:
            st.warning("No pods currently running in namespace.")

    with right_col:
        st.subheader("🔄 Self-Healing Control Loop")
        st.caption("Monitor → Detect → Diagnose → Recover → Verify")
        for step in engine.last_loop_steps:
            icon = {
                "OK": "✅",
                "Verified": "✅",
                "Executed": "🛠️",
                "Complete": "🧠",
                "Triggered": "🚨",
                "Alert": "⚠️",
                "Skipped": "⏭️",
                "Pending": "⏳",
            }.get(step["status"], "•")
            st.markdown(f"**{icon} {step['stage']}** (`{step['status']}`) — {step['detail']}")

        st.divider()
        st.subheader("🧠 AI Diagnosis & Anomaly Scores")
        diag_df = pd.DataFrame(
            [
                {
                    "Target": d.pod_name,
                    "Severity": d.severity,
                    "Anomaly Score": d.anomaly_score,
                    "Diagnosis": d.failure_class,
                    "Action": d.recommended_action,
                }
                for d in diagnoses
            ]
        )
        st.dataframe(diag_df, use_container_width=True, hide_index=True)

    st.divider()

    # Incident History & Audit Log
    st.subheader("📜 Incident History & Automated Recovery Audit Log")
    if engine.incidents:
        inc_df = pd.DataFrame(
            [
                {
                    "Time": i.timestamp,
                    "Target": i.target,
                    "Failure Class": i.failure_class,
                    "Anomaly Score": i.anomaly_score,
                    "Action Taken": i.action_taken,
                    "Verification": i.verification_status,
                    "MTTR (s)": i.mttr_seconds,
                }
                for i in engine.incidents
            ]
        )
        st.dataframe(inc_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download Incident Report (CSV)",
            data=inc_df.to_csv(index=False),
            file_name="k8s_self_healing_incidents.csv",
            mime="text/csv",
        )
    else:
        st.info("No incidents recorded yet. Use the **Failure Simulation** panel in the sidebar to test automated self-healing!")


if st.session_state.live_stream:
    @st.fragment(run_every=2)
    def _live_fragment() -> None:
        render_live_dashboard()

    _live_fragment()
else:
    render_live_dashboard()
