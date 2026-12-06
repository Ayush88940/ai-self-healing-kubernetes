"""AI-Driven Self-Healing Kubernetes Platform — SRE Operations Console."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.anomaly_detector import AnomalyDetector
from src.cluster_client import ClusterClient
from src.healing_engine import HealingEngine

st.set_page_config(
    page_title="KUBE-HEAL | AI Self-Healing Kubernetes Console",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Enterprise dark NOC styling
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2.75rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 6px;
        padding: 14px 16px;
        min-height: 110px;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #9CA3AF;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem;
        font-weight: 600;
        color: #F9FAFB;
    }
    .noc-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid #1F2937;
        padding-bottom: 0.85rem;
        margin-bottom: 1.15rem;
    }
    .noc-title {
        font-size: 1.4rem;
        font-weight: 600;
        letter-spacing: -0.01em;
        color: #F9FAFB;
        margin: 0;
    }
    .noc-subtitle {
        font-size: 0.85rem;
        color: #9CA3AF;
        margin-top: 0.2rem;
    }
    .noc-badge {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.75rem;
        padding: 4px 10px;
        border-radius: 4px;
        border: 1px solid #1F2937;
        background-color: #111827;
        color: #38BDF8;
    }
    .stage-card {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-left: 3px solid #38BDF8;
        border-radius: 5px;
        padding: 10px 14px;
        margin-bottom: 8px;
    }
    .stage-card-ok { border-left-color: #10B981; }
    .stage-card-alert { border-left-color: #F59E0B; }
    .stage-card-crit { border-left-color: #EF4444; }
    .stage-title {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.8rem;
        font-weight: 600;
        color: #F3F4F6;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .stage-detail {
        font-size: 0.84rem;
        color: #9CA3AF;
        margin-top: 3px;
    }
    </style>
    """,
    unsafe_allow_html=True,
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

# Sidebar Control Plane
with st.sidebar:
    st.markdown("### CONTROL PLANE")
    mode_text = "LIVE KUBERNETES (KIND)" if client.mode == "kubernetes" else "LOCAL CLUSTER SIMULATOR"
    st.code(
        f"MODE       : {mode_text}\n"
        f"NAMESPACE  : {client.namespace}\n"
        f"DEPLOYMENT : {client.deployment}\n"
        f"ML ENGINE  : IsolationForest",
        language="text",
    )

    st.session_state.live_stream = st.toggle("Live Telemetry Stream (2s)", value=st.session_state.live_stream)
    st.session_state.auto_heal = st.toggle("Automated Remediation", value=st.session_state.auto_heal)

    desired = st.slider("Desired Replicas", min_value=1, max_value=6, value=client.desired_replicas)
    if desired != client.desired_replicas:
        client.scale_deployment(desired)

    st.divider()
    st.markdown("### CHAOS INJECTION")
    pods_now = client.get_pods()
    pod_names = [p.name for p in pods_now]
    selected_pod = st.selectbox("Target Pod", pod_names) if pod_names else None

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Delete Pod", use_container_width=True, disabled=not selected_pod):
            client.delete_pod(selected_pod)
            st.toast(f"Terminated pod {selected_pod}")
    with c2:
        if st.button("CrashLoop", use_container_width=True, disabled=not selected_pod):
            client.inject_crashloop(selected_pod)
            st.toast(f"Injected CrashLoopBackOff on {selected_pod}")

    if st.button("Inject CPU / Memory Spike", use_container_width=True, disabled=not selected_pod):
        client.inject_resource_spike(selected_pod)
        st.toast(f"Injected resource pressure on {selected_pod}")

    st.divider()
    if st.button("Execute Healing Cycle", type="primary", use_container_width=True):
        engine.run_healing_cycle()
    if st.button("Force Refresh", use_container_width=True):
        st.rerun()

# Top NOC Header
st.markdown(
    f"""
    <div class="noc-header">
        <div>
            <div class="noc-title">KUBE-HEAL // AI Self-Healing Kubernetes Platform</div>
            <div class="noc-subtitle">Automated Anomaly Detection, Root-Cause Diagnosis &amp; Closed-Loop Recovery</div>
        </div>
        <div class="noc-badge">CONTEXT: {client.namespace}/{client.deployment} &nbsp;|&nbsp; {mode_text}</div>
    </div>
    """,
    unsafe_allow_html=True,
)


def render_live_dashboard() -> None:
    """Render live telemetry, ML anomaly detection, healing pipeline, and audit log."""
    if st.session_state.auto_heal:
        diagnoses = engine.run_healing_cycle()
    else:
        pods_snapshot = client.get_pods()
        diagnoses = detector.evaluate_cluster(pods_snapshot, client.desired_replicas)

    pods = client.get_pods()
    running_pods = [p for p in pods if p.phase == "Running" and p.ready]
    failed_pods = [p for p in pods if p.phase != "Running" or not p.ready]
    anomalies = [d for d in diagnoses if d.is_anomaly]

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

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Cluster Health",
        "HEALTHY" if not anomalies else "DEGRADED",
        delta="Nominal" if not anomalies else f"{len(anomalies)} alert(s)",
        delta_color="normal" if not anomalies else "inverse",
    )
    k2.metric("Ready Replicas", f"{len(running_pods)} / {client.desired_replicas}", delta="Desired state", delta_color="off")
    k3.metric("Unhealthy Pods", len(failed_pods), delta="0 active faults" if not failed_pods else "Fault detected", delta_color="off")
    k4.metric("ML Engine", "IsoForest", delta="Streaming" if st.session_state.live_stream else "Paused", delta_color="off")
    avg_mttr = round(sum(i.mttr_seconds for i in engine.incidents) / len(engine.incidents), 2) if engine.incidents else 0.0
    k5.metric("Avg MTTR", f"{avg_mttr}s", delta=f"{len(engine.incidents)} resolved", delta_color="off")

    tab_overview, tab_pipeline, tab_audit, tab_manifests = st.tabs(
        ["Cluster Overview", "Self-Healing Pipeline", "Incident Audit Log", "Manifests & Policy"]
    )

    with tab_overview:
        col_left, col_right = st.columns([1.15, 1.0])
        with col_left:
            st.markdown("#### Workload Pod Telemetry")
            if pods:
                pod_df = pd.DataFrame(
                    [
                        {
                            "Pod": p.name,
                            "Phase": p.phase,
                            "Readiness": "Ready" if p.ready else "NotReady",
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

                fig_bar = px.bar(
                    pod_df,
                    x="Pod",
                    y=["CPU (%)", "Memory (%)"],
                    barmode="group",
                    template="plotly_dark",
                    color_discrete_sequence=["#38BDF8", "#818CF8"],
                    height=260,
                    title="Per-Pod Resource Utilization",
                )
                fig_bar.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(17,24,39,0.6)",
                    margin=dict(l=10, r=10, t=38, b=10),
                    legend_title_text="",
                )
                st.plotly_chart(fig_bar, use_container_width=True)
            else:
                st.warning("No pods scheduled in target namespace.")

        with col_right:
            st.markdown("#### Live Telemetry & Anomaly Trend")
            hist_df = pd.DataFrame(st.session_state.telemetry_history)
            fig_trend = px.line(
                hist_df,
                x="Time",
                y=["Avg CPU (%)", "Avg Memory (%)", "Peak Anomaly (%)"],
                template="plotly_dark",
                color_discrete_sequence=["#38BDF8", "#818CF8", "#F59E0B"],
                height=310,
                title="Cluster Utilization vs. ML Anomaly Score",
            )
            fig_trend.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.6)",
                margin=dict(l=10, r=10, t=38, b=10),
                legend_title_text="",
            )
            st.plotly_chart(fig_trend, use_container_width=True)

            st.markdown("#### Active Diagnosis Summary")
            diag_df = pd.DataFrame(
                [
                    {
                        "Target": d.pod_name,
                        "Severity": d.severity.upper(),
                        "Score": d.anomaly_score,
                        "Classification": d.failure_class,
                        "Action": d.recommended_action,
                    }
                    for d in diagnoses
                ]
            )
            st.dataframe(diag_df, use_container_width=True, hide_index=True)

    with tab_pipeline:
        st.markdown("#### Closed-Loop Control Execution (`Monitor -> Detect -> Diagnose -> Recover -> Verify`)")
        for idx, step in enumerate(engine.last_loop_steps, start=1):
            status = step["status"]
            cls = "stage-card"
            if status in ("OK", "Verified"):
                cls += " stage-card-ok"
            elif status in ("Alert", "Pending"):
                cls += " stage-card-alert"
            elif status in ("Triggered", "Executed"):
                cls += " stage-card-crit"
            st.markdown(
                f"""
                <div class="{cls}">
                    <div class="stage-title">0{idx} // {step['stage']} &nbsp;&mdash;&nbsp; [{status.upper()}]</div>
                    <div class="stage-detail">{step['detail']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_audit:
        st.markdown("#### Automated Recovery Audit Log")
        if engine.incidents:
            inc_df = pd.DataFrame(
                [
                    {
                        "Timestamp": i.timestamp,
                        "Target": i.target,
                        "Failure Class": i.failure_class,
                        "Anomaly Score": i.anomaly_score,
                        "Remediation": i.action_taken,
                        "Verification": i.verification_status.upper(),
                        "MTTR (s)": i.mttr_seconds,
                    }
                    for i in engine.incidents
                ]
            )
            st.dataframe(inc_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Export Incident Log (CSV)",
                data=inc_df.to_csv(index=False),
                file_name="k8s_self_healing_incidents.csv",
                mime="text/csv",
            )
        else:
            st.info("No incidents recorded in this session. Use the Chaos Injection panel in the sidebar to simulate a failure.")

    with tab_manifests:
        st.markdown("#### Kubernetes Workload Manifests & Remediation Guardrails")
        m1, m2 = st.columns(2)
        with m1:
            dep_path = Path(__file__).parent / "k8s" / "deployment.yaml"
            st.caption("k8s/deployment.yaml")
            st.code(dep_path.read_text() if dep_path.exists() else "", language="yaml")
        with m2:
            st.caption("Allowlisted Remediation Policy (Least-Privilege RBAC)")
            st.code(
                "allowed_actions:\n"
                "  - Replace Pod (delete unhealthy pod -> Deployment controller recreates)\n"
                "  - Scale Up Deployment (bounded: max 6 replicas)\n"
                "  - Restart Pod (on persistent ML telemetry anomaly)\n"
                "forbidden_actions:\n"
                "  - Namespace deletion\n"
                "  - Cluster-wide RBAC modification\n"
                "  - Unbounded horizontal scaling",
                language="yaml",
            )


if st.session_state.live_stream:
    @st.fragment(run_every=2)
    def _live_fragment() -> None:
        render_live_dashboard()

    _live_fragment()
else:
    render_live_dashboard()
