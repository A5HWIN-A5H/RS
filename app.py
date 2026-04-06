"""
Streamlit frontend for the Shilling Attack Detection project.

Run with:
  streamlit run app.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from html import escape
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st
import yaml


ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
CONFIG_PATH = ROOT / "config.yaml"


st.set_page_config(
    page_title="Shilling Attack Detection Studio",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    """Apply a custom visual language to the Streamlit app."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

        :root {
            --bg: #f4efe6;
            --panel: rgba(255, 250, 241, 0.82);
            --panel-strong: rgba(255, 250, 241, 0.95);
            --ink: #152238;
            --muted: #546173;
            --accent: #cf5f2b;
            --accent-soft: #f2c7a1;
            --success: #1f7a5c;
            --shadow: 0 22px 70px rgba(21, 34, 56, 0.12);
            --radius: 22px;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(207, 95, 43, 0.18), transparent 28%),
                radial-gradient(circle at top right, rgba(31, 122, 92, 0.18), transparent 22%),
                linear-gradient(180deg, #f8f2ea 0%, #f0ebe3 55%, #ebe5dd 100%);
            color: var(--ink);
        }

        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2rem;
        }

        h1, h2, h3, h4 {
            font-family: "Space Grotesk", "Trebuchet MS", sans-serif !important;
            color: var(--ink);
            letter-spacing: -0.02em;
        }

        p, li, div, label, span {
            font-family: "IBM Plex Sans", "Segoe UI", sans-serif !important;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(15, 29, 43, 0.96), rgba(24, 42, 57, 0.94));
            border-right: 1px solid rgba(255,255,255,0.08);
        }

        [data-testid="stSidebar"] * {
            color: #f5efe6 !important;
        }

        .hero {
            padding: 2rem 2.2rem;
            border-radius: 30px;
            background:
                radial-gradient(circle at 12% 18%, rgba(255, 224, 198, 0.92), transparent 22%),
                radial-gradient(circle at 86% 20%, rgba(174, 220, 195, 0.75), transparent 24%),
                linear-gradient(135deg, rgba(255, 252, 247, 0.95), rgba(245, 236, 223, 0.92));
            border: 1px solid rgba(21, 34, 56, 0.08);
            box-shadow: var(--shadow);
            margin-bottom: 1.2rem;
            overflow: hidden;
        }

        .hero-title {
            font-size: 2.5rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
            line-height: 1.05;
        }

        .hero-sub {
            color: var(--muted);
            font-size: 1.02rem;
            max-width: 52rem;
        }

        .glass-card {
            padding: 1.1rem 1.15rem;
            border-radius: var(--radius);
            background: var(--panel);
            border: 1px solid rgba(21, 34, 56, 0.08);
            box-shadow: var(--shadow);
            backdrop-filter: blur(10px);
        }

        .metric-card {
            padding: 1rem 1.05rem;
            border-radius: 20px;
            background: linear-gradient(180deg, rgba(255,250,241,0.98), rgba(249,241,230,0.88));
            border: 1px solid rgba(21, 34, 56, 0.08);
            min-height: 132px;
            box-shadow: var(--shadow);
        }

        .metric-label {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--muted);
            margin-bottom: 0.45rem;
        }

        .metric-value {
            font-size: 2rem;
            font-weight: 700;
            color: var(--ink);
            line-height: 1.05;
        }

        .metric-note {
            color: var(--muted);
            font-size: 0.9rem;
            margin-top: 0.35rem;
        }

        .section-chip {
            display: inline-block;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            background: rgba(207, 95, 43, 0.12);
            color: #9c441d;
            font-size: 0.82rem;
            font-weight: 600;
            margin-bottom: 0.8rem;
        }

        .status-pill {
            display: inline-block;
            padding: 0.25rem 0.6rem;
            border-radius: 999px;
            background: rgba(31, 122, 92, 0.14);
            color: var(--success);
            font-weight: 600;
            font-size: 0.82rem;
        }

        div[data-testid="stButton"] > button {
            border-radius: 999px;
            border: 1px solid rgba(21, 34, 56, 0.08);
            background: linear-gradient(180deg, #cf5f2b, #b94f21);
            color: #fff7ef;
            font-weight: 600;
            box-shadow: 0 12px 28px rgba(185, 79, 33, 0.22);
            padding: 0.65rem 1rem;
        }

        div[data-testid="stButton"] > button:hover {
            border-color: rgba(21, 34, 56, 0.08);
            color: #fff7ef;
        }

        .log-box {
            background: #12202e;
            color: #eef4f8;
            border-radius: 20px;
            padding: 1rem;
            border: 1px solid rgba(255,255,255,0.08);
            font-family: "IBM Plex Sans", monospace !important;
            white-space: pre-wrap;
            min-height: 260px;
            max-height: 460px;
            overflow-y: auto;
        }

        .info-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.8rem;
        }

        .info-tile {
            border-radius: 18px;
            padding: 0.95rem;
            background: var(--panel-strong);
            border: 1px solid rgba(21, 34, 56, 0.08);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_config() -> Dict:
    """Load the base YAML configuration."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_temp_config(cfg: Dict) -> str:
    """Persist a temporary config file for command-line execution."""
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".yaml",
        prefix="shilling_ui_",
        delete=False,
        encoding="utf-8",
    ) as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
        return handle.name


def parse_metrics_report() -> Optional[Dict[str, str]]:
    """Extract key metadata and metrics from the text report."""
    report_path = OUTPUTS_DIR / "metrics_report.txt"
    if not report_path.exists():
        return None

    text = report_path.read_text(encoding="utf-8")
    patterns = {
        "model_type": r"Model type\s+:\s+([A-Z]+)",
        "attack_type": r"Attack type\s+:\s+([a-zA-Z_]+)",
        "fake_ratio": r"Fake ratio\s+:\s+([0-9]+%)",
        "accuracy": r"Accuracy\s+:\s+([0-9.]+)",
        "precision": r"Precision\s+:\s+([0-9.]+)",
        "recall": r"Recall\s+:\s+([0-9.]+)",
        "f1": r"F1-Score\s+:\s+([0-9.]+)",
        "auc": r"ROC-AUC\s+:\s+([0-9.]+)",
    }

    parsed: Dict[str, str] = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if match:
            parsed[key] = match.group(1)

    parsed["raw_report"] = text
    return parsed


def read_training_log() -> Optional[pd.DataFrame]:
    """Load epoch-wise training history if present."""
    csv_path = OUTPUTS_DIR / "training_log.csv"
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path)


def read_sweep_results() -> Optional[pd.DataFrame]:
    """Load sweep experiment results if present."""
    csv_path = OUTPUTS_DIR / "experiment_results.csv"
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path)


def artifact_updated_at(path: Path) -> str:
    """Format the modification timestamp of an artifact."""
    if not path.exists():
        return "Not available"
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


def render_metric_card(label: str, value: str, note: str) -> None:
    """Show a single custom metric card."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(metrics: Optional[Dict[str, str]]) -> None:
    """Render the hero section at the top of the app."""
    status = "Artifacts ready" if metrics else "Waiting for first run"
    subtitle = (
        "Configure attack simulations, launch the training pipeline, and inspect "
        "metrics, plots, and experiment sweeps from one polished control room."
    )
    st.markdown(
        f"""
        <div class="hero">
            <div class="section-chip">Graph Security Console</div>
            <div class="hero-title">Shilling Attack Detection Studio</div>
            <div class="hero-sub">{subtitle}</div>
            <div style="margin-top:1rem;"><span class="status-pill">{status}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_sidebar_config(base_cfg: Dict) -> Dict:
    """Create sidebar widgets and return the modified configuration."""
    cfg = yaml.safe_load(yaml.safe_dump(base_cfg))

    st.sidebar.markdown("## Experiment Controls")
    st.sidebar.caption("Tune the detector, launch runs, and inspect the latest artifacts.")

    cfg["dataset"]["name"] = st.sidebar.selectbox(
        "Dataset",
        ["ml-100k", "ml-1m"],
        index=0 if cfg["dataset"]["name"] == "ml-100k" else 1,
    )
    cfg["dataset"]["feedback_type"] = st.sidebar.selectbox(
        "Feedback mode",
        ["explicit", "implicit"],
        index=0 if cfg["dataset"]["feedback_type"] == "explicit" else 1,
    )
    cfg["dataset"]["min_user_ratings"] = st.sidebar.slider(
        "Minimum ratings per user",
        min_value=1,
        max_value=20,
        value=int(cfg["dataset"]["min_user_ratings"]),
    )

    st.sidebar.markdown("### Attack Simulation")
    cfg["attack"]["type"] = st.sidebar.selectbox(
        "Attack type",
        ["bandwagon", "average", "random"],
        index=["bandwagon", "average", "random"].index(cfg["attack"]["type"]),
    )
    cfg["attack"]["fake_ratio"] = st.sidebar.slider(
        "Fake-user ratio",
        min_value=0.01,
        max_value=0.40,
        value=float(cfg["attack"]["fake_ratio"]),
        step=0.01,
        format="%.2f",
    )
    cfg["attack"]["n_target_items"] = st.sidebar.slider(
        "Number of target items",
        min_value=1,
        max_value=20,
        value=int(cfg["attack"]["n_target_items"]),
    )
    cfg["attack"]["filler_ratio"] = st.sidebar.slider(
        "Filler ratio",
        min_value=0.01,
        max_value=0.20,
        value=float(cfg["attack"]["filler_ratio"]),
        step=0.01,
        format="%.2f",
    )

    st.sidebar.markdown("### Model Setup")
    cfg["model"]["type"] = st.sidebar.selectbox(
        "Model family",
        ["gcn", "sage", "gat"],
        index=["gcn", "sage", "gat"].index(cfg["model"]["type"]),
    )
    cfg["model"]["hidden_channels"] = st.sidebar.select_slider(
        "Hidden channels",
        options=[16, 32, 64, 96, 128, 160, 192],
        value=int(cfg["model"]["hidden_channels"]),
    )
    cfg["model"]["num_layers"] = st.sidebar.slider(
        "Number of layers",
        min_value=2,
        max_value=6,
        value=int(cfg["model"]["num_layers"]),
    )
    cfg["model"]["dropout"] = st.sidebar.slider(
        "Dropout",
        min_value=0.0,
        max_value=0.8,
        value=float(cfg["model"]["dropout"]),
        step=0.05,
    )

    st.sidebar.markdown("### Training")
    cfg["training"]["epochs"] = st.sidebar.slider(
        "Epochs",
        min_value=5,
        max_value=300,
        value=int(cfg["training"]["epochs"]),
        step=5,
    )
    cfg["training"]["lr"] = st.sidebar.select_slider(
        "Learning rate",
        options=[0.0005, 0.001, 0.002, 0.005, 0.01],
        value=float(cfg["training"]["lr"]),
    )
    cfg["training"]["weight_decay"] = st.sidebar.select_slider(
        "Weight decay",
        options=[0.0, 1e-5, 1e-4, 5e-4, 1e-3],
        value=float(cfg["training"]["weight_decay"]),
    )
    cfg["training"]["pos_weight"] = st.sidebar.slider(
        "Positive class weight",
        min_value=1.0,
        max_value=20.0,
        value=float(cfg["training"]["pos_weight"]),
        step=0.5,
    )
    cfg["training"]["random_seed"] = st.sidebar.number_input(
        "Random seed",
        min_value=1,
        max_value=9999,
        value=int(cfg["training"]["random_seed"]),
    )

    st.sidebar.markdown("### Visuals")
    cfg["visualization"]["embedding_method"] = st.sidebar.selectbox(
        "Embedding projection",
        ["tsne", "pca"],
        index=0 if cfg["visualization"]["embedding_method"] == "tsne" else 1,
    )
    cfg["visualization"]["dpi"] = st.sidebar.select_slider(
        "Plot DPI",
        options=[100, 120, 150, 180, 220],
        value=int(cfg["visualization"]["dpi"]),
    )

    return cfg


def run_command(mode: str, cfg: Dict) -> subprocess.CompletedProcess:
    """Execute the training pipeline with a temporary config file."""
    temp_config = save_temp_config(cfg)
    env = os.environ.copy()
    env["MPLCONFIGDIR"] = "/tmp/matplotlib"
    env["PYTHONUNBUFFERED"] = "1"

    command: List[str] = [sys.executable, "main.py", "--config", temp_config]
    if mode == "smoke":
        command.append("--smoke-test")
    elif mode == "sweep":
        command.append("--sweep")

    log_placeholder = st.empty()
    status_placeholder = st.empty()
    output_lines: List[str] = []

    try:
        with st.spinner("Pipeline running. This can take a little while for full experiments."):
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )

            assert process.stdout is not None
            for line in process.stdout:
                output_lines.append(line.rstrip())
                preview = escape("\n".join(output_lines[-120:]))
                status_placeholder.info(f"Running `{mode}` workflow...")
                log_placeholder.markdown(
                    f"<div class='log-box'>{preview}</div>",
                    unsafe_allow_html=True,
                )

            return_code = process.wait()
            stdout = "\n".join(output_lines)

            if return_code != 0:
                status_placeholder.error("Run failed. Review the pipeline log below.")
                return subprocess.CompletedProcess(command, return_code, stdout=stdout, stderr=None)

            status_placeholder.success("Run completed successfully.")
            return subprocess.CompletedProcess(command, return_code, stdout=stdout, stderr=None)
    finally:
        Path(temp_config).unlink(missing_ok=True)


def render_overview(metrics: Optional[Dict[str, str]]) -> None:
    """Render top-level KPI cards."""
    cols = st.columns(4)
    with cols[0]:
        render_metric_card(
            "Accuracy",
            metrics.get("accuracy", "--") if metrics else "--",
            "Overall user classification quality",
        )
    with cols[1]:
        render_metric_card(
            "Precision",
            metrics.get("precision", "--") if metrics else "--",
            "How many flagged users were truly fake",
        )
    with cols[2]:
        render_metric_card(
            "Recall",
            metrics.get("recall", "--") if metrics else "--",
            "Coverage of injected attackers",
        )
    with cols[3]:
        render_metric_card(
            "ROC-AUC",
            metrics.get("auc", "--") if metrics else "--",
            "Threshold-independent separability",
        )


def render_run_summary(metrics: Optional[Dict[str, str]]) -> None:
    """Show experiment metadata and artifact freshness."""
    st.markdown("<div class='section-chip'>Run Summary</div>", unsafe_allow_html=True)
    report_time = artifact_updated_at(OUTPUTS_DIR / "metrics_report.txt")
    checkpoint_time = artifact_updated_at(OUTPUTS_DIR / "checkpoints" / "best_model.pt")
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="info-grid">
                <div class="info-tile"><strong>Model</strong><br>{metrics.get("model_type", "--") if metrics else "--"}</div>
                <div class="info-tile"><strong>Attack</strong><br>{metrics.get("attack_type", "--") if metrics else "--"}</div>
                <div class="info-tile"><strong>Fake Ratio</strong><br>{metrics.get("fake_ratio", "--") if metrics else "--"}</div>
                <div class="info-tile"><strong>Metrics Report Updated</strong><br>{report_time}</div>
                <div class="info-tile"><strong>Checkpoint Updated</strong><br>{checkpoint_time}</div>
                <div class="info-tile"><strong>Outputs Folder</strong><br>{OUTPUTS_DIR}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_training_views() -> None:
    """Render training curves and tabular histories."""
    history = read_training_log()
    if history is None:
        st.info("Run the pipeline to generate training history and plots.")
        return

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("<div class='section-chip'>Training Dynamics</div>", unsafe_allow_html=True)
        chart_df = history[["epoch", "train_loss", "val_loss", "val_f1", "val_acc"]].set_index("epoch")
        st.line_chart(chart_df)

    with right:
        st.markdown("<div class='section-chip'>Recent Epochs</div>", unsafe_allow_html=True)
        st.dataframe(history.tail(12), use_container_width=True, hide_index=True)


def render_visual_gallery() -> None:
    """Render saved plots in an attractive multi-panel layout."""
    st.markdown("<div class='section-chip'>Visual Diagnostics</div>", unsafe_allow_html=True)
    plot_pairs = [
        ("Training Curves", PLOTS_DIR / "training_curves.png"),
        ("Embedding Map", PLOTS_DIR / "embeddings.png"),
        ("User Distributions", PLOTS_DIR / "user_distributions.png"),
        ("Confusion Matrix", PLOTS_DIR / "confusion_matrix.png"),
        ("ROC Curve", PLOTS_DIR / "roc_curve.png"),
        ("Sweep Comparison", PLOTS_DIR / "experiment_comparison.png"),
    ]

    cols = st.columns(2)
    for idx, (title, path) in enumerate(plot_pairs):
        with cols[idx % 2]:
            if path.exists():
                st.markdown(f"#### {title}")
                st.image(str(path), use_container_width=True)
            else:
                st.markdown(f"#### {title}")
                st.info("Artifact not available for the current run.")


def render_reports() -> None:
    """Render the metrics report and sweep comparison table."""
    metrics = parse_metrics_report()
    sweep_df = read_sweep_results()
    left, right = st.columns([1.1, 0.9])

    with left:
        st.markdown("<div class='section-chip'>Metrics Report</div>", unsafe_allow_html=True)
        if metrics:
            st.code(metrics["raw_report"], language="text")
        else:
            st.info("Metrics report will appear here after the first successful run.")

    with right:
        st.markdown("<div class='section-chip'>Sweep Results</div>", unsafe_allow_html=True)
        if sweep_df is not None:
            st.dataframe(sweep_df, use_container_width=True, hide_index=True)
        else:
            st.info("Run the sweep workflow to populate attack-intensity comparison results.")


def render_sidebar_actions(cfg: Dict) -> None:
    """Render action buttons and execute runs when triggered."""
    st.sidebar.markdown("### Launch")
    smoke = st.sidebar.button("Run Smoke Test", use_container_width=True)
    full = st.sidebar.button("Train Full Pipeline", use_container_width=True)
    sweep = st.sidebar.button("Run Sweep Study", use_container_width=True)

    if smoke:
        result = run_command("smoke", cfg)
        st.session_state["last_command_output"] = result.stdout
        st.session_state["last_run_status"] = result.returncode == 0
    elif full:
        result = run_command("full", cfg)
        st.session_state["last_command_output"] = result.stdout
        st.session_state["last_run_status"] = result.returncode == 0
    elif sweep:
        result = run_command("sweep", cfg)
        st.session_state["last_command_output"] = result.stdout
        st.session_state["last_run_status"] = result.returncode == 0


def render_footer_log() -> None:
    """Show the last captured command output and run log tail."""
    st.markdown("<div class='section-chip'>Execution Console</div>", unsafe_allow_html=True)
    last_output = st.session_state.get("last_command_output", "").strip()
    run_log_path = OUTPUTS_DIR / "run.log"
    log_text = ""

    if last_output:
        log_text = last_output
    elif run_log_path.exists():
        log_text = run_log_path.read_text(encoding="utf-8")[-12000:]

    if log_text:
        st.code(log_text, language="text")
    else:
        st.info("No pipeline logs yet. Launch a workflow from the sidebar.")


def main() -> None:
    inject_styles()
    base_cfg = load_config()
    cfg = build_sidebar_config(base_cfg)
    render_sidebar_actions(cfg)

    metrics = parse_metrics_report()
    render_hero(metrics)
    render_overview(metrics)

    primary, secondary = st.columns([1.45, 1])
    with primary:
        render_training_views()
    with secondary:
        render_run_summary(metrics)

    st.markdown("")
    tabs = st.tabs(["Plots", "Reports", "Configuration"])

    with tabs[0]:
        render_visual_gallery()

    with tabs[1]:
        render_reports()

    with tabs[2]:
        st.markdown("<div class='section-chip'>Current UI Configuration</div>", unsafe_allow_html=True)
        st.json(cfg, expanded=2)

    st.markdown("")
    render_footer_log()


if __name__ == "__main__":
    main()
