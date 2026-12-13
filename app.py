"""
Water Quality Prediction and Analysis — Interactive Streamlit Dashboard
Title: Water Quality Prediction and Analysis (Water Quality Screening & Diagnostic Studio)
Author: Hajrah Saleha Kazi
Programme: VOIS For Tech_AICTE November Batch_AI/ML Internship_Project_2026-27 (Edunet Foundation / VOIS)
AICTE Student ID: [AICTE Student ID]
Registered Email: [Registered Internship Email]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (  # noqa: E402
    DATA_PATH,
    FEATURE_COLS,
    FEATURE_SPECS,
    METRICS_PATH,
    MODEL_DISPLAY_INFO,
    MODELS_DIR,
    PROJECT_METADATA,
    SAMPLE_PRESETS,
    TARGET_COL,
)

# ---------------------------------------------------------------------------
# Page Configuration & Custom Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{PROJECT_METADATA['project_title']} | Screening Studio",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #0F4C5C 55%, #0369A1 100%);
        color: #F8FAFC;
        padding: 1.5rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #E0F2FE;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0.1rem 0 0.25rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #BAE6FD;
        margin: 0;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #0369A1;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .kpi-card.teal { border-top-color: #0F766E; }
    .kpi-card.amber { border-top-color: #D95F02; }
    .kpi-card.slate { border-top-color: #475569; }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
    }
    .kpi-note {
        font-size: 0.80rem;
        color: #475569;
        margin-top: 0.25rem;
    }
    .callout-box {
        background: #F8FAFC;
        border-left: 4px solid #0369A1;
        border-radius: 0 10px 10px 0;
        padding: 0.95rem 1.15rem;
        margin: 0.6rem 0 1rem 0;
        color: #1E293B;
    }
    .callout-warn {
        background: #FFF7ED;
        border-left: 4px solid #D95F02;
        border-radius: 0 10px 10px 0;
        padding: 0.95rem 1.15rem;
        margin: 0.6rem 0 1rem 0;
        color: #7C2D12;
    }
    .callout-pass {
        background: #F0FDFA;
        border-left: 4px solid #0F766E;
        border-radius: 0 10px 10px 0;
        padding: 0.95rem 1.15rem;
        margin: 0.6rem 0 1rem 0;
        color: #134E4A;
    }
    .footer-box {
        margin-top: 2rem;
        padding: 1rem 1.2rem;
        border-top: 1px solid #E2E8F0;
        color: #475569;
        font-size: 0.84rem;
        text-align: center;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Data & Artifact Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at '{path}'.")
    df = pd.read_csv(path)
    missing = set(FEATURE_COLS + [TARGET_COL]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")
    return df


@st.cache_data(show_spinner=False)
def load_metrics(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Metrics file not found at '{path}'. Run `python src/train_and_evaluate.py` first."
        )
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_resource(show_spinner=False)
def load_models(models_dir: Path, model_keys: tuple[str, ...]) -> dict[str, Any]:
    loaded: dict[str, Any] = {}
    for key in model_keys:
        artifact = models_dir / f"{key}.joblib"
        if not artifact.exists():
            raise FileNotFoundError(
                f"Model artifact '{artifact}' not found. Run `python src/train_and_evaluate.py` first."
            )
        loaded[key] = joblib.load(artifact)
    return loaded


def render_kpi_card(label: str, value: str, note: str, tone: str = "") -> str:
    cls = f"kpi-card {tone}".strip()
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-note">{note}</div>'
        f"</div>"
    )


def ensure_artifacts_ready() -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load dataset, metrics, and models, offering clear recovery if artifacts are missing."""
    try:
        df = load_dataset(DATA_PATH)
    except Exception as exc:
        st.error(f"Dataset Load Error: {exc}")
        st.stop()

    if not METRICS_PATH.exists() or any(
        not (MODELS_DIR / f"{k}.joblib").exists() for k in MODEL_DISPLAY_INFO
    ):
        st.warning(
            "Pre-trained artifacts were not found in `models/`. Generating leak-free models now..."
        )
        from src.train_and_evaluate import train_and_evaluate

        with st.spinner("Training pipelines and exporting metrics..."):
            train_and_evaluate()

    try:
        metrics = load_metrics(METRICS_PATH)
        models = load_models(MODELS_DIR, tuple(metrics["models"].keys()))
    except Exception as exc:
        st.error(f"Artifact Load Error: {exc}")
        st.stop()

    return df, metrics, models


df, metrics, models = ensure_artifacts_ready()
audit = metrics["dataset_audit"]
split_cfg = metrics["split_config"]
train_medians: dict[str, float] = split_cfg["train_medians_for_imputation"]

# ---------------------------------------------------------------------------
# Sidebar — Internship Metadata & Global Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"### 💧 {PROJECT_METADATA['project_title']}")
    st.caption(PROJECT_METADATA["studio_subtitle"])
    st.divider()

    st.markdown("**Project & Internship Metadata**")
    st.markdown(
        f"""
        - **Author:** {PROJECT_METADATA['author']}
        - **Programme:** {PROJECT_METADATA['programme']}
        - **Partner:** {PROJECT_METADATA['organization']}
        - **AICTE Student ID:** `{PROJECT_METADATA['aicte_student_id']}`
        - **Registered Email:** `{PROJECT_METADATA['registered_email']}`
        """
    )
    st.divider()

    st.markdown("**Pipeline Guarantees**")
    st.success(
        "Zero Data Leakage: Stratified 80/20 split performed BEFORE median imputation & scaling."
    )
    st.info(
        "Screening Context Only: Predictions support early analytical triage and do NOT replace certified lab water testing."
    )

# ---------------------------------------------------------------------------
# Top Hero Banner
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-badge">{PROJECT_METADATA['programme']} • {PROJECT_METADATA['organization']}</div>
        <div class="hero-title">{PROJECT_METADATA['project_title']}</div>
        <p class="hero-subtitle">
            {PROJECT_METADATA['studio_subtitle']} — Leak-free ML screening, imbalance diagnostics, parameter health explorer, and interactive sample simulation by <strong>{PROJECT_METADATA['author']}</strong>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_eda, tab_arena, tab_sim, tab_limits = st.tabs(
    [
        "1. Overview & Imbalance Lab",
        "2. EDA & Parameter Explorer",
        "3. Leak-Free ML Arena",
        "4. Sample Simulator & Batch CSV",
        "5. Limitations & Lab Disclaimer",
    ]
)

# ===========================================================================
# TAB 1: Executive Overview & Class Imbalance Lab
# ===========================================================================
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            render_kpi_card(
                "Total Water Samples",
                f"{audit['total_rows']:,}",
                f"{audit['total_features']} physicochemical features • {audit['duplicate_rows']} duplicates",
                "teal",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            render_kpi_card(
                "Potable Share (Class 1)",
                f"{audit['class_proportions']['1']:.2f}%",
                f"{audit['class_counts']['1']:,} potable vs {audit['class_counts']['0']:,} non-potable",
                "",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            render_kpi_card(
                "Rows With Missing Data",
                f"{audit['rows_with_missing']:,}",
                f"{audit['rows_with_missing']/audit['total_rows']*100:.1f}% incomplete across 3 sensors",
                "amber",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        best_core = metrics["models"][metrics["best_core_model_key"]]
        st.markdown(
            render_kpi_card(
                "Best Core ROC-AUC",
                f"{best_core['test_metrics']['roc_auc']:.3f}",
                f"{best_core['display_name']} (F1 = {best_core['test_metrics']['f1_score']:.3f})",
                "slate",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("")
    col_left, col_right = st.columns([1.05, 1.0])

    with col_left:
        st.subheader("Target Class Balance (Potability)")
        class_df = pd.DataFrame(
            {
                "Class": ["Non-Potable (0)", "Potable (1)"],
                "Samples": [audit["class_counts"]["0"], audit["class_counts"]["1"]],
                "Share (%)": [audit["class_proportions"]["0"], audit["class_proportions"]["1"]],
            }
        )
        fig_cls = px.bar(
            class_df,
            x="Class",
            y="Samples",
            color="Class",
            text=class_df.apply(lambda r: f"{r['Samples']:,} ({r['Share (%)']:.1f}%)", axis=1),
            color_discrete_map={"Non-Potable (0)": "#D95F02", "Potable (1)": "#0F766E"},
        )
        fig_cls.update_traces(textposition="outside")
        fig_cls.update_layout(
            showlegend=False,
            yaxis_range=[0, max(class_df["Samples"]) * 1.18],
            height=360,
            margin=dict(t=20, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_cls, width="stretch")

    with col_right:
        st.subheader("Missing-Value Sensor Audit")
        miss_df = pd.DataFrame(
            {
                "Parameter": list(audit["missing_by_column"].keys()),
                "Missing Count": list(audit["missing_by_column"].values()),
                "Missing (%)": list(audit["missing_pct_by_column"].values()),
            }
        ).sort_values("Missing Count", ascending=True)
        fig_miss = px.bar(
            miss_df,
            x="Missing Count",
            y="Parameter",
            orientation="h",
            text=miss_df.apply(
                lambda r: f"{int(r['Missing Count'])} ({r['Missing (%)']:.2f}%)"
                if r["Missing Count"] > 0
                else "0 (Complete)",
                axis=1,
            ),
            color="Missing Count",
            color_continuous_scale=["#CBD5E1", "#0369A1", "#D95F02"],
        )
        fig_miss.update_traces(textposition="outside")
        fig_miss.update_layout(
            coloraxis_showscale=False,
            xaxis_range=[0, max(miss_df["Missing Count"]) * 1.28],
            height=360,
            margin=dict(t=20, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_miss, width="stretch")

    st.subheader("Class Imbalance Lab: Why Accuracy Alone Fails")
    uw = metrics["baseline_unweighted_lr"]
    bal_lr = metrics["models"]["logistic_regression"]["test_metrics"]
    rf_m = metrics["models"]["random_forest"]["test_metrics"]

    st.markdown(
        f"""
        <div class="callout-warn">
            <strong>Empirical Majority-Class Trap Observed in This Dataset:</strong><br>
            Because <strong>{audit['class_proportions']['0']:.2f}%</strong> of samples are Non-Potable (<code>0</code>), an unweighted
            Logistic Regression achieves <strong>{uw['accuracy']*100:.2f}% Accuracy</strong> simply by predicting <strong>Non-Potable for 100% of test samples</strong>
            (True Positives = 0, Recall = <strong>{uw['recall']:.2f}</strong>, F1-score = <strong>{uw['f1_score']:.2f}</strong>).
            In water screening, missing truly potable sources or falsely clearing contaminated water carries asymmetric risk—so we track
            <strong>Precision, Recall, F1-score, Confusion Matrices, and ROC-AUC</strong> alongside Accuracy.
        </div>
        """,
        unsafe_allow_html=True,
    )

    trap_df = pd.DataFrame(
        [
            {
                "Model Configuration": "Unweighted Logistic Regression (Trap)",
                "Accuracy": uw["accuracy"],
                "Precision": uw["precision"],
                "Recall": uw["recall"],
                "F1-Score": uw["f1_score"],
                "ROC-AUC": uw["roc_auc"],
                "Behavior": "Predicts 0 for all 656 test rows",
            },
            {
                "Model Configuration": "Balanced Logistic Regression (class_weight='balanced')",
                "Accuracy": bal_lr["accuracy"],
                "Precision": bal_lr["precision"],
                "Recall": bal_lr["recall"],
                "F1-Score": bal_lr["f1_score"],
                "ROC-AUC": bal_lr["roc_auc"],
                "Behavior": "Recovers 53.1% of potable samples",
            },
            {
                "Model Configuration": "Balanced Random Forest (Core Ensemble)",
                "Accuracy": rf_m["accuracy"],
                "Precision": rf_m["precision"],
                "Recall": rf_m["recall"],
                "F1-Score": rf_m["f1_score"],
                "ROC-AUC": rf_m["roc_auc"],
                "Behavior": "Best core discrimination across non-linear boundaries",
            },
        ]
    )
    st.dataframe(
        trap_df.style.format(
            {
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-Score": "{:.4f}",
                "ROC-AUC": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

# ===========================================================================
# TAB 2: Exploratory Data Analysis & Parameter Health Explorer
# ===========================================================================
with tab_eda:
    st.subheader("Interactive Parameter Health Explorer")
    ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.0, 1.0])
    with ctrl1:
        selected_feat = st.selectbox(
            "Select Water Quality Parameter",
            options=FEATURE_COLS,
            format_func=lambda f: f"{FEATURE_SPECS[f]['label']} ({f})",
        )
    with ctrl2:
        plot_kind = st.radio(
            "Distribution View",
            options=["Histogram + Box", "Violin Split"],
            horizontal=True,
        )
    with ctrl3:
        show_ref = st.checkbox("Overlay General Reference Range", value=True)

    spec = FEATURE_SPECS[selected_feat]
    feat_df = df[[selected_feat, TARGET_COL]].dropna().copy()
    feat_df["Potability Label"] = feat_df[TARGET_COL].map({0: "Non-Potable (0)", 1: "Potable (1)"})

    st.markdown(
        f"""
        <div class="callout-box">
            <strong>{spec['label']} (<code>{selected_feat}</code>)</strong> — {spec['description']}<br>
            <strong>Unit:</strong> {spec['unit']} &nbsp;|&nbsp;
            <strong>Informational Reference Context:</strong> {spec['ref_label']}
            <em>(general drinking-water guidance for context only; not a laboratory pass/fail standard).</em>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if plot_kind == "Histogram + Box":
        fig_dist = px.histogram(
            feat_df,
            x=selected_feat,
            color="Potability Label",
            marginal="box",
            barmode="overlay",
            opacity=0.62,
            nbins=45,
            color_discrete_map={"Non-Potable (0)": "#D95F02", "Potable (1)": "#0F766E"},
            title=f"{spec['label']} Distribution Split by Potability",
        )
    else:
        fig_dist = px.violin(
            feat_df,
            x="Potability Label",
            y=selected_feat,
            color="Potability Label",
            box=True,
            points=False,
            color_discrete_map={"Non-Potable (0)": "#D95F02", "Potable (1)": "#0F766E"},
            title=f"{spec['label']} Violin Comparison Split by Potability",
        )

    if show_ref and plot_kind == "Histogram + Box":
        fig_dist.add_vrect(
            x0=spec["ref_min"],
            x1=spec["ref_max"],
            fillcolor="#0EA5E9",
            opacity=0.14,
            line_width=1.5,
            line_dash="dot",
            line_color="#0369A1",
            annotation_text="Reference Band",
            annotation_position="top left",
        )
    elif show_ref and plot_kind == "Violin Split":
        fig_dist.add_hrect(
            y0=spec["ref_min"],
            y1=spec["ref_max"],
            fillcolor="#0EA5E9",
            opacity=0.14,
            line_width=1.5,
            line_dash="dot",
            line_color="#0369A1",
            annotation_text="Reference Band",
            annotation_position="top left",
        )

    fig_dist.update_layout(height=440, margin=dict(t=45, b=25, l=25, r=25))
    st.plotly_chart(fig_dist, width="stretch")

    # Summary stats table split by Potability
    in_ref = feat_df[selected_feat].between(spec["ref_min"], spec["ref_max"]).mean() * 100
    stats_rows = []
    for val, label in [(0, "Non-Potable (0)"), (1, "Potable (1)")]:
        sub = feat_df.loc[feat_df[TARGET_COL] == val, selected_feat]
        stats_rows.append(
            {
                "Group": label,
                "Valid Count": len(sub),
                "Mean": sub.mean(),
                "Median": sub.median(),
                "Std Dev": sub.std(),
                "IQR (25%–75%)": f"{sub.quantile(0.25):.2f} – {sub.quantile(0.75):.2f}",
                "Within Reference (%)": sub.between(spec["ref_min"], spec["ref_max"]).mean() * 100,
            }
        )
    st.caption(
        f"Overall share of observed `{selected_feat}` readings within general reference band ({spec['ref_min']}–{spec['ref_max']} {spec['unit']}): **{in_ref:.1f}%**"
    )
    st.dataframe(
        pd.DataFrame(stats_rows).style.format(
            {"Mean": "{:.2f}", "Median": "{:.2f}", "Std Dev": "{:.2f}", "Within Reference (%)": "{:.1f}%"}
        ),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.subheader("Correlation Heatmap Across All Parameters")
    corr_matrix = df[FEATURE_COLS + [TARGET_COL]].corr(numeric_only=True).round(3)
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-0.35,
        zmax=0.35,
        aspect="auto",
        title="Pearson Correlation Matrix (Notice Near-Zero Linear Relationships With Potability)",
    )
    fig_corr.update_layout(height=520, margin=dict(t=50, b=20, l=20, r=20))
    st.plotly_chart(fig_corr, width="stretch")

# ===========================================================================
# TAB 3: Leak-Free ML Pipeline & Model Arena
# ===========================================================================
with tab_arena:
    st.subheader("Leak-Free Pipeline Architecture")
    st.markdown(
        """
        <div class="callout-pass">
            <strong>Zero-Leakage Protocol:</strong>
            <code>water_potability.csv (3,276)</code> &rarr; <strong>Stratified 80/20 Split</strong>
            (<code>2,620 Train</code> / <code>656 Test</code>) &rarr;
            <code>SimpleImputer(strategy="median")</code> fit on Train only &rarr;
            <code>StandardScaler()</code> (for Logistic Regression) &rarr;
            <strong>Class-Balanced Classifier</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Model benchmark table
    bench_rows = []
    for key, info in metrics["models"].items():
        tm = info["test_metrics"]
        cvm = info["cv_5fold_train_mean"]
        bench_rows.append(
            {
                "Key": key,
                "Model": info["display_name"],
                "Role": info["tier"],
                "Accuracy": tm["accuracy"],
                "Precision": tm["precision"],
                "Recall": tm["recall"],
                "F1-Score": tm["f1_score"],
                "ROC-AUC": tm["roc_auc"],
                "5-Fold CV F1 (Train)": cvm["f1_score"],
                "5-Fold CV AUC (Train)": cvm["roc_auc"],
            }
        )
    bench_df = pd.DataFrame(bench_rows)

    st.subheader("Model Benchmark Comparison (Hold-Out Test Set)")
    st.dataframe(
        bench_df.drop(columns=["Key"]).style.format(
            {
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-Score": "{:.4f}",
                "ROC-AUC": "{:.4f}",
                "5-Fold CV F1 (Train)": "{:.4f}",
                "5-Fold CV AUC (Train)": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    melt_bench = bench_df.melt(
        id_vars=["Model", "Role"],
        value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig_bench = px.bar(
        melt_bench,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        text_auto=".2f",
        color_discrete_sequence=["#0F172A", "#0369A1", "#0EA5E9", "#0F766E", "#D95F02"],
        title="Side-by-Side Test Metrics Across Core & Bonus Models",
    )
    fig_bench.update_layout(yaxis_range=[0, 0.85], height=400)
    st.plotly_chart(fig_bench, width="stretch")

    st.divider()
    st.subheader("Interactive Decision Threshold Explorer & Confusion Matrix")
    a_col1, a_col2 = st.columns([1.0, 1.4])
    with a_col1:
        arena_model_key = st.selectbox(
            "Inspect Model",
            options=list(metrics["models"].keys()),
            index=list(metrics["models"].keys()).index("random_forest"),
            format_func=lambda k: f"{metrics['models'][k]['display_name']} ({metrics['models'][k]['tier']})",
        )
    with a_col2:
        sweep_data = metrics["models"][arena_model_key]["threshold_sweep"]
        thresholds = [row["threshold"] for row in sweep_data]
        selected_thresh = st.select_slider(
            "Decision Probability Threshold (Default = 0.50)",
            options=thresholds,
            value=0.50,
            help="Lower threshold increases Recall (catches more potable samples) at the cost of more False Positives.",
        )

    active_row = next(r for r in sweep_data if r["threshold"] == selected_thresh)
    cm_mat = np.array([[active_row["tn"], active_row["fp"]], [active_row["fn"], active_row["tp"]]])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{active_row['accuracy']:.3f}")
    m2.metric("Precision", f"{active_row['precision']:.3f}")
    m3.metric("Recall", f"{active_row['recall']:.3f}")
    m4.metric("F1-Score", f"{active_row['f1_score']:.3f}")

    cm_col, sweep_col = st.columns([1.0, 1.35])
    with cm_col:
        fig_cm = px.imshow(
            cm_mat,
            text_auto=True,
            color_continuous_scale="Teal",
            x=["Pred Non-Potable (0)", "Pred Potable (1)"],
            y=["Actual Non-Potable (0)", "Actual Potable (1)"],
            title=f"Confusion Matrix @ Threshold {selected_thresh:.2f}",
        )
        fig_cm.update_layout(coloraxis_showscale=False, height=360)
        st.plotly_chart(fig_cm, width="stretch")
        st.caption(
            f"False Positives (unsafe predicted potable): **{active_row['fp']}** | "
            f"False Negatives (potable flagged unsafe): **{active_row['fn']}**"
        )

    with sweep_col:
        sweep_df = pd.DataFrame(sweep_data)
        fig_sweep = go.Figure()
        for col_name, label, color in [
            ("precision", "Precision", "#0369A1"),
            ("recall", "Recall", "#D95F02"),
            ("f1_score", "F1-Score", "#0F766E"),
            ("accuracy", "Accuracy", "#64748B"),
        ]:
            fig_sweep.add_trace(
                go.Scatter(
                    x=sweep_df["threshold"],
                    y=sweep_df[col_name],
                    mode="lines+markers",
                    name=label,
                    line=dict(width=2.5, color=color),
                )
            )
        fig_sweep.add_vline(x=selected_thresh, line_dash="dash", line_color="#0F172A")
        fig_sweep.update_layout(
            title=f"Threshold Trade-Off Curve — {metrics['models'][arena_model_key]['display_name']}",
            xaxis_title="Decision Threshold",
            yaxis_title="Score",
            yaxis_range=[0, 1.0],
            height=360,
        )
        st.plotly_chart(fig_sweep, width="stretch")

    st.divider()
    st.subheader("ROC Curves & Feature Importance Diagnostics")
    roc_col, imp_col = st.columns([1.0, 1.15])

    with roc_col:
        fig_roc = go.Figure()
        roc_colors = ["#64748B", "#D95F02", "#0F766E", "#0369A1"]
        for (key, info), col in zip(metrics["models"].items(), roc_colors):
            fig_roc.add_trace(
                go.Scatter(
                    x=info["roc_curve"]["fpr"],
                    y=info["roc_curve"]["tpr"],
                    mode="lines",
                    name=f"{info['display_name']} (AUC={info['test_metrics']['roc_auc']:.3f})",
                    line=dict(width=2.4, color=col),
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline (0.500)",
                line=dict(dash="dash", color="#94A3B8"),
            )
        )
        fig_roc.update_layout(
            title="ROC Curves Across All Models",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate (Recall)",
            height=420,
        )
        st.plotly_chart(fig_roc, width="stretch")

    with imp_col:
        imp_model_info = metrics["models"][arena_model_key]
        perm_scores = imp_model_info["permutation_importance_auc"]
        native_scores = imp_model_info["native_importance"]

        imp_rows = []
        for feat in FEATURE_COLS:
            imp_rows.append(
                {
                    "Parameter": feat,
                    "Permutation AUC Drop": perm_scores[feat]["mean"],
                    "Native Importance": native_scores.get(feat, 0.0),
                }
            )
        imp_df = pd.DataFrame(imp_rows).sort_values("Permutation AUC Drop", ascending=True)
        fig_imp = px.bar(
            imp_df,
            x="Permutation AUC Drop",
            y="Parameter",
            orientation="h",
            color="Permutation AUC Drop",
            color_continuous_scale=["#CBD5E1", "#0369A1", "#0F766E"],
            title=f"Test Permutation Importance (ROC-AUC) — {imp_model_info['display_name']}",
        )
        fig_imp.update_layout(coloraxis_showscale=False, height=420)
        st.plotly_chart(fig_imp, width="stretch")

# ===========================================================================
# TAB 4: Interactive Water Sample Simulator & Batch CSV Scorer
# ===========================================================================
with tab_sim:
    sim_mode = st.radio(
        "Diagnostic Mode",
        options=["Single Water Sample Simulator", "Batch CSV Screening Scorer"],
        horizontal=True,
    )

    if sim_mode == "Single Water Sample Simulator":
        top_s1, top_s2, top_s3 = st.columns([1.2, 1.1, 0.9])
        with top_s1:
            preset_name = st.selectbox("Load Sample Preset Profile", options=list(SAMPLE_PRESETS.keys()))
        with top_s2:
            sim_model_key = st.selectbox(
                "Scoring Model",
                options=list(metrics["models"].keys()),
                index=list(metrics["models"].keys()).index("random_forest"),
                format_func=lambda k: metrics["models"][k]["display_name"],
            )
        with top_s3:
            sim_threshold = st.slider(
                "Screening Threshold",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.05,
            )

        preset_info = SAMPLE_PRESETS[preset_name]
        st.caption(f"**Preset Note:** {preset_info['description']}")

        st.markdown("#### Adjust Physicochemical Readings (or Simulate Missing Sensor Dropouts)")
        input_values: dict[str, float | None] = {}
        cols_grid = st.columns(3)
        for idx, feat in enumerate(FEATURE_COLS):
            spec = FEATURE_SPECS[feat]
            preset_val = preset_info["values"][feat]
            with cols_grid[idx % 3]:
                is_missing = st.checkbox(
                    f"Missing `{feat}` (NaN)",
                    value=(preset_val is None),
                    key=f"miss_{preset_name}_{feat}",
                )
                default_num = float(train_medians[feat]) if preset_val is None else float(preset_val)
                slider_val = st.slider(
                    f"{spec['label']} ({spec['unit']})",
                    min_value=float(spec["slider_min"]),
                    max_value=float(spec["slider_max"]),
                    value=float(np.clip(default_num, spec["slider_min"], spec["slider_max"])),
                    step=float(spec["step"]),
                    disabled=is_missing,
                    key=f"slider_{preset_name}_{feat}",
                )
                input_values[feat] = np.nan if is_missing else slider_val

        sample_row = pd.DataFrame([input_values])[FEATURE_COLS]
        chosen_pipe = models[sim_model_key]
        prob_potable = float(chosen_pipe.predict_proba(sample_row)[0, 1])
        pred_label = int(prob_potable >= sim_threshold)

        st.divider()
        res_l, res_r = st.columns([1.0, 1.35])
        with res_l:
            if pred_label == 1:
                st.markdown(
                    f"""
                    <div class="callout-pass">
                        <h3 style="margin:0 0 0.3rem 0;">Screening Result: POTABLE (1)</h3>
                        <p style="margin:0;">
                            Predicted probability: <strong>{prob_potable*100:.1f}%</strong>
                            (threshold {sim_threshold:.2f}, model: {metrics['models'][sim_model_key]['display_name']}).<br>
                            <strong>Next Step:</strong> Proceed to standard disinfection checks & certified microbiological verification before human consumption.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="callout-warn">
                        <h3 style="margin:0 0 0.3rem 0;">Screening Result: NON-POTABLE FLAG (0)</h3>
                        <p style="margin:0;">
                            Predicted potable probability: <strong>{prob_potable*100:.1f}%</strong>
                            (below threshold {sim_threshold:.2f}, model: {metrics['models'][sim_model_key]['display_name']}).<br>
                            <strong>Next Step:</strong> Flag for laboratory re-testing, filtration/treatment review, and source inspection.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob_potable * 100,
                    number={"suffix": "%"},
                    title={"text": "Potability Probability Score"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#0F766E" if pred_label == 1 else "#D95F02"},
                        "threshold": {
                            "line": {"color": "#0F172A", "width": 3},
                            "thickness": 0.8,
                            "value": sim_threshold * 100,
                        },
                        "steps": [
                            {"range": [0, 40], "color": "#FEE2E2"},
                            {"range": [40, 60], "color": "#FEF3C7"},
                            {"range": [60, 100], "color": "#CCFBF1"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(height=270, margin=dict(t=45, b=10, l=20, r=20))
            st.plotly_chart(fig_gauge, width="stretch")

        with res_r:
            st.markdown("#### Per-Feature Diagnostic & Imputation Breakdown")
            diag_rows = []
            for feat in FEATURE_COLS:
                spec = FEATURE_SPECS[feat]
                raw_v = input_values[feat]
                was_missing = pd.isna(raw_v)
                effective_v = train_medians[feat] if was_missing else float(raw_v)
                med = train_medians[feat]
                pct_diff = ((effective_v - med) / med) * 100 if med != 0 else 0.0
                within_ref = spec["ref_min"] <= effective_v <= spec["ref_max"]
                diag_rows.append(
                    {
                        "Parameter": feat,
                        "Input Status": f"Imputed ({med:.2f})" if was_missing else f"{effective_v:.2f}",
                        "Train Median": f"{med:.2f}",
                        "vs Median": f"{pct_diff:+.1f}%",
                        "Reference Context": f"{spec['ref_min']}–{spec['ref_max']}",
                        "Context Check": "Within range" if within_ref else "Outside ref context",
                    }
                )
            st.dataframe(pd.DataFrame(diag_rows), width="stretch", hide_index=True)

    else:
        st.markdown("#### Batch CSV Screening Scorer")
        st.write(
            "Upload any CSV containing the 9 water quality columns (`ph`, `Hardness`, `Solids`, `Chloramines`, "
            "`Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`). Missing values (`NaN`) "
            "are handled automatically using the training-fold median imputer inside the saved pipeline."
        )

        b_c1, b_c2, b_c3 = st.columns([1.1, 1.0, 1.0])
        with b_c1:
            batch_model_key = st.selectbox(
                "Batch Model",
                options=list(metrics["models"].keys()),
                index=list(metrics["models"].keys()).index("random_forest"),
                format_func=lambda k: metrics["models"][k]["display_name"],
            )
        with b_c2:
            batch_thresh = st.slider(
                "Batch Threshold",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.05,
                key="batch_thresh",
            )
        with b_c3:
            sample_template_df = df[FEATURE_COLS].head(15)
            st.download_button(
                "Download Sample Input CSV (15 rows)",
                data=sample_template_df.to_csv(index=False).encode("utf-8"),
                file_name="sample_water_batch.csv",
                mime="text/csv",
            )

        uploaded = st.file_uploader("Upload Water Sample CSV", type=["csv"])
        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded)
                missing_cols = [c for c in FEATURE_COLS if c not in batch_df.columns]
                if missing_cols:
                    st.error(f"Uploaded CSV is missing required columns: {missing_cols}")
                elif len(batch_df) == 0:
                    st.warning("Uploaded CSV contains 0 rows.")
                else:
                    X_batch = batch_df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
                    probs = models[batch_model_key].predict_proba(X_batch)[:, 1]
                    preds = (probs >= batch_thresh).astype(int)

                    scored_df = batch_df.copy()
                    scored_df["Potability_Prob"] = np.round(probs, 4)
                    scored_df["Predicted_Potability"] = preds
                    scored_df["Screening_Status"] = np.where(
                        preds == 1, "Potable (Screening Pass)", "Non-Potable Flag"
                    )

                    n_pot = int((preds == 1).sum())
                    n_non = int((preds == 0).sum())
                    sc1, sc2, sc3 = st.columns(3)
                    sc1.metric("Rows Scored", f"{len(scored_df):,}")
                    sc2.metric("Potable (1)", f"{n_pot:,}")
                    sc3.metric("Non-Potable Flag (0)", f"{n_non:,}")

                    st.dataframe(scored_df.head(100), width="stretch")
                    st.download_button(
                        "Download Scored Predictions CSV",
                        data=scored_df.to_csv(index=False).encode("utf-8"),
                        file_name="water_quality_predictions.csv",
                        mime="text/csv",
                    )
            except Exception as exc:
                st.error(f"Could not process uploaded CSV: {exc}")

# ===========================================================================
# TAB 5: Honest Limitations & Lab-Testing Disclaimer
# ===========================================================================
with tab_limits:
    st.subheader("Honest Limitations & Scientific Caveats")
    st.markdown(
        """
        <div class="callout-warn">
            <strong>Mandatory Safety Notice — Not a Substitute for Certified Laboratory Testing:</strong><br>
            This application is an educational and analytical Machine Learning screening tool developed for the
            <strong>VOIS For Tech_AICTE November Batch_AI/ML Internship_Project_2026-27</strong>.
            Predictions from <code>water_potability.csv</code> <strong>cannot verify drinking-water safety</strong>
            and must never replace accredited microbiological, chemical, or toxicological laboratory certification.
        </div>
        """,
        unsafe_allow_html=True,
    )

    l1, l2 = st.columns(2)
    with l1:
        st.markdown(
            """
            #### Dataset & Modeling Limitations Observed
            1. **Substantial Missingness:** `Sulfate` (23.84%), `ph` (14.99%), and `Trihalomethanes` (4.95%) have missing readings in 38.61% of rows. Median imputation preserves sample size without leakage, but imputed readings cannot replace actual sensor measurements.
            2. **Class Imbalance (60.99% vs. 39.01%):** Imbalance causes unweighted linear models to collapse to majority-class predictions. Even with `class_weight="balanced"`, recall-precision trade-offs remain sensitive to the decision threshold.
            3. **Benchmark / Synthetic Characteristics:** Features show near-zero linear correlation (`|r| <= 0.034`) and broad distribution overlap across classes, capping test ROC-AUC around **0.666** (`Random Forest`) and F1 around **0.509** (`HistGradientBoosting`).
            """
        )
    with l2:
        st.markdown(
            """
            #### Missing Real-World Safety Dimensions
            1. **No Microbiological Indicators:** Safe drinking water requires testing for *E. coli*, total coliforms, protozoa, and viral pathogens—none of which appear in these 9 physicochemical features.
            2. **No Heavy Metals or Toxic Contaminants:** Parameters such as lead, arsenic, mercury, nitrates, fluoride, and industrial/agricultural pesticides are absent.
            3. **Context-Dependent Standards:** Drinking-water limits vary by jurisdiction (WHO, BIS IS 10500, US EPA) and treatment stage. Reference overlays in Tab 2 are informational context only.
            """
        )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="footer-box">
        <strong>{PROJECT_METADATA['project_title']}</strong> &nbsp;|&nbsp;
        Author: <strong>{PROJECT_METADATA['author']}</strong> &nbsp;|&nbsp;
        {PROJECT_METADATA['programme']} ({PROJECT_METADATA['organization']}) &nbsp;|&nbsp;
        AICTE ID: <code>{PROJECT_METADATA['aicte_student_id']}</code> &nbsp;|&nbsp;
        Email: <code>{PROJECT_METADATA['registered_email']}</code>
    </div>
    """,
    unsafe_allow_html=True,
)
