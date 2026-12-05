"""Page 4: Model Performance, ROC Curves, Confusion Matrices, and Global Explainability."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.explainability import get_global_feature_importance
from utils.dashboard_ui import (
    get_cached_model,
    inject_custom_css,
    load_model_comparison_safe,
    load_model_metadata_safe,
    render_info_banner,
    render_kpi_row,
    render_page_header,
    render_risk_threshold_sidebar,
    safe_load_portfolio,
    style_plotly_chart,
)

st.set_page_config(page_title="Model Performance | Churn Intelligence", page_icon="📈", layout="wide")
inject_custom_css()
low_thresh, high_thresh = render_risk_threshold_sidebar()

comp_data = load_model_comparison_safe()
meta_data = load_model_metadata_safe()

if not comp_data or not comp_data.get("models"):
    render_page_header(
        title="Model Performance & Explainability",
        subtitle="Stratified validation metrics, ROC curve benchmarks, and SHAP global churn drivers.",
        eyebrow="ML Validation",
    )
    st.warning("Model evaluation report not found. Run `python -m src.train` to train and evaluate models.")
    st.stop()

models_list = comp_data["models"]
best_model_name = comp_data.get("best_model", "")
best_metrics = next((m for m in models_list if m["model_name"] == best_model_name), models_list[0])

render_page_header(
    title="Model Performance & Explainability",
    subtitle="Stratified 80/20 holdout evaluation, cross-validated ROC benchmarks, and global SHAP feature attributions.",
    eyebrow="ML Validation & Benchmarks",
    status_text=f"Champion: {best_model_name}",
    status_tone="emerald",
)

# Champion Spotlight KPIs
render_kpi_row(
    [
        {
            "label": "Champion Model",
            "value": best_model_name,
            "sublabel": f"Selection Score: {best_metrics['selection_score']:.4f}",
            "accent": "blue",
            "icon": "🏆",
        },
        {
            "label": "Test ROC-AUC",
            "value": f"{best_metrics['roc_auc']:.4f}",
            "sublabel": f"5-Fold CV: {best_metrics.get('cv_roc_auc_mean', 0):.4f}",
            "accent": "emerald",
            "icon": "📈",
        },
        {
            "label": "Churn Recall",
            "value": f"{best_metrics['recall']:.1%}",
            "sublabel": "Actual churners captured",
            "accent": "violet",
            "icon": "🎯",
        },
        {
            "label": "Precision",
            "value": f"{best_metrics['precision']:.1%}",
            "sublabel": f"F1-Score: {best_metrics['f1_score']:.4f}",
            "accent": "amber",
            "icon": "⚖️",
        },
        {
            "label": "Accuracy",
            "value": f"{best_metrics['accuracy']:.1%}",
            "sublabel": "Held-out test split",
            "accent": "slate",
            "icon": "✅",
        },
    ]
)

render_info_banner(
    "Selection Criteria",
    f"Models are ranked using <code>{comp_data.get('selection_criteria', '0.50 × ROC-AUC + 0.30 × Recall + 0.20 × F1')}</code> "
    "to prioritize capturing true churners rather than raw accuracy on imbalanced classes.",
    tone="success",
)

# Benchmark Table & Visual Comparison
summary_rows = [
    {
        "Model": m["model_name"],
        "Accuracy": m["accuracy"],
        "Precision": m["precision"],
        "Recall": m["recall"],
        "F1-Score": m["f1_score"],
        "ROC-AUC": m["roc_auc"],
        "5-Fold CV ROC-AUC": m.get("cv_roc_auc_mean"),
        "Selection Score": m["selection_score"],
    }
    for m in models_list
]
summary_df = pd.DataFrame(summary_rows).sort_values("Selection Score", ascending=False)

bench_left, bench_right = st.columns([1.25, 1])
with bench_left:
    with st.container(border=True):
        st.markdown("**Held-Out Test Benchmark Table**")
        st.dataframe(
            summary_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Model": st.column_config.TextColumn("Model"),
                "Accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
                "Precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                "Recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                "F1-Score": st.column_config.NumberColumn("F1-Score", format="%.4f"),
                "ROC-AUC": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
                "5-Fold CV ROC-AUC": st.column_config.NumberColumn("5-Fold CV AUC", format="%.4f"),
                "Selection Score": st.column_config.ProgressColumn(
                    "Selection Score", format="%.4f", min_value=0.0, max_value=1.0
                ),
            },
        )
        with st.expander("Why Accuracy Alone Is Not Used for Model Selection", expanded=False):
            rationale = comp_data.get("metric_rationale", {})
            for metric_name, explanation in rationale.items():
                st.markdown(f"- **{metric_name}**: {explanation}")

with bench_right:
    with st.container(border=True):
        melted = summary_df.melt(
            id_vars="Model",
            value_vars=["ROC-AUC", "Recall", "Precision", "F1-Score"],
            var_name="Metric",
            value_name="Score",
        )
        fig_bench = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            title="Metric Trade-offs Across Candidate Models",
            color_discrete_sequence=["#2563EB", "#10B981", "#F59E0B", "#7C3AED"],
        )
        style_plotly_chart(fig_bench, height=340)
        fig_bench.update_yaxes(range=[0, 1.05])
        fig_bench.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5, title_text=""))
        st.plotly_chart(fig_bench, use_container_width=True)

# ROC Curves & Confusion Matrix
col_roc, col_cm = st.columns([1.2, 1])

with col_roc:
    with st.container(border=True):
        fig_roc = go.Figure()
        roc_colors = ["#2563EB", "#10B981", "#F59E0B", "#7C3AED"]
        for idx, m in enumerate(models_list):
            roc = m.get("roc_curve", {})
            if roc:
                is_best = m["model_name"] == best_model_name
                fig_roc.add_trace(
                    go.Scatter(
                        x=roc["fpr"],
                        y=roc["tpr"],
                        mode="lines",
                        name=f"{m['model_name']} (AUC={m['roc_auc']:.3f})",
                        line=dict(
                            width=3.5 if is_best else 2.0,
                            color=roc_colors[idx % len(roc_colors)],
                        ),
                    )
                )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline",
                line=dict(dash="dash", color="#94A3B8", width=1.5),
            )
        )
        fig_roc.update_layout(
            title="ROC Curves Comparison",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate (Recall)",
        )
        style_plotly_chart(fig_roc, height=400)
        fig_roc.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5))
        st.plotly_chart(fig_roc, use_container_width=True)

with col_cm:
    with st.container(border=True):
        model_names = [m["model_name"] for m in models_list]
        default_idx = model_names.index(best_model_name) if best_model_name in model_names else 0
        selected_model = st.selectbox("Inspect Confusion Matrix", model_names, index=default_idx)
        sel_data = next(m for m in models_list if m["model_name"] == selected_model)
        cm = sel_data["confusion_matrix"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Predicted No Churn", "Predicted Churn"],
            y=["Actual No Churn", "Actual Churn"],
            color_continuous_scale="Blues",
            title=f"Confusion Matrix — {selected_model}",
        )
        style_plotly_chart(fig_cm, height=330)
        fig_cm.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_cm, use_container_width=True)

# Global Feature Importance / SHAP
st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
with st.container(border=True):
    st.markdown(
        '<div class="section-head">'
        '<span class="section-title">Global Churn Drivers (SHAP Explainability)</span>'
        '<span class="section-caption">Top features influencing portfolio-wide churn predictions</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    df = safe_load_portfolio(low_thresh, high_thresh)
    if df is not None and not df.empty:
        try:
            pipeline = get_cached_model()
            y_col = df["Churn"] if "Churn" in df.columns and df["Churn"].notna().all() else None
            imp_df, method_label = get_global_feature_importance(pipeline, df, y_sample=y_col, top_n=15)
            st.caption(f"Explainability Method: **{method_label}**")
            fig_imp = px.bar(
                imp_df.iloc[::-1],
                x="Importance",
                y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale=["#93C5FD", "#2563EB", "#1E3A8A"],
                title="Top 15 Global Features Driving Churn Predictions",
                labels={"Importance": "Mean |SHAP| / Importance", "Feature": ""},
            )
            style_plotly_chart(fig_imp, height=450)
            fig_imp.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_imp, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not compute global feature importance: {exc}")

if meta_data:
    with st.expander("Training Pipeline & Artifact Metadata"):
        st.json(
            {
                "Best Model": meta_data.get("best_model_name"),
                "Trained At (UTC)": meta_data.get("trained_at_utc"),
                "Train / Test Samples": f"{meta_data.get('train_samples')} / {meta_data.get('test_samples')}",
                "Train / Test Churn Rate": f"{meta_data.get('train_churn_rate')} / {meta_data.get('test_churn_rate')}",
                "Random Seed": meta_data.get("random_state"),
                "XGBoost Enabled": meta_data.get("xgboost_used"),
                "Cleaning Report": meta_data.get("cleaning_report"),
            }
        )
