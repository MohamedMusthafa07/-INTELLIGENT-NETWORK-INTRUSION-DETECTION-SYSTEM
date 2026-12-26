"""Main Streamlit entry point for NIDS — Intelligent Network Threat Detection & Analysis Platform."""
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import MODELS_DIR, REPORTS_DIR, TRAIN_FILE, TEST_FILE, TARGET_COL
from src.data_loader import load_csv, inspect_dataframe
from src.trainer import run_full_training_pipeline
from src.evaluator import compare_models
from src.explainability import compare_feature_importances
from src.predictor import predict_batch
from src.reporting import save_prediction_report, save_evaluation_report
from app.styles import apply_theme

st.set_page_config(
    page_title="NIDS — Intelligent Network Threat Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()


def load_metadata():
    meta_path = MODELS_DIR / "metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


st.sidebar.title("NIDS Platform")
st.sidebar.caption("SAM AI Technologies • Task 5")
page = st.sidebar.radio(
    "Navigation",
    [
        "1. Security Overview",
        "2. Dataset Explorer",
        "3. Model Laboratory",
        "4. Threat Detection",
        "5. Model Analytics",
        "6. Reports",
        "7. Settings / About",
    ],
)

metadata = load_metadata()

# ---------------------------------------------------------------------------
# PAGE 1 — SECURITY OVERVIEW
# ---------------------------------------------------------------------------
if page == "1. Security Overview":
    st.title("Security Overview")
    st.caption("Offline Network Intrusion Detection & Traffic Analytics (UNSW-NB15)")

    c1, c2, c3, c4 = st.columns(4)
    if metadata:
        total_records = metadata.get("train_rows", 0) + metadata.get("test_rows", 0)
        dist = metadata.get("train_distribution_before", {}).get("counts", {})
        normal_cnt = dist.get("0", dist.get(0, 0))
        mal_cnt = dist.get("1", dist.get(1, 0))
        c1.metric("Dataset Records (Train+Test)", f"{total_records:,}")
        c2.metric("Train Normal Traffic", f"{normal_cnt:,}")
        c3.metric("Train Malicious Traffic", f"{mal_cnt:,}")
        c4.metric("Models Ready", "RF & XGBoost")

        st.subheader("Model Evaluation Summary (Official Test Set)")
        evals = list(metadata.get("evaluations", {}).values())
        if evals:
            st.dataframe(compare_models(evals), use_container_width=True, hide_index=True)

        st.subheader("Training Class Distribution")
        dist_df = pd.DataFrame(
            {"Class": ["Normal (0)", "Malicious (1)"], "Count": [normal_cnt, mal_cnt]}
        )
        fig = px.bar(
            dist_df,
            x="Class",
            y="Count",
            color="Class",
            color_discrete_map={"Normal (0)": "#10B981", "Malicious (1)": "#EF4444"},
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        c1.metric("Dataset Status", "Ready" if TRAIN_FILE.exists() else "Missing")
        c2.metric("Models Ready", "Not Trained")
        st.info("No trained models found yet. Go to **3. Model Laboratory** to train Random Forest & XGBoost.")

# ---------------------------------------------------------------------------
# PAGE 2 — DATASET EXPLORER
# ---------------------------------------------------------------------------
elif page == "2. Dataset Explorer":
    st.title("Dataset Explorer")
    source_choice = st.radio(
        "Select Dataset Source",
        ["Official UNSW-NB15 Training Set", "Official UNSW-NB15 Testing Set", "Upload Custom CSV"],
        horizontal=True,
    )

    df = None
    if source_choice == "Official UNSW-NB15 Training Set" and TRAIN_FILE.exists():
        df = load_csv(TRAIN_FILE, sample_size=10000)
        st.info("Showing a stratified 10,000-row preview for 8GB RAM responsiveness.")
    elif source_choice == "Official UNSW-NB15 Testing Set" and TEST_FILE.exists():
        df = load_csv(TEST_FILE, sample_size=10000)
        st.info("Showing a stratified 10,000-row preview for 8GB RAM responsiveness.")
    elif source_choice == "Upload Custom CSV":
        uploaded = st.file_uploader("Upload Network Traffic CSV", type=["csv"])
        if uploaded is not None:
            df = pd.read_csv(uploaded, low_memory=False)

    if df is not None:
        summary = inspect_dataframe(df)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rows", f"{summary['rows']:,}")
        m2.metric("Columns", summary["columns"])
        m3.metric("Missing Values", summary["missing_total"])
        m4.metric("Duplicate Rows", summary["duplicate_rows"])

        st.subheader("Data Preview")
        st.dataframe(df.head(50), use_container_width=True)

        st.subheader("Feature Schema & Data Types")
        schema_df = pd.DataFrame(
            {"Column": list(summary["dtypes"].keys()), "Dtype": list(summary["dtypes"].values())}
        )
        st.dataframe(schema_df, use_container_width=True, hide_index=True)

        if TARGET_COL in df.columns:
            st.subheader("Label Distribution")
            vc = df[TARGET_COL].value_counts().reset_index()
            vc.columns = ["Label", "Count"]
            st.plotly_chart(px.pie(vc, names="Label", values="Count", template="plotly_dark"), use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 3 — MODEL LABORATORY
# ---------------------------------------------------------------------------
elif page == "3. Model Laboratory":
    st.title("Model Laboratory")
    st.caption("Configure, train, and compare Random Forest and XGBoost on UNSW-NB15.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Random Forest Configuration")
        rf_n = st.slider("RF n_estimators", 50, 300, 100, step=25)
        rf_depth = st.slider("RF max_depth", 5, 40, 20, step=5)
    with col2:
        st.subheader("XGBoost Configuration")
        xgb_n = st.slider("XGB n_estimators", 50, 300, 150, step=25)
        xgb_depth = st.slider("XGB max_depth", 3, 12, 6, step=1)
        xgb_lr = st.select_slider("XGB learning_rate", options=[0.01, 0.05, 0.1, 0.2], value=0.1)

    imb_strategy = st.selectbox(
        "Class Imbalance Strategy (Training Data Only)",
        ["class_weight", "undersample", "oversample", "smote", "none"],
        index=0,
    )
    sample_opt = st.selectbox(
        "Training Sample Size (8GB RAM Control)",
        ["Full Training Set (175,341 rows)", "50,000 rows", "20,000 rows"],
        index=0,
    )
    sample_map = {
        "Full Training Set (175,341 rows)": None,
        "50,000 rows": 50000,
        "20,000 rows": 20000,
    }

    if st.button("Train & Evaluate Models", type="primary"):
        with st.spinner("Training Random Forest and XGBoost..."):
            meta = run_full_training_pipeline(
                sample_size=sample_map[sample_opt],
                imbalance_strategy=imb_strategy,
                rf_params={"n_estimators": rf_n, "max_depth": rf_depth},
                xgb_params={"n_estimators": xgb_n, "max_depth": xgb_depth, "learning_rate": xgb_lr},
            )
            save_evaluation_report(meta)
        st.success("Training and evaluation complete!")
        st.dataframe(compare_models(list(meta["evaluations"].values())), use_container_width=True, hide_index=True)

    if metadata:
        st.subheader("Saved Model Metadata")
        st.json({k: v for k, v in metadata.items() if k not in ("evaluations", "feature_importance")})

# ---------------------------------------------------------------------------
# PAGE 4 — THREAT DETECTION
# ---------------------------------------------------------------------------
elif page == "4. Threat Detection":
    st.title("Threat Detection")
    st.caption("Upload network traffic CSV records for batch Normal vs Malicious classification.")

    model_choice = st.selectbox("Select Trained Model", ["XGBoost", "Random Forest"])
    uploaded_file = st.file_uploader("Upload Network Flow CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            in_df = pd.read_csv(uploaded_file, low_memory=False)
            st.write(f"Loaded {len(in_df):,} records.")
            if st.button("Run Threat Detection", type="primary"):
                res_df = predict_batch(in_df, model_key=model_choice)
                st.session_state["last_predictions"] = res_df
        except Exception as exc:
            st.error(f"Detection failed: {exc}")

    if "last_predictions" in st.session_state:
        res_df = st.session_state["last_predictions"]
        mal_count = int((res_df["predicted_label"] == 1).sum())
        norm_count = int((res_df["predicted_label"] == 0).sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Analysed", f"{len(res_df):,}")
        c2.metric("Normal", f"{norm_count:,}")
        c3.metric("Malicious", f"{mal_count:,}")

        filter_opt = st.radio("Filter Records", ["All", "Malicious Only", "Normal Only"], horizontal=True)
        view_df = res_df
        if filter_opt == "Malicious Only":
            view_df = res_df[res_df["predicted_label"] == 1]
        elif filter_opt == "Normal Only":
            view_df = res_df[res_df["predicted_label"] == 0]

        st.dataframe(view_df.head(200), use_container_width=True)
        if st.button("Save Prediction Report to reports/"):
            out_path = save_prediction_report(res_df)
            st.success(f"Saved to {out_path}")

# ---------------------------------------------------------------------------
# PAGE 5 — MODEL ANALYTICS
# ---------------------------------------------------------------------------
elif page == "5. Model Analytics":
    st.title("Model Analytics")
    if not metadata:
        st.warning("No evaluation metadata found. Train models in Model Laboratory first.")
    else:
        evals = metadata["evaluations"]
        st.subheader("Side-by-Side Comparison")
        st.dataframe(compare_models(list(evals.values())), use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        for idx, (m_name, ev) in enumerate(evals.items()):
            target_col = c1 if idx == 0 else c2
            with target_col:
                st.subheader(f"{m_name} — Confusion Matrix")
                cm = ev["confusion_matrix"]
                fig_cm = px.imshow(
                    cm,
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    x=["Normal (0)", "Malicious (1)"],
                    y=["Normal (0)", "Malicious (1)"],
                    text_auto=True,
                    color_continuous_scale="Blues",
                    template="plotly_dark",
                )
                st.plotly_chart(fig_cm, use_container_width=True)

        st.subheader("ROC Curve Comparison")
        fig_roc = go.Figure()
        for m_name, ev in evals.items():
            rc = ev.get("roc_curve")
            if rc:
                fig_roc.add_trace(go.Scatter(x=rc["fpr"], y=rc["tpr"], mode="lines", name=f"{m_name} (AUC={ev['roc_auc']})"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(dash="dash")))
        fig_roc.update_layout(template="plotly_dark", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig_roc, use_container_width=True)

        st.subheader("Top Important Features (RF vs XGBoost)")
        rf_fi = pd.DataFrame(metadata["feature_importance"]["Random Forest"])
        xgb_fi = pd.DataFrame(metadata["feature_importance"]["XGBoost"])
        comp_fi = compare_feature_importances(rf_fi, xgb_fi, top_n=15)
        st.dataframe(comp_fi, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# PAGE 6 — REPORTS
# ---------------------------------------------------------------------------
elif page == "6. Reports":
    st.title("Reports")
    if metadata:
        st.download_button(
            "Download Model Evaluation Summary (JSON)",
            data=json.dumps(metadata, indent=2),
            file_name="nids_evaluation_summary.json",
            mime="application/json",
        )
    if "last_predictions" in st.session_state:
        csv_bytes = st.session_state["last_predictions"].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Latest Prediction Report (CSV)",
            data=csv_bytes,
            file_name="nids_predictions.csv",
            mime="text/csv",
        )
    else:
        st.info("Run batch detection on Page 4 to generate downloadable prediction reports.")

# ---------------------------------------------------------------------------
# PAGE 7 — SETTINGS / ABOUT
# ---------------------------------------------------------------------------
elif page == "7. Settings / About":
    st.title("Settings / About")
    st.markdown(
        """
        ### NIDS — Intelligent Network Threat Detection & Analysis Platform
        - **Internship**: SAM AI Technologies — Machine Learning Internship (Task 5)
        - **Dataset**: UNSW-NB15 (Cyber Range Lab, UNSW Canberra)
        - **Models**: Random Forest Classifier & XGBoost Classifier
        - **Scope & Limitations**: Offline batch analysis of flow-level CSV records. Not a live firewall or IPS.
        """
    )
