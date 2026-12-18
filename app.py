"""Streamlit web app for Kidney-Stone (CKD) binary classification."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.predict import FEATURE_INFO, INPUT_COLUMNS, load_bundle, predict_batch, predict_single

st.set_page_config(
    page_title="Kidney-Stone Classification",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Real sample rows drawn from data/kidney-stone-dataset.csv
PRESETS: dict[str, dict[str, float]] = {
    "Negative Example (Class 0)": {
        "Bp": 80.0,
        "Sg": 1.025,
        "Al": 0.0,
        "Su": 0.0,
        "Rbc": 1.0,
        "Bu": 10.0,
        "Sc": 1.2,
        "Sod": 135.0,
        "Pot": 5.0,
        "Hemo": 15.0,
        "Wbcc": 10400.0,
        "Rbcc": 4.5,
        "Htn": 0.0,
    },
    "Positive Example (Class 1)": {
        "Bp": 80.0,
        "Sg": 1.020,
        "Al": 1.0,
        "Su": 0.0,
        "Rbc": 1.0,
        "Bu": 36.0,
        "Sc": 1.2,
        "Sod": 137.53,
        "Pot": 4.63,
        "Hemo": 15.4,
        "Wbcc": 7800.0,
        "Rbcc": 5.2,
        "Htn": 1.0,
    },
}

DEFAULT_INPUT = PRESETS["Negative Example (Class 0)"]


@st.cache_resource(show_spinner="Loading classification model...")
def get_model_bundle() -> dict:
    return load_bundle()


def _ensure_defaults() -> None:
    for key, value in DEFAULT_INPUT.items():
        state_key = f"input_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = value
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None


def _apply_preset(preset: dict[str, float]) -> None:
    for key, value in preset.items():
        st.session_state[f"input_{key}"] = value
    st.session_state["last_result"] = None


def _build_template_csv() -> bytes:
    df = pd.DataFrame(
        [
            PRESETS["Negative Example (Class 0)"],
            PRESETS["Positive Example (Class 1)"],
        ]
    )[INPUT_COLUMNS]
    return df.to_csv(index=False).encode("utf-8")


def main() -> None:
    try:
        bundle = get_model_bundle()
    except Exception as exc:
        st.error(f"Failed to load model: {exc}")
        st.stop()

    _ensure_defaults()

    # Sidebar
    with st.sidebar:
        st.header("Model Info")
        mode_text = (
            "Clean (`model.joblib`, raw features)"
            if bundle["mode"] == "clean"
            else "Legacy (`model.pkl`, unscaled warning)"
        )
        st.caption(f"**Artifact mode:** {mode_text}")

        metrics = bundle.get("metrics")
        if metrics and "test" in metrics:
            t = metrics["test"]
            m1, m2 = st.columns(2)
            m1.metric("Test Accuracy", f"{t['accuracy'] * 100:.1f}%")
            m2.metric("ROC-AUC", f"{t['roc_auc']:.3f}")
            cv = metrics.get("cv_5fold")
            if cv:
                st.caption(f"5-fold CV Accuracy: **{cv['accuracy_mean'] * 100:.1f}% ± {cv['accuracy_std'] * 100:.1f}%**")

        st.divider()
        st.subheader("Decision Threshold")
        threshold = st.slider(
            "Positive class probability cutoff",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )

        st.divider()
        st.subheader("Sample Profiles")
        for label, preset in PRESETS.items():
            if st.button(f"Load {label}", use_container_width=True):
                _apply_preset(preset)
                st.rerun()

        st.divider()
        st.caption("Built with scikit-learn, pandas, and Streamlit.")

    # Header & Disclaimers
    st.title("Kidney-Stone (CKD) Classification")
    st.warning(
        "**Medical Disclaimer:** This app is for educational and portfolio demonstration only. "
        "It is **not** a medical device or diagnostic tool — always consult a qualified healthcare professional."
    )
    if bundle.get("warning"):
        st.info(f"**Model Notice:** {bundle['warning']}")

    tab_single, tab_batch = st.tabs(["Single Patient", "Batch CSV Prediction"])

    # --- Tab 1: Single Patient ---
    with tab_single:
        col_form, col_result = st.columns([1.35, 1.0], gap="large")

        with col_form:
            with st.form("patient_form"):
                st.subheader("Clinical & Lab Measurements")
                c1, c2 = st.columns(2)

                with c1:
                    bp = st.number_input(
                        FEATURE_INFO["Bp"]["label"],
                        min_value=40.0,
                        max_value=220.0,
                        step=1.0,
                        help=FEATURE_INFO["Bp"]["help"],
                        key="input_Bp",
                    )
                    sg = st.selectbox(
                        FEATURE_INFO["Sg"]["label"],
                        options=[1.005, 1.010, 1.015, 1.020, 1.025],
                        format_func=lambda v: f"{v:.3f}",
                        help=FEATURE_INFO["Sg"]["help"],
                        key="input_Sg",
                    )
                    al = st.selectbox(
                        FEATURE_INFO["Al"]["label"],
                        options=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                        format_func=lambda v: f"{int(v)}",
                        help=FEATURE_INFO["Al"]["help"],
                        key="input_Al",
                    )
                    su = st.selectbox(
                        FEATURE_INFO["Su"]["label"],
                        options=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                        format_func=lambda v: f"{int(v)}",
                        help=FEATURE_INFO["Su"]["help"],
                        key="input_Su",
                    )
                    rbc = st.selectbox(
                        FEATURE_INFO["Rbc"]["label"],
                        options=[0.0, 1.0],
                        format_func=lambda v: "Normal (1)" if v == 1.0 else "Abnormal (0)",
                        help=FEATURE_INFO["Rbc"]["help"],
                        key="input_Rbc",
                    )
                    htn = st.selectbox(
                        FEATURE_INFO["Htn"]["label"],
                        options=[0.0, 1.0],
                        format_func=lambda v: "Yes (1)" if v == 1.0 else "No (0)",
                        help=FEATURE_INFO["Htn"]["help"],
                        key="input_Htn",
                    )

                with c2:
                    bu = st.number_input(
                        FEATURE_INFO["Bu"]["label"],
                        min_value=1.0,
                        max_value=450.0,
                        step=1.0,
                        help=FEATURE_INFO["Bu"]["help"],
                        key="input_Bu",
                    )
                    sc = st.number_input(
                        FEATURE_INFO["Sc"]["label"],
                        min_value=0.1,
                        max_value=100.0,
                        step=0.1,
                        help=FEATURE_INFO["Sc"]["help"],
                        key="input_Sc",
                    )
                    sod = st.number_input(
                        FEATURE_INFO["Sod"]["label"],
                        min_value=1.0,
                        max_value=200.0,
                        step=0.5,
                        help=FEATURE_INFO["Sod"]["help"],
                        key="input_Sod",
                    )
                    pot = st.number_input(
                        FEATURE_INFO["Pot"]["label"],
                        min_value=1.0,
                        max_value=60.0,
                        step=0.1,
                        help=FEATURE_INFO["Pot"]["help"],
                        key="input_Pot",
                    )
                    hemo = st.number_input(
                        FEATURE_INFO["Hemo"]["label"],
                        min_value=1.0,
                        max_value=25.0,
                        step=0.1,
                        help=FEATURE_INFO["Hemo"]["help"],
                        key="input_Hemo",
                    )
                    wbcc = st.number_input(
                        FEATURE_INFO["Wbcc"]["label"],
                        min_value=1000.0,
                        max_value=40000.0,
                        step=100.0,
                        help=FEATURE_INFO["Wbcc"]["help"],
                        key="input_Wbcc",
                    )
                    rbcc = st.number_input(
                        FEATURE_INFO["Rbcc"]["label"],
                        min_value=1.0,
                        max_value=10.0,
                        step=0.1,
                        help=FEATURE_INFO["Rbcc"]["help"],
                        key="input_Rbcc",
                    )

                submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

            if submitted:
                record = {
                    "Bp": float(bp),
                    "Sg": float(sg),
                    "Al": float(al),
                    "Su": float(su),
                    "Rbc": float(rbc),
                    "Bu": float(bu),
                    "Sc": float(sc),
                    "Sod": float(sod),
                    "Pot": float(pot),
                    "Hemo": float(hemo),
                    "Wbcc": float(wbcc),
                    "Rbcc": float(rbcc),
                    "Htn": float(htn),
                }
                try:
                    st.session_state["last_result"] = predict_single(record, bundle, threshold=threshold)
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

        with col_result:
            st.subheader("Prediction Result")
            result = st.session_state.get("last_result")
            if result is None:
                st.info("Enter lab measurements on the left and click **Predict**.")
            else:
                prob = result["probability"]
                pct = result["percentage"]
                risk = result["risk_level"]

                r1, r2 = st.columns(2)
                r1.metric("Positive Probability", f"{pct:.1f}%")
                r2.metric("Risk Level", risk)

                st.progress(min(max(prob, 0.0), 1.0))

                if result["is_positive"]:
                    st.error(
                        f"**{result['prediction']}** (probability {pct:.1f}% >= threshold {threshold * 100:.0f}%)"
                    )
                elif risk == "Medium":
                    st.warning(
                        f"**{result['prediction']}** — moderate probability ({pct:.1f}%)."
                    )
                else:
                    st.success(
                        f"**{result['prediction']}** (probability {pct:.1f}% < threshold {threshold * 100:.0f}%)"
                    )

    # --- Tab 2: Batch CSV ---
    with tab_batch:
        st.subheader("Batch CSV Scoring")
        st.markdown(f"Upload a CSV containing these required columns: `{', '.join(INPUT_COLUMNS)}`.")
        st.download_button(
            label="Download Sample CSV Template",
            data=_build_template_csv(),
            file_name="sample_patients.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Upload patient CSV", type=["csv"])
        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded)
                scored = predict_batch(batch_df, bundle, threshold=threshold)
                scored = scored.sort_values("probability", ascending=False).reset_index(drop=True)
            except Exception as exc:
                st.error(f"Could not score CSV: {exc}")
            else:
                total = len(scored)
                pos_count = int((scored["prediction"] == "Positive (Class 1)").sum())
                high_risk = int((scored["risk_level"] == "High").sum())
                avg_prob = float(scored["probability_pct"].mean()) if total else 0.0

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total Rows", f"{total:,}")
                k2.metric("Predicted Positive", f"{pos_count:,}")
                k3.metric("High Risk (>=65%)", f"{high_risk:,}")
                k4.metric("Avg Probability", f"{avg_prob:.1f}%")

                st.dataframe(scored, use_container_width=True)
                st.download_button(
                    label="Download Predictions CSV",
                    data=scored.to_csv(index=False).encode("utf-8"),
                    file_name="kidney_predictions.csv",
                    mime="text/csv",
                    type="primary",
                )


if __name__ == "__main__":
    main()
