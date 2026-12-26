# app.py
import json
import pandas as pd
import streamlit as st

from src.config import FIGURES_DIR, METRICS_PATH
from src.predict import load_artifacts, predict_email

st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def get_model():
    return load_artifacts()


def main():
    st.title("🛡️ Email Spam Detection System")
    st.caption("Machine Learning Classifier using TF-IDF + Structural Signals")

    pipeline, default_threshold = get_model()

    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Settings")
        threshold = st.slider(
            "Spam Decision Threshold",
            min_value=0.10,
            max_value=0.95,
            value=float(default_threshold),
            step=0.05,
            help="Higher = fewer legitimate emails marked as spam (higher precision).",
        )
        if METRICS_PATH.exists():
            meta = json.loads(METRICS_PATH.read_text())
            st.divider()
            st.subheader("Model Card")
            st.write(f"**Best Model:** `{meta['best_model']}`")
            tm = meta["test_metrics"]
            st.metric("Test F1-Score", f"{tm['f1']:.3f}")
            st.metric("Precision / Recall", f"{tm['precision']:.3f} / {tm['recall']:.3f}")
            st.metric("ROC-AUC", f"{tm['roc_auc']:.3f}")

    tab_single, tab_batch, tab_perf = st.tabs(["Check Single Email", "Batch CSV Scan", "Model Performance"])

    with tab_single:
        col1, col2 = st.columns([3, 2])
        with col1:
            subject = st.text_input("Email Subject (optional)", placeholder="e.g., URGENT: Claim your $1000 reward!")
            body = st.text_area(
                "Email Body",
                height=220,
                placeholder="Paste the email content here...",
            )
            full_text = f"{subject}\n{body}".strip()

            if st.button("Analyze Email", type="primary"):
                if not full_text:
                    st.warning("Please enter an email subject or body.")
                else:
                    result = predict_email(full_text, pipeline=pipeline, threshold=threshold)
                    with col2:
                        if result["is_spam"]:
                            st.error(f"### 🚨 Prediction: {result['label']}")
                        else:
                            st.success(f"### ✅ Prediction: {result['label']}")

                        st.progress(result["spam_probability"])
                        st.write(
                            f"**Spam Probability:** `{result['spam_probability'] * 100:.1f}%`  |  "
                            f"**Ham Probability:** `{result['ham_probability'] * 100:.1f}%`"
                        )

                        if result["top_factors"]:
                            st.subheader("Why this decision?")
                            df_factors = pd.DataFrame(result["top_factors"])
                            st.dataframe(df_factors, width="stretch", hide_index=True)

    with tab_batch:
        st.write("Upload a CSV file containing a `text` column to classify many emails at once.")
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            df = pd.read_csv(uploaded)
            if "text" not in df.columns:
                st.error("CSV must contain a 'text' column.")
            else:
                probs = pipeline.predict_proba(df["text"].fillna("").astype(str))[:, 1]
                df["spam_probability"] = probs.round(4)
                df["prediction"] = ["SPAM" if p >= threshold else "HAM" for p in probs]
                st.dataframe(df, width="stretch")
                st.download_button(
                    "Download Predictions CSV",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name="spam_predictions.csv",
                    mime="text/csv",
                )

    with tab_perf:
        cm_path = FIGURES_DIR / "confusion_matrix.png"
        roc_path = FIGURES_DIR / "roc_pr_curves.png"
        c1, c2 = st.columns(2)
        if cm_path.exists():
            c1.image(str(cm_path), caption="Confusion Matrix (Test Set)")
        if roc_path.exists():
            c2.image(str(roc_path), caption="ROC & Precision-Recall Curves")


if __name__ == "__main__":
    main()