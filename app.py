from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

OUT_DIR = Path("outputs")
MODEL_PATH = OUT_DIR / "best_spam_model.joblib"
METRICS_PATH = OUT_DIR / "model_comparison.csv"
CM_PATH = OUT_DIR / "confusion_matrix_best.png"

st.set_page_config(page_title="SMS Spam Classifier", page_icon="📩", layout="wide")
st.title("SMS Spam Detection Dashboard")

@st.cache_resource
def load_model(path: Path):
    return joblib.load(path)

if not MODEL_PATH.exists():
    st.error(
        "Missing `outputs/best_spam_model.joblib`. Run your training script first "
        "and commit the `outputs/` artifacts (or add a fallback training step)."
    )
    st.stop()

model = load_model(MODEL_PATH)

col_pred, col_eval = st.columns([1.2, 1])

with col_pred:
    st.subheader("Live Message Check")
    msg = st.text_area(
        "Enter an SMS message",
        value="URGENT! You won a £1,000 prize. Reply CLAIM to collect.",
        height=130,
    )
    if st.button("Classify", type="primary"):
        text = msg.strip()
        if not text:
            st.warning("Enter some text first.")
        else:
            pred = int(model.predict([text])[0])
            label = "SPAM" if pred == 1 else "HAM (Not Spam)"
            st.metric("Prediction", label)

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba([text])[0]
                st.caption(f"Spam probability: {proba[1]:.1%} | Ham: {proba[0]:.1%}")
            elif hasattr(model, "decision_function"):
                score = float(model.decision_function([text])[0])
                st.caption(f"Decision score (> 0 leans spam): {score:.3f}")

with col_eval:
    st.subheader("Model Evaluation")
    if METRICS_PATH.exists():
        st.dataframe(pd.read_csv(METRICS_PATH), use_container_width=True)
    if CM_PATH.exists():
        st.image(str(CM_PATH), caption="Confusion Matrix (Best Model)", use_container_width=True)
