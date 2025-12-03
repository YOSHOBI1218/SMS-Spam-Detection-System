
import os
import joblib
import streamlit as st
import warnings
from sklearn.exceptions import InconsistentVersionWarning




warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

# ---------- Page config (must be near the top) ----------
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered",
)

# ---------- Custom CSS for better UI ----------
st.markdown(
    """
    <style>
        /* Make background slightly dark */
        .stApp {
            background: radial-gradient(circle at top, #0f172a, #020617);
            color: #e5e7eb;
            font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Center main block and add card style */
        .main-card {
            background: rgba(15, 23, 42, 0.9);
            padding: 2rem 2.5rem;
            border-radius: 18px;
            box-shadow: 0 18px 45px rgba(0, 0, 0, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.3);
        }

        .title-text {
            font-size: 2rem;
            font-weight: 700;
            background: linear-gradient(90deg, #38bdf8, #a855f7, #f97316);
            -webkit-background-clip: text;
            color: transparent;
            text-align: center;
            margin-bottom: 0.3rem;
        }

        .subtitle-text {
            font-size: 0.95rem;
            color: #9ca3af;
            text-align: center;
            margin-bottom: 1.5rem;
        }

        .footer-note {
            font-size: 0.8rem;
            color: #6b7280;
            text-align: center;
            margin-top: 1.5rem;
        }

        textarea {
            border-radius: 12px !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Load model + vectorizer ----------

@st.cache_resource
def load_artifacts():
    base_dir = os.path.dirname(__file__)
    model_path = os.path.join(base_dir, "sms_spam_model", "spam_classifier_model.pkl")
    vectorizer_path = os.path.join(base_dir, "sms_spam_model", "tfidf_vectorizer.pkl")

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


# Try to load model and handle errors inside the UI
try:
    loaded_model, loaded_tfidf = load_artifacts()
    load_error = None
except Exception as e:
    loaded_model, loaded_tfidf = None, None
    load_error = e

# ---------- Layout ----------

st.markdown('<div class="main-card">', unsafe_allow_html=True)

st.markdown('<div class="title-text">📩 SMS Spam Detection</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle-text">'
    'Enter any SMS / email text below and let the model predict whether it is '
    '<b>Spam (1)</b> or <b>Not Spam (0)</b>.'
    "</div>",
    unsafe_allow_html=True,
)

if load_error is not None:
    st.error(
        "⚠️ Failed to load model/vectorizer.\n\n"
        "Please check that the files exist at:\n"
        "- `sms_spam_model/spam_classifier_model.pkl`\n"
        "- `sms_spam_model/tfidf_vectorizer.pkl`\n\n"
        f"Technical details: `{load_error}`"
    )
    st.stop()

col_left, col_right = st.columns([2, 1])

with col_left:
    sms_text = st.text_area(
        "✉️ Enter SMS / Email text",
        height=160,
        placeholder="Example: Congratulations! You have won a free prize. Click the link to claim now...",
    )

    predict_clicked = st.button("🔍 Predict")

with col_right:
    st.markdown("### ℹ️ Info")
    st.markdown(
        "- **1 → Spam** (likely unwanted / phishing / advertising)\n"
        "- **0 → Not Spam** (normal / safe message)\n\n"
        "The model uses **TF-IDF** + a trained classifier under the hood."
    )

    st.markdown("---")
    st.markdown("#### Tips")
    st.markdown(
        "- Try some obvious spam examples\n"
        "- Try your real messages\n"
        "- Compare probabilities"
    )

# ---------- Prediction logic & display ----------

if predict_clicked:
    if not sms_text.strip():
        st.warning("Please enter a message first.")
    else:
        # Transform text using TF-IDF vectorizer
        sample_tfidf = loaded_tfidf.transform([sms_text])

        # Get prediction (0 or 1)
        prediction = loaded_model.predict(sample_tfidf)[0]

        # Optional: probability (if the model supports predict_proba)
        spam_probability = None
        if hasattr(loaded_model, "predict_proba"):
            prob = loaded_model.predict_proba(sample_tfidf)[0]
            spam_probability = float(prob[1])  # class 1 = spam

        # Show result in a nice card style
        if prediction == 1:
            st.error("🚫 **Prediction: SPAM (1)**")
        else:
            st.success("✅ **Prediction: NOT SPAM (0)**")

        if spam_probability is not None:
            st.write(f"**Spam probability:** `{spam_probability * 100:.1f}%`")
            st.progress(spam_probability)

st.markdown(
    '<div class="footer-note">Built with Streamlit · ML model + TF-IDF Vectorizer</div>',
    unsafe_allow_html=True,
)
st.markdown("</div>", unsafe_allow_html=True)


