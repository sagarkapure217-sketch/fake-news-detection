"""
app.py
======
Streamlit UI for Fake News Detection.

Usage
-----
    streamlit run app.py

Requirements
------------
    Train the model first:  python train.py
"""

import os
import sys
import time

import streamlit as st

# ── Page config (MUST be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Ensure we can import project modules regardless of CWD ───────────────────
sys.path.insert(0, os.path.dirname(__file__))

from preprocess import clean_text
from train import load_artefacts

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}

/* ── Dark gradient background ── */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #141432 40%, #1a1a2e 100%);
    min-height: 100vh;
}

/* ── Hero header ── */
.hero-header {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
}
.hero-title {
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -1px;
    margin-bottom: 0.4rem;
}
.hero-subtitle {
    color: #94a3b8;
    font-size: 1.05rem;
    font-weight: 400;
    letter-spacing: 0.5px;
}

/* ── Glassmorphism card ── */
.glass-card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 20px;
    padding: 2rem 2rem 1.5rem;
    backdrop-filter: blur(12px);
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
}

/* ── Section label ── */
.section-label {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #818cf8;
    margin-bottom: 0.6rem;
}

/* ── Text area override ── */
.stTextArea textarea {
    background: rgba(15, 12, 41, 0.6) !important;
    border: 1px solid rgba(167, 139, 250, 0.25) !important;
    border-radius: 14px !important;
    color: #e2e8f0 !important;
    font-size: 0.97rem !important;
    line-height: 1.65 !important;
    transition: border-color 0.25s;
}
.stTextArea textarea:focus {
    border-color: rgba(167, 139, 250, 0.7) !important;
    box-shadow: 0 0 0 3px rgba(167, 139, 250, 0.12) !important;
}

/* ── Button ── */
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #7c3aed 0%, #4f46e5 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 0.85rem 1.5rem !important;
    font-size: 1.05rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.3px !important;
    transition: opacity 0.2s, transform 0.15s !important;
    box-shadow: 0 4px 20px rgba(124, 58, 237, 0.45) !important;
}
.stButton > button:hover {
    opacity: 0.92 !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 28px rgba(124, 58, 237, 0.55) !important;
}

/* ── Result badges ── */
.result-fake {
    background: linear-gradient(135deg, #7f1d1d, #991b1b);
    border: 1px solid #f87171;
    border-radius: 16px;
    padding: 1.6rem 2rem;
    text-align: center;
    animation: fadeSlideUp 0.4s ease;
}
.result-real {
    background: linear-gradient(135deg, #064e3b, #065f46);
    border: 1px solid #34d399;
    border-radius: 16px;
    padding: 1.6rem 2rem;
    text-align: center;
    animation: fadeSlideUp 0.4s ease;
}
.result-icon  { font-size: 3.2rem; margin-bottom: 0.4rem; }
.result-label {
    font-size: 1.9rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    margin-bottom: 0.3rem;
}
.result-label-fake { color: #fca5a5; }
.result-label-real { color: #6ee7b7; }
.result-sub   { font-size: 0.95rem; color: #cbd5e1; }

/* ── Confidence bar ── */
.conf-bar-wrap {
    background: rgba(255,255,255,0.07);
    border-radius: 99px;
    height: 10px;
    margin: 0.6rem 0 0.3rem;
    overflow: hidden;
}
.conf-bar-fill-fake {
    background: linear-gradient(90deg, #f87171, #ef4444);
    height: 100%;
    border-radius: 99px;
    transition: width 0.7s ease;
}
.conf-bar-fill-real {
    background: linear-gradient(90deg, #34d399, #10b981);
    height: 100%;
    border-radius: 99px;
    transition: width 0.7s ease;
}
.conf-text {
    font-size: 0.88rem;
    color: #94a3b8;
    text-align: right;
}

/* ── Stats row ── */
.stats-row {
    display: flex;
    gap: 1rem;
    margin-top: 1.2rem;
}
.stat-pill {
    flex: 1;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 0.8rem 0.6rem;
    text-align: center;
}
.stat-value {
    font-size: 1.4rem;
    font-weight: 700;
    color: #a78bfa;
}
.stat-label {
    font-size: 0.7rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 0.15rem;
}

/* ── Info chips ── */
.chip-row { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 1rem; }
.chip {
    background: rgba(167,139,250,0.12);
    border: 1px solid rgba(167,139,250,0.25);
    border-radius: 99px;
    padding: 0.3rem 0.9rem;
    font-size: 0.78rem;
    color: #a78bfa;
    font-weight: 500;
}

/* ── Footer ── */
.footer {
    text-align: center;
    padding: 2rem 0 1rem;
    color: #475569;
    font-size: 0.82rem;
}

/* ── Animation ── */
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(18px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ── Hide Streamlit branding ── */
#MainMenu, footer, header { visibility: hidden; }
</style>
""",
    unsafe_allow_html=True,
)

# ── Load model (cached) ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_model():
    return load_artefacts()


# ── Hero section ─────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="hero-header">
    <div class="hero-title">🔍 Fake News Detector</div>
    <div class="hero-subtitle">
        NLP-powered · Logistic Regression · TF-IDF · Trained on 44k+ Articles
    </div>
    <div class="chip-row" style="justify-content:center; margin-top:0.9rem;">
        <span class="chip">Scikit-learn</span>
        <span class="chip">NLTK</span>
        <span class="chip">TF-IDF</span>
        <span class="chip">Logistic Regression</span>
        <span class="chip">Streamlit</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# ── Model load / error handling ───────────────────────────────────────────────
try:
    with st.spinner("Loading model ..."):
        model, tfidf = get_model()
    model_loaded = True
except FileNotFoundError as exc:
    st.error(
        "Model not found. Please run `python train.py` first, then refresh this page.",
        icon="🚨",
    )
    model_loaded = False

# ── Session state initialisation ─────────────────────────────────────────────
# input_key is incremented on clear to force Streamlit to mount a fresh widget
if "input_key" not in st.session_state:
    st.session_state.input_key = 0

def _clear_input():
    """Callback: bump the key so text_area resets to empty."""
    st.session_state.input_key += 1

# ── Input card ────────────────────────────────────────────────────────────────
st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.markdown('<div class="section-label">📰 Paste News Article</div>', unsafe_allow_html=True)

# Dynamic key resets the widget to empty whenever _clear_input() is called
news_input = st.text_area(
    label="news_article",
    label_visibility="collapsed",
    placeholder=(
        "Paste a news article or headline here...\n\n"
        "Example: Scientists discover that drinking coffee every morning "
        "can increase lifespan by 20 years, according to a new Harvard study."
    ),
    height=220,
    key=f"news_input_{st.session_state.input_key}",
)

col_btn, col_clear = st.columns([4, 1])
with col_btn:
    analyse_btn = st.button(
        "Analyse Article",
        use_container_width=True,
        disabled=not model_loaded,
    )
with col_clear:
    # on_click fires the callback BEFORE the next script run — no rerun error
    st.button(
        "Clear",
        use_container_width=True,
        help="Clear the input box",
        on_click=_clear_input,
    )

st.markdown("</div>", unsafe_allow_html=True)

# ── Prediction ────────────────────────────────────────────────────────────────
if analyse_btn:
    raw_text = news_input.strip()

    if not raw_text:
        st.warning("Please paste a news article before clicking **Analyse**.", icon="✏️")
    elif len(raw_text.split()) < 5:
        st.warning(
            "The text is too short for reliable analysis. "
            "Please provide at least a few sentences.",
            icon="📏",
        )
    else:
        with st.spinner("Analysing … crunching numbers 🤖"):
            time.sleep(0.4)   # slight delay for UX

            cleaned    = clean_text(raw_text)
            vec        = tfidf.transform([cleaned])
            prediction = model.predict(vec)[0]
            proba      = model.predict_proba(vec)[0]   # [P(REAL), P(FAKE)]

            label       = "FAKE" if prediction == 1 else "REAL"
            confidence  = float(proba[prediction]) * 100
            real_conf   = float(proba[0]) * 100
            fake_conf   = float(proba[1]) * 100
            word_count  = len(raw_text.split())
            clean_words = len(cleaned.split())

        # ── Result badge ─────────────────────────────────────────────────────
        if label == "FAKE":
            st.markdown(
                f"""
<div class="result-fake">
    <div class="result-icon">🚨</div>
    <div class="result-label result-label-fake">FAKE NEWS</div>
    <div class="result-sub">This article is likely <strong>fabricated or misleading</strong>.</div>
    <div class="conf-bar-wrap" style="margin-top:1rem;">
        <div class="conf-bar-fill-fake" style="width:{fake_conf:.1f}%;"></div>
    </div>
    <div class="conf-text">Confidence: <strong>{confidence:.1f}%</strong></div>
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
<div class="result-real">
    <div class="result-icon">✅</div>
    <div class="result-label result-label-real">REAL NEWS</div>
    <div class="result-sub">This article appears to be <strong>credible and factual</strong>.</div>
    <div class="conf-bar-wrap" style="margin-top:1rem;">
        <div class="conf-bar-fill-real" style="width:{real_conf:.1f}%;"></div>
    </div>
    <div class="conf-text">Confidence: <strong>{confidence:.1f}%</strong></div>
</div>
""",
                unsafe_allow_html=True,
            )

        # ── Stats row ─────────────────────────────────────────────────────────
        st.markdown(
            f"""
<div class="stats-row">
    <div class="stat-pill">
        <div class="stat-value">{confidence:.1f}%</div>
        <div class="stat-label">Confidence</div>
    </div>
    <div class="stat-pill">
        <div class="stat-value">{real_conf:.1f}%</div>
        <div class="stat-label">Real Prob.</div>
    </div>
    <div class="stat-pill">
        <div class="stat-value">{fake_conf:.1f}%</div>
        <div class="stat-label">Fake Prob.</div>
    </div>
    <div class="stat-pill">
        <div class="stat-value">{word_count}</div>
        <div class="stat-label">Words</div>
    </div>
    <div class="stat-pill">
        <div class="stat-value">{clean_words}</div>
        <div class="stat-label">Features</div>
    </div>
</div>
""",
            unsafe_allow_html=True,
        )

        # ── Disclaimer ────────────────────────────────────────────────────────
        st.info(
            "⚠️ **Disclaimer:** This tool uses a machine learning model and is not 100% accurate. "
            "Always cross-check news with trusted sources.",
            icon="ℹ️",
        )

# ── How it works ─────────────────────────────────────────────────────────────
with st.expander("⚙️  How it works", expanded=False):
    st.markdown(
        """
**Pipeline overview:**

| Step | Description |
|------|-------------|
| 1️⃣  Text Input | User pastes a raw news article |
| 2️⃣  Preprocessing | Lowercase → Remove URLs/HTML → Strip punctuation → Tokenise → Remove stopwords |
| 3️⃣  TF-IDF | Convert cleaned text to a 50,000-feature numerical vector (unigrams + bigrams) |
| 4️⃣  Logistic Regression | Trained on 44,898 Fake + Real articles; predicts FAKE (1) or REAL (0) |
| 5️⃣  Confidence | `predict_proba()` returns class probabilities — shown as the confidence score |

**Dataset:** [Fake and Real News Dataset](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset) — Clément Bisaillon (Kaggle)  
**Model accuracy:** ~98–99% on the test set.
"""
    )

# ── Model performance ─────────────────────────────────────────────────────────
with st.expander("📊  Model Performance", expanded=False):
    cols = st.columns(4)
    metrics = {
        "Accuracy" : ("~98.7%", "🎯"),
        "Precision": ("~98.9%", "🔬"),
        "Recall"   : ("~98.6%", "📡"),
        "F1 Score" : ("~98.7%", "⚖️"),
    }
    for col, (name, (val, icon)) in zip(cols, metrics.items()):
        with col:
            st.metric(label=f"{icon} {name}", value=val)
    st.caption("Metrics computed on a 20% held-out test split.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="footer">
    Built with ❤️ using Python · Scikit-learn · NLTK · Streamlit<br>
    For educational purposes only · Not a substitute for professional fact-checking
</div>
""",
    unsafe_allow_html=True,
)
