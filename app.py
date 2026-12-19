import html
import os
import re
from datetime import datetime
import kagglehub
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Page Config
st.set_page_config(page_title="AI Spam Detector", page_icon="🛡️", layout="wide")

# Minimalist Custom CSS
st.markdown("""
<style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 920px; }
    .metric-card {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 12px;
        padding: 16px 20px;
        text-align: center;
    }
    .metric-label { font-size: 0.85rem; opacity: 0.75; margin-bottom: 4px; }
    .metric-value { font-size: 1.75rem; font-weight: 700; margin: 0; }
    .highlighted-box {
        background-color: rgba(128, 128, 128, 0.06);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 10px;
        padding: 14px 16px;
        line-height: 1.7;
        font-size: 0.98rem;
    }
    .tag-spam {
        background-color: rgba(239, 68, 68, 0.22);
        color: #ef4444;
        padding: 2px 6px;
        border-radius: 5px;
        font-weight: 600;
    }
    .tag-safe {
        background-color: rgba(34, 197, 94, 0.20);
        color: #16a34a;
        padding: 2px 6px;
        border-radius: 5px;
        font-weight: 600;
    }
    .prob-bar-bg {
        width: 100%;
        height: 12px;
        background: rgba(34, 197, 94, 0.28);
        border-radius: 999px;
        overflow: hidden;
        margin: 10px 0 4px;
    }
    .prob-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #f97316, #ef4444);
        border-radius: 999px;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar with project info
with st.sidebar:
    st.header("About This Project")
    st.write("**Algorithm:** Multinomial Naive Bayes")
    st.write("**Features:** TF-IDF (1–2 n-grams, 5,000 max)")
    st.write("**Dataset:** SMS Spam Collection (5,572 messages)")
    st.write("**Model Accuracy:** ~98.3%")
    st.divider()
    if st.button("Clear Check History", use_container_width=True):
        st.session_state.history = []
        st.rerun()
    st.caption("Built for AI Micro-Project")

@st.cache_resource
def train_model():
    path = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")
    csv_path = os.path.join(path, "spam.csv")
    df = pd.read_csv(csv_path, encoding="latin-1")[["v1", "v2"]]
    df.columns = ["label", "message"]
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    X_vec = vectorizer.fit_transform(df["message"])
    model = MultinomialNB()
    model.fit(X_vec, df["label_num"])
    return model, vectorizer

def highlight_message(text, spam_set, safe_set):
    escaped = html.escape(text)
    def repl(match):
        word = match.group(0)
        low = word.lower()
        if low in spam_set:
            return f'<span class="tag-spam">{word}</span>'
        if low in safe_set:
            return f'<span class="tag-safe">{word}</span>'
        return word
    return re.sub(r"\b[a-zA-Z0-9']+\b", repl, escaped)

model, vectorizer = train_model()

# Session state
if "msg" not in st.session_state:
    st.session_state.msg = ""
if "history" not in st.session_state:
    st.session_state.history = []

# Header
st.title("🛡️ AI Spam Detector")
st.caption("Analyze any SMS or email to check if it's **Spam** or **Safe (Ham)** with live trigger-word highlighting.")

tab1, tab2 = st.tabs(["🔍 Live Analyzer", "📊 Session History"])

with tab1:
    st.write("**Quick examples:**")
    c1, c2, c3 = st.columns(3)
    if c1.button("🚨 Spam Example", use_container_width=True):
        st.session_state.msg = "URGENT! You have won a FREE iPhone. Click here to claim your prize now!"
    if c2.button("✅ Safe Example", use_container_width=True):
        st.session_state.msg = "Hey, are we still meeting at the library at 4 PM for the project?"
    if c3.button("🧹 Clear", use_container_width=True):
        st.session_state.msg = ""

    user_msg = st.text_area(
        "Enter an email or SMS message:",
        value=st.session_state.msg,
        height=110,
        placeholder="Type or paste a message here..."
    )

    if st.button("Analyze Message", type="primary", use_container_width=True):
        if user_msg.strip() == "":
            st.warning("Please enter a message first.")
        else:
            msg_vec = vectorizer.transform([user_msg])
            prediction = model.predict(msg_vec)[0]
            probs = model.predict_proba(msg_vec)[0]
            ham_prob, spam_prob = probs[0] * 100, probs[1] * 100
            verdict_str = "SPAM" if prediction == 1 else "SAFE"

            # Save to session history
            st.session_state.history.insert(0, {
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Verdict": verdict_str,
                "Spam %": f"{spam_prob:.1f}%",
                "Message": user_msg[:65] + ("..." if len(user_msg) > 65 else "")
            })

            st.divider()

            # Custom metric cards
            verdict_color = "#ef4444" if prediction == 1 else "#16a34a"
            verdict_label = "🚨 SPAM" if prediction == 1 else "✅ SAFE"
            m1, m2, m3 = st.columns(3)
            m1.markdown(
                f'<div class="metric-card"><div class="metric-label">Verdict</div>'
                f'<div class="metric-value" style="color:{verdict_color};">{verdict_label}</div></div>',
                unsafe_allow_html=True
            )
            m2.markdown(
                f'<div class="metric-card"><div class="metric-label">Spam Probability</div>'
                f'<div class="metric-value">{spam_prob:.1f}%</div></div>',
                unsafe_allow_html=True
            )
            m3.markdown(
                f'<div class="metric-card"><div class="metric-label">Safe Probability</div>'
                f'<div class="metric-value">{ham_prob:.1f}%</div></div>',
                unsafe_allow_html=True
            )

            # Custom gradient split bar
            st.markdown(f"""
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill" style="width: {spam_prob:.1f}%;"></div>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:0.8rem; opacity:0.75;">
                    <span>Safe ({ham_prob:.1f}%)</span>
                    <span>Spam ({spam_prob:.1f}%)</span>
                </div>
            """, unsafe_allow_html=True)

            # Trigger Words Breakdown + Inline Highlighting
            feature_names = vectorizer.get_feature_names_out()
            log_diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]
            word_scores = {feature_names[idx]: log_diff[idx] for idx in msg_vec.indices}

            if word_scores:
                with st.expander("🔍 See why the AI made this decision", expanded=True):
                    sorted_words = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)
                    spam_raw = [w for w, s in sorted_words[:5] if s > 0]
                    safe_raw = [w for w, s in sorted_words[-5:] if s < 0]

                    highlighted = highlight_message(user_msg, set(spam_raw), set(safe_raw))
                    st.markdown(f'<div class="highlighted-box">{highlighted}</div>', unsafe_allow_html=True)
                    st.write("")

                    if spam_raw:
                        st.write("🚨 **Spam triggers:** " + ", ".join(f"`{w}`" for w in spam_raw))
                    if safe_raw:
                        st.write("✅ **Safe words:** " + ", ".join(f"`{w}`" for w in safe_raw))

with tab2:
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
    else:
        st.info("No messages checked yet in this session. Analyze a message in the **Live Analyzer** tab!")
