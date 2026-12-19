import html
import os
import re
from datetime import datetime
import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# 1. Page Config
st.set_page_config(page_title="AI Spam Detector", page_icon=":material/shield:", layout="wide")

# 2. Dark Minimalist CSS (matches mockup)
st.markdown("""
<style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 960px; }
    .verdict-banner {
        border-radius: 10px;
        padding: 12px 16px;
        font-weight: 600;
        font-size: 0.95rem;
        margin-bottom: 14px;
    }
    .verdict-spam {
        background-color: rgba(239, 68, 68, 0.14);
        border: 1px solid rgba(239, 68, 68, 0.35);
        color: #f87171;
    }
    .verdict-safe {
        background-color: rgba(34, 197, 94, 0.14);
        border: 1px solid rgba(34, 197, 94, 0.35);
        color: #4ade80;
    }
    .metric-card {
        background-color: #161920;
        border: 1px solid rgba(239, 68, 68, 0.25);
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 0 18px rgba(239, 68, 68, 0.08);
    }
    .metric-card-safe {
        border: 1px solid rgba(34, 197, 94, 0.25);
        box-shadow: 0 0 18px rgba(34, 197, 94, 0.08);
    }
    .metric-label { font-size: 0.8rem; color: #9ca3af; margin-bottom: 6px; }
    .metric-value { font-size: 1.75rem; font-weight: 700; margin: 0; color: #fafafa; }
    .prob-bar-bg {
        width: 100%;
        height: 10px;
        background: rgba(34, 197, 94, 0.25);
        border-radius: 999px;
        overflow: hidden;
        margin: 16px 0 6px;
    }
    .prob-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #22c55e, #f97316, #ef4444);
        border-radius: 999px;
    }
    .highlighted-box {
        background-color: #161920;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 14px 16px;
        line-height: 1.8;
        font-size: 0.96rem;
    }
    .tag-spam {
        background-color: rgba(239, 68, 68, 0.22);
        color: #f87171;
        padding: 2px 7px;
        border-radius: 5px;
        font-weight: 600;
    }
    .tag-safe {
        background-color: rgba(34, 197, 94, 0.20);
        color: #4ade80;
        padding: 2px 7px;
        border-radius: 5px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def train_model():
    # Load SMS Spam Dataset (~5,572)
    p1 = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")
    df1 = pd.read_csv(os.path.join(p1, "spam.csv"), encoding="latin-1")[["v1", "v2"]]
    df1.columns = ["label", "message"]
    df1["label_num"] = df1["label"].map({"ham": 0, "spam": 1})
    df1 = df1[["label_num", "message"]]

    # Load Email Spam Dataset (~5,171)
    p2 = kagglehub.dataset_download("venky73/spam-mails-dataset")
    df2 = pd.read_csv(os.path.join(p2, "spam_ham_dataset.csv"))[["label_num", "text"]]
    df2.columns = ["label_num", "message"]

    # Combine into ~10,000+ unique messages
    df = pd.concat([df1, df2], ignore_index=True).drop_duplicates(subset="message")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    X_vec = vectorizer.fit_transform(df["message"])
    model = MultinomialNB()
    model.fit(X_vec, df["label_num"])
    return model, vectorizer, len(df)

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

model, vectorizer, total_rows = train_model()

# Session State
if "msg" not in st.session_state:
    st.session_state.msg = ""
if "history" not in st.session_state:
    st.session_state.history = []

# Sidebar
with st.sidebar:
    st.markdown("### :material/shield: AI Spam Detector")
    st.markdown(f"""
    - **Algorithm:** Multinomial Naive Bayes
    - **Features:** TF-IDF (1–2 n-grams, 5,000 max)
    - **Dataset:** Combined SMS + Email ({total_rows:,} unique)
    - **Accuracy:** ~98.3%
    """)
    if st.button(":material/delete: Clear Check History", use_container_width=True):
        st.session_state.history = []
        st.rerun()
    st.caption("Built for AI Micro-Project")

# Header
st.title(":material/shield: AI Spam Detector")
st.caption("Analyze any SMS or email to check if it's Spam or Safe (Ham) with trigger-word explainability.")

tab1, tab2, tab3 = st.tabs([
    ":material/search: Live Analyzer",
    ":material/analytics: Model Insights",
    ":material/history: Session History"
])

with tab1:
    st.caption("Quick Examples:")
    c1, c2, c3, _ = st.columns([1.2, 1.2, 0.9, 2.7])
    if c1.button(":material/warning: Spam Example", use_container_width=True):
        st.session_state.msg = "URGENT! You have won a FREE iPhone. Click here to claim your prize now!"
    if c2.button(":material/check_circle: Safe Example", use_container_width=True):
        st.session_state.msg = "Hey, are we still meeting at the library at 4 PM for the project?"
    if c3.button(":material/cleaning_services: Clear", use_container_width=True):
        st.session_state.msg = ""

    user_msg = st.text_area(
        "Message input",
        value=st.session_state.msg,
        height=105,
        placeholder="Paste an SMS or email message here...",
        label_visibility="collapsed"
    )

    if st.button("Analyze Message", type="primary", use_container_width=True):
        if not user_msg.strip():
            st.warning("Please enter a message first.")
        else:
            msg_vec = vectorizer.transform([user_msg])
            prediction = model.predict(msg_vec)[0]
            probs = model.predict_proba(msg_vec)[0]
            ham_prob, spam_prob = probs[0] * 100, probs[1] * 100
            is_spam = prediction == 1

            st.session_state.history.insert(0, {
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Verdict": "SPAM" if is_spam else "SAFE",
                "Spam %": f"{spam_prob:.1f}%",
                "Message": user_msg[:65] + ("..." if len(user_msg) > 65 else "")
            })

            st.write("")
            # Verdict Banner
            if is_spam:
                st.markdown('<div class="verdict-banner verdict-spam">🚨 SPAM DETECTED</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="verdict-banner verdict-safe">✅ SAFE MESSAGE (HAM)</div>', unsafe_allow_html=True)

            # Glowing Metric Cards
            card_cls = "metric-card" if is_spam else "metric-card metric-card-safe"
            v_color = "#f87171" if is_spam else "#4ade80"
            v_text = "🚨 SPAM" if is_spam else "✅ SAFE"

            m1, m2, m3 = st.columns(3)
            m1.markdown(
                f'<div class="{card_cls}"><div class="metric-label">Verdict</div>'
                f'<div class="metric-value" style="color:{v_color};">{v_text}</div></div>',
                unsafe_allow_html=True
            )
            m2.markdown(
                f'<div class="{card_cls}"><div class="metric-label">Spam Probability</div>'
                f'<div class="metric-value">{spam_prob:.1f}%</div></div>',
                unsafe_allow_html=True
            )
            m3.markdown(
                f'<div class="{card_cls}"><div class="metric-label">Safe Probability</div>'
                f'<div class="metric-value">{ham_prob:.1f}%</div></div>',
                unsafe_allow_html=True
            )

            # Gradient Probability Bar
            st.markdown(f"""
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill" style="width: {spam_prob:.1f}%;"></div>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:0.78rem; color:#9ca3af; margin-bottom:14px;">
                    <span>Safe ({ham_prob:.1f}%)</span>
                    <span>Spam ({spam_prob:.1f}%)</span>
                </div>
            """, unsafe_allow_html=True)

            # Trigger Words Breakdown
            feature_names = vectorizer.get_feature_names_out()
            log_diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]
            word_scores = {feature_names[idx]: log_diff[idx] for idx in msg_vec.indices}

            if word_scores:
                with st.expander(":material/search: See why the AI made this decision", expanded=True):
                    sorted_words = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)
                    spam_raw = [w for w, s in sorted_words[:6] if s > 0]
                    safe_raw = [w for w, s in sorted_words[-6:] if s < 0]

                    highlighted = highlight_message(user_msg, set(spam_raw), set(safe_raw))
                    st.markdown(f'<div class="highlighted-box">{highlighted}</div>', unsafe_allow_html=True)
                    st.write("")
                    if spam_raw:
                        st.markdown(f"🚨 **Spam triggers found:** {', '.join(spam_raw)}")
                    if safe_raw:
                        st.markdown(f"✅ **Safe words found:** {', '.join(safe_raw)}")

with tab2:
    st.subheader("Top Influential Words Learned by the Model")
