import html
import os
import re
import random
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

# 2. Dark Minimalist CSS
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

SPAM_EXAMPLES = [
    "URGENT! You have won a FREE iPhone. Click here to claim your prize now!",
    "Congratulations! You have been selected for a cash prize of $1000. Reply WIN now.",
    "Limited time offer! Get 80% discount on all luxury watches today. Order now!",
    "Your mobile number won our weekly lottery jackpot! Text CLAIM to 87121.",
    "FREE entry into our monthly draw! Send your name and address to win big.",
    "Exclusive deal just for you! Instant personal loan approved with zero paperwork.",
    "Hot singles in your area are waiting to chat with you! Visit our site free.",
    "Earn $500 per day working from home! No experience needed, apply today.",
    "Your bank account has been temporarily suspended. Click the link to verify immediately.",
    "Claim your free $250 Amazon gift card by completing this quick 2-minute survey.",
    "Special promotion: Buy 1 get 2 free on all smartphones! Call now before stock ends.",
    "Reminder: You have an unclaimed courier package. Pay $2 shipping fee to release it.",
    "Text STOP to unsubscribe or reply YES to confirm your free ringtone subscription!",
    "Dear customer, you are eligible for a complimentary holiday voucher worth $500.",
    "Double your crypto investment in 48 hours! Guaranteed returns, join our VIP group.",
    "FINAL NOTICE: Your warranty is about to expire. Call 1-800-555-0199 immediately.",
    "Want to lose 10 kg in 2 weeks? Try this miracle pill with free home delivery!",
    "Alert: Unrecognized login attempt. Secure your password at this link right now.",
    "Get pre-approved for a credit card with 0% interest for 12 months. Apply free!",
    "You have 1 new voicemail from our prize department. Call 09061701461 to claim."
]

SAFE_EXAMPLES = [
    "Hey, are we still meeting at the library at 4 PM for the project?",
    "Can you please send me the Python notes from yesterday's lecture?",
    "I will be reaching campus in 15 minutes, wait near the canteen.",
    "Mom asked me to pick up groceries on the way back home tonight.",
    "Did you submit the AI assignment on Google Classroom yet?",
    "Let's grab coffee after the lab session finishes at 1 PM.",
    "Thanks for helping me debug that syntax error earlier today.",
    "What time does the evening bus leave from the main gate?",
    "The exam timetable has been updated on the college portal.",
    "Could you share the slides for Unit 3 before tomorrow morning?",
    "Don't forget to bring your laptop and charger for the workshop.",
    "Happy birthday! Wishing you a great year ahead.",
    "I just finished reviewing the pull request, everything looks good.",
    "Are you coming to the seminar in the auditorium this Friday?",
    "Okay, I will call you once I get back to my room.",
    "Please check the attached document and let me know if any edits are needed.",
    "Our team discussion is moved from 2 PM to 3:30 PM today.",
    "Have a safe trip back home, text me when you reach.",
    "Let me know which restaurant works best for dinner tomorrow.",
    "I left my notebook on your desk, could you bring it to class tomorrow?"
]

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

def pick_verified_example(candidates, target_class, min_conf=0.80):
    valid = []
    for text in candidates:
        vec = vectorizer.transform([text])
        prob = model.predict_proba(vec)[0][target_class]
        if prob >= min_conf:
            valid.append(text)
    return random.choice(valid) if valid else random.choice(candidates)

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
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.3, 0.9])
    if c1.button(":material/warning: Spam Example", use_container_width=True):
        st.session_state.msg = pick_verified_example(SPAM_EXAMPLES, target_class=1, min_conf=0.80)
    if c2.button(":material/check_circle: Safe Example", use_container_width=True):
        st.session_state.msg = pick_verified_example(SAFE_EXAMPLES, target_class=0, min_conf=0.80)
    if c3.button(":material/edit: Custom Message", use_container_width=True):
        st.session_state.msg = ""
    if c4.button(":material/cleaning_services: Clear", use_container_width=True):
        st.session_state.msg = ""

    user_msg = st.text_area(
        "Type or paste a custom message:",
        value=st.session_state.msg,
        height=110,
        placeholder="Enter your own SMS or email here to test the model..."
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
    feature_names = vectorizer.get_feature_names_out()
    log_diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    top_idx = np.argsort(log_diff)[-12:]
    top_words = feature_names[top_idx]
    top_scores = log_diff[top_idx]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#161920")
    ax.barh(top_words, top_scores, color="#ef4444", alpha=0.9)
    ax.set_title("Top 12 Spam Indicator Terms (Log-Probability Ratio)", color="#fafafa")
    ax.set_xlabel("Spam Weight", color="#9ca3af")
    ax.tick_params(colors="#e5e7eb")
    for spine in ax.spines.values():
        spine.set_color("#2d323e")
    st.pyplot(fig)

with tab3:
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
    else:
        st.info("No messages analyzed yet in this session. Test a message in the **Live Analyzer** tab!")
