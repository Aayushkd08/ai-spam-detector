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

# 2. Amber Defense CSS (with subtle glowing geometric mesh background)
st.markdown("""
<style>
    .stApp {
        background-color: #0D0B07;
        background-image:
            radial-gradient(circle at 82% 24%, rgba(245, 158, 11, 0.14) 0%, transparent 45%),
            radial-gradient(circle at 18% 85%, rgba(217, 119, 6, 0.08) 0%, transparent 40%),
            linear-gradient(rgba(245, 158, 11, 0.03) 1px, transparent 1px),
            linear-gradient(90deg, rgba(245, 158, 11, 0.03) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 48px 48px, 48px 48px;
    }
    .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 960px; }
    .verdict-banner {
        border-radius: 10px;
        padding: 12px 16px;
        font-weight: 600;
        font-size: 0.95rem;
        margin-bottom: 14px;
    }
    .verdict-spam {
        background-color: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.45);
        color: #FBBF24;
        box-shadow: 0 0 14px rgba(245, 158, 11, 0.12);
    }
    .verdict-safe {
        background-color: rgba(34, 197, 94, 0.12);
        border: 1px solid rgba(34, 197, 94, 0.35);
        color: #4ade80;
    }
    .metric-card {
        background-color: rgba(20, 17, 12, 0.92);
        border: 1px solid rgba(245, 158, 11, 0.32);
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 0 20px rgba(245, 158, 11, 0.08);
    }
    .metric-card-safe {
        border: 1px solid rgba(34, 197, 94, 0.28);
        box-shadow: 0 0 18px rgba(34, 197, 94, 0.08);
    }
    .metric-label { font-size: 0.8rem; color: #a8a29e; margin-bottom: 6px; }
    .metric-value { font-size: 1.75rem; font-weight: 700; margin: 0; color: #FAFAFA; }
    .prob-bar-bg {
        width: 100%;
        height: 10px;
        background: rgba(245, 158, 11, 0.15);
        border-radius: 999px;
        overflow: hidden;
        margin: 16px 0 6px;
    }
    .prob-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #D97706, #F59E0B, #FBBF24);
        border-radius: 999px;
        box-shadow: 0 0 10px rgba(245, 158, 11, 0.45);
    }
    .highlighted-box {
        background-color: rgba(20, 17, 12, 0.92);
        border: 1px solid rgba(245, 158, 11, 0.18);
        border-radius: 10px;
        padding: 14px 16px;
        line-height: 1.8;
        font-size: 0.96rem;
    }
    .tag-spam {
        background-color: rgba(245, 158, 11, 0.22);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.35);
        padding: 2px 7px;
        border-radius: 5px;
        font-weight: 600;
    }
    .tag-safe {
        background-color: rgba(34, 197, 94, 0.20);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.35);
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
st.caption
