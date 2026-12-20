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
from sklearn.naive_bayes impor# ==============================================================================
# AI SPAM DETECTOR - Streamlit Web App
# Tech Stack: Python, Streamlit (UI), Pandas (data), Scikit-learn (ML), Matplotlib (charts)
# Theme: Amber Defense (with inline SVG neural-network mesh background)
# ==============================================================================

# --- STANDARD PYTHON LIBRARIES ---
import html                      # Escapes special HTML characters (<, >, &) to prevent breaking the webpage
import os                        # Helps build file paths that work on Windows, Mac, and Linux
import re                        # Regular Expressions: used to find and replace individual words in text
import random                    # Lets us randomly pick sample messages from our lists
from datetime import datetime    # Gets the current time (HH:MM:SS) for the Session History table

# --- THIRD-PARTY LIBRARIES (Installed via requirements.txt) ---
import kagglehub                 # Downloads public datasets directly from Kaggle automatically
import pandas as pd              # Handles tabular data (like Excel spreadsheets) using DataFrames
import numpy as np               # Fast numerical operations (used here to sort word importance scores)
import matplotlib.pyplot as plt  # Creates the horizontal bar charts & confusion matrix
import streamlit as st           # Turns this Python script into an interactive web app

# --- MACHINE LEARNING TOOLS (from Scikit-learn) ---
from sklearn.feature_extraction.text import TfidfVectorizer  # Converts text into numbers the AI can understand
from sklearn.naive_bayes import MultinomialNB                # The classification algorithm (Naive Bayes)
from sklearn.model_selection import train_test_split         # Splits data into training and testing sets
from sklearn.metrics import (                                # Evaluation metrics for classification
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==============================================================================
# 1. PAGE CONFIGURATION
# Must be the very first Streamlit command in the script.
# Sets the browser tab title, tab icon, and uses full-width layout.
# ==============================================================================
st.set_page_config(
    page_title="AI Spam Detector",
    page_icon=":material/shield:",
    layout="wide"
)


# ==============================================================================
# 2. CUSTOM CSS STYLING ("Amber Defense" Theme)
# Injects CSS inside <style>...</style> tags using st.markdown(..., unsafe_allow_html=True).
# Uses an inline SVG data URI to draw the glowing amber neural-network mesh
# in the background without needing any external image files or URLs.
# ==============================================================================
st.markdown("""
<style>
    /* Main app background with real Amber Defense SVG neural-network mesh */
    .stApp {
        background-color: #0D0B07;
        background-image:
            radial-gradient(circle at 80% 25%, rgba(245, 158, 11, 0.20) 0%, transparent 48%),
            radial-gradient(circle at 18% 82%, rgba(217, 119, 6, 0.12) 0%, transparent 42%),
            url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='600' height='600' viewBox='0 0 600 600'%3E%3Cg stroke='%23F59E0B' stroke-opacity='0.22' stroke-width='1'%3E%3Cline x1='80' y1='60' x2='210' y2='140'/%3E%3Cline x1='210' y1='140' x2='360' y2='80'/%3E%3Cline x1='360' y1='80' x2='520' y2='170'/%3E%3Cline x1='210' y1='140' x2='170' y2='290'/%3E%3Cline x1='170' y1='290' x2='340' y2='260'/%3E%3Cline x1='340' y1='260' x2='360' y2='80'/%3E%3Cline x1='340' y1='260' x2='520' y2='170'/%3E%3Cline x1='340' y1='260' x2='470' y2='390'/%3E%3Cline x1='170' y1='290' x2='70' y2='430'/%3E%3Cline x1='70' y1='430' x2='260' y2='470'/%3E%3Cline x1='260' y1='470' x2='340' y2='260'/%3E%3Cline x1='260' y1='470' x2='470' y2='390'/%3E%3Cline x1='470' y1='390' x2='560' y2='520'/%3E%3Cline x1='260' y1='470' x2='360' y2='570'/%3E%3C/g%3E%3Cg fill='%23FBBF24' fill-opacity='0.55'%3E%3Ccircle cx='80' cy='60' r='3'/%3E%3Ccircle cx='210' cy='140' r='4.5'/%3E%3Ccircle cx='360' cy='80' r='3.5'/%3E%3Ccircle cx='520' cy='170' r='4'/%3E%3Ccircle cx='170' cy='290' r='3'/%3E%3Ccircle cx='340' cy='260' r='5'/%3E%3Ccircle cx='470' cy='390' r='3.5'/%3E%3Ccircle cx='70' cy='430' r='3'/%3E%3Ccircle cx='260' cy='470' r='4'/%3E%3Ccircle cx='560' cy='520' r='3'/%3E%3Ccircle cx='360' cy='570' r='3'/%3E%3C/g%3E%3C/svg%3E");
        background-size: 100% 100%, 100% 100%, 600px 600px;
        background-attachment: fixed;
    }

    /* Limits the max width of the content so it stays centered and readable */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 960px;
    }

    /* Warm amber-glow borders on Quick Example buttons */
    div.stButton > button {
        background-color: rgba(20, 17, 12, 0.85) !important;
        border: 1px solid rgba(245, 158, 11, 0.28) !important;
        border-radius: 10px !important;
        color: #FAFAFA !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:hover {
        border-color: #F59E0B !important;
        box-shadow: 0 0 14px rgba(245, 158, 11, 0.25) !important;
    }

    /* Primary action button ("Analyze Message") styled as a glowing amber gradient */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #D97706, #F59E0B) !important;
        border: none !important;
        color: #0D0B07 !important;
        font-weight: 700 !important;
        box-shadow: 0 0 20px rgba(245, 158, 11, 0.35) !important;
    }

    /* Text input area styled to match dark obsidian surface */
    textarea {
        background-color: rgba(20, 17, 12, 0.88) !important;
        border: 1px solid rgba(245, 158, 11, 0.25) !important;
        border-radius: 10px !important;
    }

    /* Sidebar dark charcoal background with subtle amber border */
    section[data-testid="stSidebar"] {
        background-color: rgba(16, 13, 9, 0.96) !important;
        border-right: 1px solid rgba(245, 158, 11, 0.16) !important;
    }

    /* Base style for the top result banner ("SPAM DETECTED" or "SAFE MESSAGE") */
    .verdict-banner {
        border-radius: 10px;
        padding: 12px 16px;
        font-weight: 600;
        font-size: 0.95rem;
        margin-bottom: 14px;
    }

    /* Amber glow styling when the message is classified as SPAM */
    .verdict-spam {
        background-color: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.45);
        color: #FBBF24;
        box-shadow: 0 0 16px rgba(245, 158, 11, 0.15);
    }

    /* Green styling when the message is classified as SAFE (HAM) */
    .verdict-safe {
        background-color: rgba(34, 197, 94, 0.12);
        border: 1px solid rgba(34, 197, 94, 0.35);
        color: #4ade80;
    }

    /* Rounded metric cards for Verdict, Spam %, Safe %, and Evaluation Metrics */
    .metric-card {
        background-color: rgba(20, 17, 12, 0.92);
        border: 1px solid rgba(245, 158, 11, 0.35);
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 0 22px rgba(245, 158, 11, 0.12);
    }

    /* Overrides card border color to green if the message is SAFE */
    .metric-card-safe {
        border: 1px solid rgba(34, 197, 94, 0.30);
        box-shadow: 0 0 18px rgba(34, 197, 94, 0.10);
    }

    .metric-label { font-size: 0.8rem; color: #a8a29e; margin-bottom: 6px; }
    .metric-value { font-size: 1.75rem; font-weight: 700; margin: 0; color: #FAFAFA; }

    /* Background track of the horizontal probability bar */
    .prob-bar-bg {
        width: 100%;
        height: 10px;
        background: rgba(245, 158, 11, 0.15);
        border-radius: 999px;
        overflow: hidden;
        margin: 16px 0 6px;
    }

    /* Filled portion of the bar (width is set dynamically using Python) */
    .prob-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #D97706, #F59E0B, #FBBF24);
        border-radius: 999px;
        box-shadow: 0 0 12px rgba(245, 158, 11, 0.50);
    }

    /* Container box that displays the user's message with highlighted trigger words */
    .highlighted-box {
        background-color: rgba(20, 17, 12, 0.92);
        border: 1px solid rgba(245, 158, 11, 0.22);
        border-radius: 10px;
        padding: 14px 16px;
        line-height: 1.8;
        font-size: 0.96rem;
    }

    /* Highlight badge for words that pushed the AI toward SPAM */
    .tag-spam {
        background-color: rgba(245, 158, 11, 0.22);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.40);
        padding: 2px 7px;
        border-radius: 5px;
        font-weight: 600;
    }

    /* Highlight badge for words that pushed the AI toward SAFE */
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


# ==============================================================================
# 3. SAMPLE MESSAGES FOR QUICK TESTING (30 Clean Spam / 30 Clean Safe)
# Includes both obvious (95%+) and borderline (75%–95%) examples.
# ==============================================================================
SPAM_EXAMPLES = [
    # --- High-Confidence Spam (Classic Prize / Lottery / Urgent Scams) ---
    "URGENT! You have won a FREE iPhone. Click here to claim your prize now!",
    "Congratulations! You have been selected for a cash prize of $1000. Reply WIN now.",
    "Limited time offer! Get 80% discount on all luxury watches today. Order now!",
    "Your mobile number won our weekly lottery jackpot! Text CLAIM to 87121.",
    "FREE entry into our monthly draw! Send your name and address to win big.",
    "Exclusive deal just for you! Instant personal loan approved with zero paperwork.",
    "Earn $500 per day working from home! No experience needed, apply today.",
    "Your bank account has been temporarily suspended. Click the link to verify immediately.",
    "Claim your free $250 Amazon gift card by completing this quick 2-minute survey.",
    "Special promotion: Buy 1 get 2 free on all smartphones! Call now before stock ends.",
    "Reminder: You have an unclaimed courier package. Pay $2 shipping fee to release it.",
    "Text STOP to unsubscribe or reply YES to confirm your free ringtone subscription!",
    "Dear customer, you are eligible for a complimentary holiday voucher worth $500.",
    "FINAL NOTICE: Your warranty is about to expire. Call 1-800-555-0199 immediately.",
    "Get pre-approved for a credit card with 0% interest for 12 months. Apply free!",
    "You have 1 new voicemail from our prize department. Call 09061701461 to claim.",
    "Double your investment in 48 hours! Guaranteed returns, join our VIP group now.",
    "Alert: Unrecognized login attempt. Secure your password at this link right now.",
    # --- Subtle / Borderline Spam (Great for testing 75%–95% & the threshold slider) ---
    "Flash sale ends tonight! Grab up to 60% off on selected items before midnight.",
    "Hi! You've been shortlisted for a part-time online role. Message us for details.",
    "We noticed you left items in your cart. Complete your order now for free shipping!",
    "Exclusive membership invite: Unlock premium discounts and bonus rewards today.",
    "Your reward points are expiring soon. Visit our portal to redeem your gift voucher.",
    "Quick reminder to confirm your subscription renewal so you don't lose access.",
    "Special weekend offer for our loyal subscribers—tap to view your mystery coupon.",
    "Congratulations! Your feedback entered you into our monthly electronics giveaway.",
    "Important update regarding your account billing. Please review your invoice link.",
    "Need extra cash this month? Check your instant pre-qualified offer in 60 seconds.",
    "Save big on your next trip! Book early and enjoy complimentary lounge access.",
    "You've received a special referral bonus! Share your link to earn extra credits."
]

SAFE_EXAMPLES = [
    # --- Everyday Campus / Work / Personal Messages ---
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
    "I left my notebook on your desk, could you bring it to class tomorrow?",
    # --- Slightly Formal / Notice-Style Safe Messages (75%–95% range) ---
    "Reminder: The library books are due back by Friday afternoon.",
    "Your order from the campus bookstore is ready for pickup at the counter.",
    "Hi team, please update the shared spreadsheet with your progress before 6 PM.",
    "Good news! The hackathon registration deadline has been extended to Sunday.",
    "Your lab report has been graded. Check the portal for your score and feedback.",
    "Thanks for signing up for the coding club meetup this Saturday at 10 AM.",
    "Could you confirm if you'll be joining the online study session tonight?",
    "Here is the meeting link for our project review call tomorrow morning.",
    "Just letting you know that the free workshop seats are filling up fast.",
    "Your seat for the seminar is confirmed. Please arrive 10 minutes early."
]


# ==============================================================================
# 4. MACHINE LEARNING TRAINING & EVALUATION FUNCTION
# @st.cache_resource tells Streamlit: "Run this ONCE and save the trained model
# in memory." Without it, the app would re-download data and re-train on every click!
# ==============================================================================
@st.cache_resource
def train_model():
    # --- Step A: Load SMS Spam Dataset (~5,572 messages) ---
    p1 = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")
    df1 = pd.read_csv(os.path.join(p1, "spam.csv"), encoding="latin-1")[["v1", "v2"]]
    df1.columns = ["label", "message"]
    df1["label_num"] = df1["label"].map({"ham": 0, "spam": 1})
    df1 = df1[["label_num", "message"]]

    # --- Step B: Load Email Spam Dataset (~5,171 emails) ---
    p2 = kagglehub.dataset_download("venky73/spam-mails-dataset")
    df2 = pd.read_csv(os.path.join(p2, "spam_ham_dataset.csv"))[["label_num", "text"]]
    df2.columns = ["label_num", "message"]

    # --- Step C: Combine both datasets and remove duplicate messages ---
    df = pd.concat([df1, df2], ignore_index=True).drop_duplicates(subset="message")

    # --- Step D: Split 80% Train / 20% Test for Real Evaluation Metrics ---
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"],
        df["label_num"],
        test_size=0.2,
        random_state=42,
        stratify=df["label_num"]
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    eval_model = MultinomialNB()
    eval_model.fit(X_train_vec, y_train)
    y_pred = eval_model.predict(X_test_vec)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred) * 100,
        "precision": precision_score(y_test, y_pred) * 100,
        "recall": recall_score(y_test, y_pred) * 100,
        "f1": f1_score(y_test, y_pred) * 100,
        "cm": confusion_matrix(y_test, y_pred),
        "test_size": len(y_test)
    }

    # --- Step E: Re-train final model on 100% of data for live predictions ---
    X_full_vec = vectorizer.fit_transform(df["message"])
    model = MultinomialNB()
    model.fit(X_full_vec, df["label_num"])

    return model, vectorizer, len(df), metrics


# ==============================================================================
# 5. HELPER FUNCTIONS
# ==============================================================================

def pick_verified_example(candidates, target_class, min_conf=0.75):
    """
    Loops through a list of sample messages and filters for ones that our
    trained model predicts as `target_class` (0=Safe, 1=Spam) with at least
    `min_conf` confidence (75%), then returns one at random.
    """
    valid = []
    for text in candidates:
        vec = vectorizer.transform([text])
        prob = model.predict_proba(vec)[0][target_class]
        if prob >= min_conf:
            valid.append(text)
    return random.choice(valid) if valid else random.choice(candidates)


def highlight_message(text, spam_set, safe_set):
    """
    Wraps spam-trigger words in amber HTML <span> tags and safe words in green
    HTML <span> tags so they stand out visually inside the message.
    """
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


# Run (or load from cache) our trained model & real metrics right when the app starts
model, vectorizer, total_rows, metrics = train_model()


# ==============================================================================
# 6. SESSION STATE
# ==============================================================================
if "msg" not in st.session_state:
    st.session_state.msg = ""
if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "feedback" not in st.session_state:
    st.session_state.feedback = {"correct": 0, "wrong": 0}


# ==============================================================================
# 7. SIDEBAR (Left Panel)
# ==============================================================================
with st.sidebar:
    st.markdown("### :material/shield: AI Spam Detector")
    st.markdown(f"""
- **Algorithm:** Multinomial Naive Bayes
- **Features:** TF-IDF (1–2 n-grams, 5,000 max)
- **Dataset:** Combined SMS + Email ({total_rows:,} unique)
- **Accuracy:** {metrics['accuracy']:.2f}% (test split)
    """)

    # --- Interactive Spam Sensitivity Slider ---
    st.divider()
    spam_threshold = st.slider(
        "Spam Threshold",
        min_value=0.20,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Messages with Spam probability ≥ this value are flagged as SPAM."
    )

    # --- Live User-Verified Accuracy Counter ---
    total_fb = st.session_state.feedback["correct"] + st.session_state.feedback["wrong"]
    if total_fb > 0:
        acc_pct = (st.session_state.feedback["correct"] / total_fb) * 100
        st.caption(f"User-verified accuracy: **{acc_pct:.0f}%** ({st.session_state.feedback['correct']}/{total_fb})")

    if st.button(":material/delete: Clear Check History", use_container_width=True):
        st.session_state.history = []
        st.rerun()
    st.caption("Built for AI Micro-Project")


# ==============================================================================
# 8. MAIN HEADER & NAVIGATION TABS
# ==============================================================================
st.title(":material/shield: AI Spam Detector")
st.caption("Analyze any SMS or email to check if it's Spam or Safe (Ham) with trigger-word explainability.")

tab1, tab2, tab3 = st.tabs([
    ":material/search: Live Analyzer",
    ":material/analytics: Model Insights",
    ":material/history: Session History"
])


# ==============================================================================
# TAB 1: LIVE ANALYZER (Input, Prediction, Threshold, Feedback, Word Chart)
# ==============================================================================
with tab1:
    st.caption("Quick Examples:")
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.3, 0.9])

    if c1.button(":material/warning: Spam Example", use_container_width=True):
        st.session_state.msg = pick_verified_example(SPAM_EXAMPLES, target_class=1, min_conf=0.75)
    if c2.button(":material/check_circle: Safe Example", use_container_width=True):
        st.session_state.msg = pick_verified_example(SAFE_EXAMPLES, target_class=0, min_conf=0.75)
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
            probs = model.predict_proba(msg_vec)[0]
            ham_prob, spam_prob = probs[0] * 100, probs[1] * 100
            is_spam_now = (spam_prob / 100) >= spam_threshold

            feature_names = vectorizer.get_feature_names_out()
            log_diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]
            word_scores = {feature_names[idx]: float(log_diff[idx]) for idx in msg_vec.indices}

            st.session_state.last_result = {
                "text": user_msg,
                "ham_prob": ham_prob,
                "spam_prob": spam_prob,
                "word_scores": word_scores,
                "rated": False
            }

            st.session_state.history.insert(0, {
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Verdict": "SPAM" if is_spam_now else "SAFE",
                "Spam %": f"{spam_prob:.1f}%",
                "Message": user_msg[:65] + ("..." if len(user_msg) > 65 else "")
            })

    if st.session_state.last_result:
        res = st.session_state.last_result
        ham_prob = res["ham_prob"]
        spam_prob = res["spam_prob"]
        is_spam = (spam_prob / 100) >= spam_threshold

        st.write("")

        # --- Verdict Banner ---
        if is_spam:
            st.markdown(
                f'<div class="verdict-banner verdict-spam">🚨 SPAM DETECTED (Threshold: {spam_threshold:.0%})</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="verdict-banner verdict-safe">✅ SAFE MESSAGE (HAM) (Threshold: {spam_threshold:.0%})</div>',
                unsafe_allow_html=True
            )

        # --- 3 Metric Cards ---
        card_cls = "metric-card" if is_spam else "metric-card metric-card-safe"
        v_color = "#FBBF24" if is_spam else "#4ade80"
        v_text = "🚨 SPAM" if is_spam else "✅ SAFE"

        m1, m2, m3 = st.columns(3)
        m1.markdown(
            f'<div class="{card_cls}"><div class="metric-label">Verdict</div>'
            f'<div class="metric-value" style="color:{v_color};">{v_text}</div></div>',
            unsafe_allow_html=True
        )
        m2.markdown(
            f'<div class="{card_cls}"><div class="metric-label">Spam Probability</div>'
            f'<div class="metric-value" style="color:{v_color};">{spam_prob:.1f}%</div></div>',
            unsafe_allow_html=True
        )
        m3.markdown(
            f'<div class="{card_cls}"><div class="metric-label">Safe Probability</div>'
            f'<div class="metric-value">{ham_prob:.1f}%</div></div>',
            unsafe_allow_html=True
        )

        # --- Custom Gradient Probability Bar ---
        st.markdown(f"""
            <div class="prob-bar-bg">
                <div class="prob-bar-fill" style="width: {spam_prob:.1f}%;"></div>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:0.78rem; color:#a8a29e; margin-bottom:14px;">
                <span>Safe ({ham_prob:.1f}%)</span>
                <span>Spam ({spam_prob:.1f}%)</span>
            </div>
        """, unsafe_allow_html=True)

        # --- Click-to-Flag Feedback Loop ---
        fb_col1, fb_col2, fb_col3 = st.columns([1.4, 1, 1])
        fb_col1.caption("Was this prediction accurate?")
        if not res["rated"]:
            if fb_col2.button("👍 Correct", use_container_width=True):
                st.session_state.feedback["correct"] += 1
                st.session_state.last_result["rated"] = True
                st.rerun()
            if fb_col3.button("👎 Wrong", use_container_width=True):
                st.session_state.feedback["wrong"] += 1
                st.session_state.last_result["rated"] = True
                st.rerun()
        else:
            fb_col2.caption("Thanks for the feedback!")

        # --- Explainability: Trigger Words + Per-Message Word-Weight Chart ---
        word_scores = res["word_scores"]
        if word_scores:
            with st.expander(":material/search: See why the AI made this decision", expanded=True):
                sorted_words = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)
                spam_raw = [w for w, s in sorted_words[:6] if s > 0]
                safe_raw = [w for w, s in sorted_words[-6:] if s < 0]

                highlighted = highlight_message(res["text"], set(spam_raw), set(safe_raw))
                st.markdown(f'<div class="highlighted-box">{highlighted}</div>', unsafe_allow_html=True)
                st.write("")
                if spam_raw:
                    st.markdown(f"🚨 **Spam triggers found:** {', '.join(spam_raw)}")
                if safe_raw:
                    st.markdown(f"✅ **Safe words found:** {', '.join(safe_raw)}")

                # Top 5 most influential words in THIS specific message
                top_msg_words = sorted(word_scores.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
                top_msg_words.reverse()
                labels = [w for w, _ in top_msg_words]
                vals = [s for _, s in top_msg_words]
                bar_colors = ["#F59E0B" if v > 0 else "#4ADE80" for v in vals]

                fig_msg, ax_msg = plt.subplots(figsize=(7, 2.4))
                fig_msg.patch.set_facecolor("#0D0B07")
                ax_msg.set_facecolor("#14110C")
                ax_msg.barh(labels, vals, color=bar_colors, alpha=0.92)
                ax_msg.axvline(0, color="#a8a29e", linewidth=0.8)
                ax_msg.set_title("Word Impact in This Message (← Safe | Spam →)", color="#FAFAFA", fontsize=10)
                ax_msg.tick_params(colors="#e7e5e4", labelsize=9)
                for spine in ax_msg.spines.values():
                    spine.set_color("#3d3119")
                plt.tight_layout()
                st.pyplot(fig_msg)


# ==============================================================================
# TAB 2: MODEL INSIGHTS (Real Metrics, Confusion Matrix, & Clean Top 12 Chart)
# ==============================================================================
with tab2:
    st.subheader(f"Model Evaluation (on {metrics['test_size']:,} unseen test messages)")

    # --- 4 Real Metric Cards (Amber Defense Theme) ---
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.markdown(
        f'<div class="metric-card"><div class="metric-label">Accuracy</div>'
        f'<div class="metric-value" style="color:#FBBF24;">{metrics["accuracy"]:.2f}%</div></div>',
        unsafe_allow_html=True
    )
    mc2.markdown(
        f'<div class="metric-card"><div class="metric-label">Precision</div>'
        f'<div class="metric-value">{metrics["precision"]:.2f}%</div></div>',
        unsafe_allow_html=True
    )
    mc3.markdown(
        f'<div class="metric-card"><div class="metric-label">Recall</div>'
        f'<div class="metric-value">{metrics["recall"]:.2f}%</div></div>',
        unsafe_allow_html=True
    )
    mc4.markdown(
        f'<div class="metric-card"><div class="metric-label">F1-Score</div>'
        f'<div class="metric-value" style="color:#4ade80;">{metrics["f1"]:.2f}%</div></div>',
        unsafe_allow_html=True
    )

    st.write("")

    # --- Dark-Themed Confusion Matrix Heatmap ---
    cm = metrics["cm"]
    fig_cm, ax_cm = plt.subplots(figsize=(5.5, 3.6))
    fig_cm.patch.set_facecolor("#0D0B07")
    ax_cm.set_facecolor("#14110C")

    ax_cm.imshow(cm, cmap="YlOrBr", alpha=0.88)
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Predicted Safe", "Predicted Spam"], color="#e7e5e4")
    ax_cm.set_yticklabels(["Actual Safe", "Actual Spam"], color="#e7e5e4")
    ax_cm.set_title("Confusion Matrix (Test Set)", color="#FAFAFA", pad=12)

    labels_grid = [["True Neg\n", "False Pos\n"], ["False Neg\n", "True Pos\n"]]
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            text_color = "#0D0B07" if val > cm.max() * 0.5 else "#FAFAFA"
            ax_cm.text(
                j, i, f"{labels_grid[i][j]}{val:,}",
                ha="center", va="center",
                color=text_color, fontsize=11, fontweight="bold"
            )

    for spine in ax_cm.spines.values():
        spine.set_color("#3d3119")
    plt.tight_layout()
    st.pyplot(fig_cm)

    st.divider()

    # --- Top 12 Clean Spam Indicator Terms ---
    st.subheader("Top Influential Words Learned by the Model")
    feature_names = vectorizer.get_feature_names_out()
    log_diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]

    # Hide awkward, numeric, or dataset-specific alias tokens from the display chart
    blocked = {"viagra", "cialis", "paliourg", "biz", "150p", "2004", "cs", "tone"}

    # Keep only clean alphabetic terms (3+ chars) that aren't in the blocked list
    clean_mask = [
        (not any(b in w for b in blocked)) and re.fullmatch(r"[a-z ]{3,}", w)
        for w in feature_names
    ]
    clean_idx = [i for i, keep in enumerate(clean_mask) if keep]
    top_idx = sorted(clean_idx, key=lambda i: log_diff[i])[-12:]
    top_words = feature_names[top_idx]
    top_scores = log_diff[top_idx]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    fig.patch.set_facecolor("#0D0B07")
    ax.set_facecolor("#14110C")
    ax.barh(top_words, top_scores, color="#F59E0B", alpha=0.92)
    ax.set_title("Top 12 Spam Indicator Terms (Log-Probability Ratio)", color="#FAFAFA")
    ax.set_xlabel("Spam Weight", color="#a8a29e")
    ax.tick_params(colors="#e7e5e4")
    for spine in ax.spines.values():
        spine.set_color("#3d3119")

    st.pyplot(fig)


# ==============================================================================
# TAB 3: SESSION HISTORY (Table of messages checked in the current browser tab)
# ==============================================================================
with tab3:
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
    else:
        st.info("No messages analyzed yet in this session. Test a message in the **Live Analyzer** tab!")
t MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==============================================================================
# 1. PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="AI Spam Detector - Amber Defense",
    page_icon=":material/shield:",
    layout="wide"
)


# ==============================================================================
# 2. CUSTOM CSS ("Amber Defense" - Concept 5 Modular Card Dashboard)
# ==============================================================================
st.markdown("""
<style>
    .stApp {
        background-color: #0B0906;
        background-image:
            radial-gradient(circle at 85% 18%, rgba(245, 158, 11, 0.16) 0%, transparent 45%),
            radial-gradient(circle at 12% 85%, rgba(217, 119, 6, 0.10) 0%, transparent 40%),
            url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='600' height='600' viewBox='0 0 600 600'%3E%3Cg stroke='%23F59E0B' stroke-opacity='0.14' stroke-width='1'%3E%3Cline x1='80' y1='60' x2='210' y2='140'/%3E%3Cline x1='210' y1='140' x2='360' y2='80'/%3E%3Cline x1='360' y1='80' x2='520' y2='170'/%3E%3Cline x1='210' y1='140' x2='170' y2='290'/%3E%3Cline x1='170' y1='290' x2='340' y2='260'/%3E%3Cline x1='340' y1='260' x2='360' y2='80'/%3E%3Cline x1='340' y1='260' x2='520' y2='170'/%3E%3Cline x1='340' y1='260' x2='470' y2='390'/%3E%3Cline x1='170' y1='290' x2='70' y2='430'/%3E%3Cline x1='70' y1='430' x2='260' y2='470'/%3E%3Cline x1='260' y1='470' x2='340' y2='260'/%3E%3Cline x1='260' y1='470' x2='470' y2='390'/%3E%3Cline x1='470' y1='390' x2='560' y2='520'/%3E%3Cline x1='260' y1='470' x2='360' y2='570'/%3E%3C/g%3E%3Cg fill='%23FBBF24' fill-opacity='0.40'%3E%3Ccircle cx='80' cy='60' r='2.5'/%3E%3Ccircle cx='210' cy='140' r='4'/%3E%3Ccircle cx='360' cy='80' r='3'/%3E%3Ccircle cx='520' cy='170' r='3.5'/%3E%3Ccircle cx='170' cy='290' r='2.5'/%3E%3Ccircle cx='340' cy='260' r='4.5'/%3E%3Ccircle cx='470' cy='390' r='3'/%3E%3Ccircle cx='70' cy='430' r='2.5'/%3E%3Ccircle cx='260' cy='470' r='3.5'/%3E%3Ccircle cx='560' cy='520' r='2.5'/%3E%3Ccircle cx='360' cy='570' r='2.5'/%3E%3C/g%3E%3C/svg%3E");
        background-size: 100% 100%, 100% 100%, 600px 600px;
        background-attachment: fixed;
    }

    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2rem;
        max-width: 1120px;
    }

    /* Top Header Bar */
    .top-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-bottom: 12px;
        margin-bottom: 10px;
        border-bottom: 1px solid rgba(245, 158, 11, 0.16);
    }
    .brand-title {
        font-size: 1.65rem;
        font-weight: 800;
        color: #FAFAFA;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .brand-sub {
        font-size: 0.85rem;
        color: #a8a29e;
        margin: 2px 0 0 0;
    }
    .brand-badge {
        background: rgba(245, 158, 11, 0.14);
        border: 1px solid rgba(245, 158, 11, 0.40);
        color: #FBBF24;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    /* Modular Cards */
    .kpi-card {
        background: rgba(20, 17, 13, 0.90);
        border: 1px solid rgba(245, 158, 11, 0.22);
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
    }
    .kpi-card-spam {
        border-color: rgba(245, 158, 11, 0.50);
        box-shadow: 0 0 18px rgba(245, 158, 11, 0.12);
    }
    .kpi-card-safe {
        border-color: rgba(34, 197, 94, 0.40);
        box-shadow: 0 0 18px rgba(34, 197, 94, 0.08);
    }
    .kpi-label {
        font-size: 0.76rem;
        color: #a8a29e;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #FAFAFA;
        margin: 0;
    }

    /* Panel Container */
    .panel-box {
        background: rgba(18, 15, 11, 0.92);
        border: 1px solid rgba(245, 158, 11, 0.20);
        border-radius: 14px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .panel-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #F5F5F4;
        margin: 0 0 10px 0;
    }

    /* Buttons */
    div.stButton > button {
        background-color: rgba(24, 20, 14, 0.92) !important;
        border: 1px solid rgba(245, 158, 11, 0.28) !important;
        border-radius: 9px !important;
        color: #FAFAFA !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:hover {
        border-color: #F59E0B !important;
        box-shadow: 0 0 12px rgba(245, 158, 11, 0.25) !important;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #D97706, #F59E0B) !important;
        border: none !important;
        color: #0D0B07 !important;
        font-weight: 700 !important;
        box-shadow: 0 0 18px rgba(245, 158, 11, 0.35) !important;
    }

    /* Inputs & Sidebar */
    textarea {
        background-color: rgba(15, 12, 9, 0.95) !important;
        border: 1px solid rgba(245, 158, 11, 0.26) !important;
        border-radius: 10px !important;
        color: #FAFAFA !important;
    }
    section[data-testid="stSidebar"] {
        background-color: rgba(13, 11, 8, 0.98) !important;
        border-right: 1px solid rgba(245, 158, 11, 0.16) !important;
    }

    /* Probability Bar */
    .prob-bar-bg {
        width: 100%;
        height: 9px;
        background: rgba(245, 158, 11, 0.15);
        border-radius: 999px;
        overflow: hidden;
        margin: 12px 0 6px;
    }
    .prob-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #D97706, #F59E0B, #FBBF24);
        border-radius: 999px;
        box-shadow: 0 0 10px rgba(245, 158, 11, 0.50);
    }

    /* Highlighted Message Box & Chips */
    .highlighted-box {
        background-color: rgba(14, 11, 8, 0.94);
        border: 1px solid rgba(245, 158, 11, 0.20);
        border-radius: 10px;
        padding: 13px 15px;
        line-height: 1.85;
        font-size: 0.94rem;
    }
    .tag-spam {
        background-color: rgba(245, 158, 11, 0.20);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.42);
        padding: 2px 7px;
        border-radius: 6px;
        font-weight: 600;
    }
    .tag-safe {
        background-color: rgba(34, 197, 94, 0.18);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.36);
        padding: 2px 7px;
        border-radius: 6px;
        font-weight: 600;
    }
    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# 3. SAMPLE MESSAGES (30 Clean Spam / 30 Clean Safe)
# ==============================================================================
SPAM_EXAMPLES = [
    "URGENT! You have won a FREE iPhone. Click here to claim your prize now!",
    "Congratulations! You have been selected for a cash prize of $1000. Reply WIN now.",
    "Limited time offer! Get 80% discount on all luxury watches today. Order now!",
    "Your mobile number won our weekly lottery jackpot! Text CLAIM to 87121.",
    "FREE entry into our monthly draw! Send your name and address to win big.",
    "Exclusive deal just for you! Instant personal loan approved with zero paperwork.",
    "Earn $500 per day working from home! No experience needed, apply today.",
    "Your bank account has been temporarily suspended. Click the link to verify immediately.",
    "Claim your free $250 Amazon gift card by completing this quick 2-minute survey.",
    "Special promotion: Buy 1 get 2 free on all smartphones! Call now before stock ends.",
    "Reminder: You have an unclaimed courier package. Pay $2 shipping fee to release it.",
    "Text STOP to unsubscribe or reply YES to confirm your free ringtone subscription!",
    "Dear customer, you are eligible for a complimentary holiday voucher worth $500.",
    "FINAL NOTICE: Your warranty is about to expire. Call 1-800-555-0199 immediately.",
    "Get pre-approved for a credit card with 0% interest for 12 months. Apply free!",
    "You have 1 new voicemail from our prize department. Call 09061701461 to claim.",
    "Double your investment in 48 hours! Guaranteed returns, join our VIP group now.",
    "Alert: Unrecognized login attempt. Secure your password at this link right now.",
    "Flash sale ends tonight! Grab up to 60% off on selected items before midnight.",
    "Hi! You've been shortlisted for a part-time online role. Message us for details.",
    "We noticed you left items in your cart. Complete your order now for free shipping!",
    "Exclusive membership invite: Unlock premium discounts and bonus rewards today.",
    "Your reward points are expiring soon. Visit our portal to redeem your gift voucher.",
    "Quick reminder to confirm your subscription renewal so you don't lose access.",
    "Special weekend offer for our loyal subscribers—tap to view your mystery coupon.",
    "Congratulations! Your feedback entered you into our monthly electronics giveaway.",
    "Important update regarding your account billing. Please review your invoice link.",
    "Need extra cash this month? Check your instant pre-qualified offer in 60 seconds.",
    "Save big on your next trip! Book early and enjoy complimentary lounge access.",
    "You've received a special referral bonus! Share your link to earn extra credits."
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
    "I left my notebook on your desk, could you bring it to class tomorrow?",
    "Reminder: The library books are due back by Friday afternoon.",
    "Your order from the campus bookstore is ready for pickup at the counter.",
    "Hi team, please update the shared spreadsheet with your progress before 6 PM.",
    "Good news! The hackathon registration deadline has been extended to Sunday.",
    "Your lab report has been graded. Check the portal for your score and feedback.",
    "Thanks for signing up for the coding club meetup this Saturday at 10 AM.",
    "Could you confirm if you'll be joining the online study session tonight?",
    "Here is the meeting link for our project review call tomorrow morning.",
    "Just letting you know that the free workshop seats are filling up fast.",
    "Your seat for the seminar is confirmed. Please arrive 10 minutes early."
]


# ==============================================================================
# 4. MODEL TRAINING & REAL EVALUATION METRICS
# ==============================================================================
@st.cache_resource
def train_model():
    p1 = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")
    df1 = pd.read_csv(os.path.join(p1, "spam.csv"), encoding="latin-1")[["v1", "v2"]]
    df1.columns = ["label", "message"]
    df1["label_num"] = df1["label"].map({"ham": 0, "spam": 1})
    df1 = df1[["label_num", "message"]]

    p2 = kagglehub.dataset_download("venky73/spam-mails-dataset")
    df2 = pd.read_csv(os.path.join(p2, "spam_ham_dataset.csv"))[["label_num", "text"]]
    df2.columns = ["label_num", "message"]

    df = pd.concat([df1, df2], ignore_index=True).drop_duplicates(subset="message")

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label_num"], test_size=0.2, random_state=42, stratify=df["label_num"]
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    eval_model = MultinomialNB()
    eval_model.fit(X_train_vec, y_train)
    y_pred = eval_model.predict(X_test_vec)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred) * 100,
        "precision": precision_score(y_test, y_pred) * 100,
        "recall": recall_score(y_test, y_pred) * 100,
        "f1": f1_score(y_test, y_pred) * 100,
        "cm": confusion_matrix(y_test, y_pred),
        "test_size": len(y_test),
        "safe_total": int((df["label_num"] == 0).sum()),
        "spam_total": int((df["label_num"] == 1).sum())
    }

    X_full_vec = vectorizer.fit_transform(df["message"])
    model = MultinomialNB()
    model.fit(X_full_vec, df["label_num"])

    return model, vectorizer, len(df), metrics


# ==============================================================================
# 5. HELPER FUNCTIONS
# ==============================================================================
def pick_verified_example(candidates, target_class, min_conf=0.75):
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


def plot_confusion_matrix(cm, figsize=(4.8, 3.2)):
    fig_cm, ax_cm = plt.subplots(figsize=figsize)
    fig_cm.patch.set_facecolor("#0B0906")
    ax_cm.set_facecolor("#14110C")
    ax_cm.imshow(cm, cmap="YlOrBr", alpha=0.88)
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Pred Safe", "Pred Spam"], color="#e7e5e4", fontsize=9)
    ax_cm.set_yticklabels(["Actual Safe", "Actual Spam"], color="#e7e5e4", fontsize=9)
    ax_cm.set_title("Confusion Matrix (Test Set)", color="#FAFAFA", fontsize=10, pad=10)

    labels_grid = [["True Neg\n", "False Pos\n"], ["False Neg\n", "True Pos\n"]]
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            text_color = "#0B0906" if val > cm.max() * 0.5 else "#FAFAFA"
            ax_cm.text(
                j, i, f"{labels_grid[i][j]}{val:,}",
                ha="center", va="center", color=text_color, fontsize=10, fontweight="bold"
            )
    for spine in ax_cm.spines.values():
        spine.set_color("#3d3119")
    plt.tight_layout()
    return fig_cm


def plot_top_terms(figsize=(5.5, 3.2), top_n=10):
    feature_names = vectorizer.get_feature_names_out()
    log_diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    blocked = {"viagra", "cialis", "paliourg", "biz", "150p", "2004", "cs", "tone"}
    clean_mask = [
        (not any(b in w for b in blocked)) and re.fullmatch(r"[a-z ]{3,}", w)
        for w in feature_names
    ]
    clean_idx = [i for i, keep in enumerate(clean_mask) if keep]
    top_idx = sorted(clean_idx, key=lambda i: log_diff[i])[-top_n:]
    top_words = feature_names[top_idx]
    top_scores = log_diff[top_idx]

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#0B0906")
    ax.set_facecolor("#14110C")
    ax.barh(top_words, top_scores, color="#F59E0B", alpha=0.92)
    ax.set_title(f"Top {top_n} Spam Indicator Terms", color="#FAFAFA", fontsize=10)
    ax.tick_params(colors="#e7e5e4", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#3d3119")
    plt.tight_layout()
    return fig


model, vectorizer, total_rows, metrics = train_model()


# ==============================================================================
# 6. SESSION STATE
# ==============================================================================
if "msg" not in st.session_state:
    st.session_state.msg = ""
if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "feedback" not in st.session_state:
    st.session_state.feedback = {"correct": 0, "wrong": 0}


# ==============================================================================
# 7. SIDEBAR
# ==============================================================================
with st.sidebar:
    st.markdown("### :material/shield: Amber Defense")
    st.markdown(f"""
- **Model:** Multinomial Naive Bayes
- **Features:** TF-IDF (1–2 n-grams)
- **Dataset:** {total_rows:,} unique rows
- **Test Accuracy:** {metrics['accuracy']:.2f}%
    """)

    st.divider()
    spam_threshold = st.slider(
        "Spam Threshold",
        min_value=0.20,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Messages with Spam probability ≥ this value are flagged as SPAM."
    )

    total_fb = st.session_state.feedback["correct"] + st.session_state.feedback["wrong"]
    if total_fb > 0:
        acc_pct = (st.session_state.feedback["correct"] / total_fb) * 100
        st.caption(f"User-verified accuracy: **{acc_pct:.0f}%** ({st.session_state.feedback['correct']}/{total_fb})")

    if st.button(":material/delete: Clear Check History", use_container_width=True):
        st.session_state.history = []
        st.rerun()
    st.caption("Built for AI Micro-Project")


# ==============================================================================
# 8. HEADER & NAVIGATION TABS
# ==============================================================================
st.markdown("""
<div class="top-header">
    <div>
        <div class="brand-title">AI SPAM DETECTOR <span style="color:#F59E0B;">— Amber Defense</span></div>
        <div class="brand-sub">Modular Card-Based Security Dashboard · Real-time SMS & Email Classification</div>
    </div>
    <div class="brand-badge">Naive Bayes · TF-IDF</div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    ":material/search: Live Analyzer",
    ":material/analytics: Model Insights",
    ":material/history: Session History",
    ":material/upload_file: Batch CSV Scanner"
])


# ==============================================================================
# TAB 1: LIVE ANALYZER (Concept 5: 4 Top KPIs + 2-Column Dashboard)
# ==============================================================================
with tab1:
    res = st.session_state.last_result
    if res:
        is_spam_kpi = (res["spam_prob"] / 100) >= spam_threshold
        v_text = "SPAM" if is_spam_kpi else "SAFE"
        v_color = "#FBBF24" if is_spam_kpi else "#4ade80"
        v_cls = "kpi-card kpi-card-spam" if is_spam_kpi else "kpi-card kpi-card-safe"
        s_pct = f"{res['spam_prob']:.1f}%"
        h_pct = f"{res['ham_prob']:.1f}%"
    else:
        v_text, v_color, v_cls, s_pct, h_pct = "READY", "#a8a29e", "kpi-card", "—", "—"

    # Top 4 KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="{v_cls}"><div class="kpi-label">Live Verdict</div>'
        f'<div class="kpi-value" style="color:{v_color};">{v_text}</div></div>',
        unsafe_allow_html=True
    )
    k2.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Spam Prob</div>'
        f'<div class="kpi-value" style="color:#FBBF24;">{s_pct}</div></div>',
        unsafe_allow_html=True
    )
    k3.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Safe Prob</div>'
        f'<div class="kpi-value" style="color:#4ade80;">{h_pct}</div></div>',
        unsafe_allow_html=True
    )
    k4.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Threshold</div>'
        f'<div class="kpi-value">{spam_threshold:.2f}</div></div>',
        unsafe_allow_html=True
    )

    st.write("")

    # 2-Column Concept 5 Layout: Left (Scanner) | Right (Mini Evaluation)
    left_col, right_col = st.columns([1.45, 1.0])

    with left_col:
        st.markdown('<div class="panel-box"><div class="panel-title">Message Scanner</div>', unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.2, 0.8])
        if c1.button(":material/warning: Spam", use_container_width=True):
            st.session_state.msg = pick_verified_example(SPAM_EXAMPLES, target_class=1, min_conf=0.75)
        if c2.button(":material/check_circle: Safe", use_container_width=True):
            st.session_state.msg = pick_verified_example(SAFE_EXAMPLES, target_class=0, min_conf=0.75)
        if c3.button(":material/edit: Custom", use_container_width=True):
            st.session_state.msg = ""
        if c4.button(":material/cleaning_services: Clear", use_container_width=True):
            st.session_state.msg = ""

        user_msg = st.text_area(
            "Type or paste a message:",
            value=st.session_state.msg,
            height=130,
            placeholder="Enter your SMS or email text here to analyze..."
        )

        if st.button("Analyze Message", type="primary", use_container_width=True):
            if not user_msg.strip():
                st.warning("Please enter a message first.")
            else:
                msg_vec = vectorizer.transform([user_msg])
                probs = model.predict_proba(msg_vec)[0]
                ham_prob, spam_prob = probs[0] * 100, probs[1] * 100
                is_spam_now = (spam_prob / 100) >= spam_threshold

                feature_names = vectorizer.get_feature_names_out()
                log_diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]
                word_scores = {feature_names[idx]: float(log_diff[idx]) for idx in msg_vec.indices}

                st.session_state.last_result = {
                    "text": user_msg,
                    "ham_prob": ham_prob,
                    "spam_prob": spam_prob,
                    "word_scores": word_scores,
                    "rated": False
                }

                st.session_state.history.insert(0, {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Verdict": "SPAM" if is_spam_now else "SAFE",
                    "Spam %": f"{spam_prob:.1f}%",
                    "Message": user_msg[:65] + ("..." if len(user_msg) > 65 else "")
                })
                st.rerun()

        if st.session_state.last_result:
            res = st.session_state.last_result
            ham_prob, spam_prob = res["ham_prob"], res["spam_prob"]

            st.markdown(f"""
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill" style="width: {spam_prob:.1f}%;"></div>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:0.78rem; color:#a8a29e;">
                    <span>Safe ({ham_prob:.1f}%)</span>
                    <span>Spam ({spam_prob:.1f}%)</span>
                </div>
            """, unsafe_allow_html=True)

            # Feedback Row
            fb1, fb2, fb3 = st.columns([1.6, 1, 1])
            fb1.caption("Was this prediction accurate?")
            if not res["rated"]:
                if fb2.button("👍 Correct", use_container_width=True):
                    st.session_state.feedback["correct"] += 1
                    st.session_state.last_result["rated"] = True
                    st.rerun()
                if fb3.button("👎 Wrong", use_container_width=True):
                    st.session_state.feedback["wrong"] += 1
                    st.session_state.last_result["rated"] = True
                    st.rerun()
            else:
                fb2.caption("Feedback saved!")

            # Trigger Words Card
            word_scores = res["word_scores"]
            if word_scores:
                sorted_words = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)
                spam_raw = [w for w, s in sorted_words[:6] if s > 0]
                safe_raw = [w for w, s in sorted_words[-6:] if s < 0]

                highlighted = highlight_message(res["text"], set(spam_raw), set(safe_raw))
                st.markdown(f'<div class="highlighted-box">{highlighted}</div>', unsafe_allow_html=True)

                chips_html = "".join([f'<span class="tag-spam">{w.upper()}</span>' for w in spam_raw])
                chips_html += "".join([f'<span class="tag-safe">{w.upper()}</span>' for w in safe_raw])
                st.markdown(f'<div class="chip-row">{chips_html}</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="panel-box"><div class="panel-title">Model Evaluation Snapshot</div>', unsafe_allow_html=True)
        st.pyplot(plot_confusion_matrix(metrics["cm"], figsize=(4.4, 2.7)))
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="panel-box"><div class="panel-title">Top Spam Indicator Terms</div>', unsafe_allow_html=True)
        st.pyplot(plot_top_terms(figsize=(4.4, 2.6), top_n=8))
        st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# TAB 2: MODEL INSIGHTS (Full Metrics + Charts + Dataset Balance)
# ==============================================================================
with tab2:
    st.subheader(f"Model Evaluation (on {metrics['test_size']:,} unseen test messages)")

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Accuracy</div>'
        f'<div class="kpi-value" style="color:#FBBF24;">{metrics["accuracy"]:.2f}%</div></div>',
        unsafe_allow_html=True
    )
    mc2.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Precision</div>'
        f'<div class="kpi-value">{metrics["precision"]:.2f}%</div></div>',
        unsafe_allow_html=True
    )
    mc3.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Recall</div>'
        f'<div class="kpi-value">{metrics["recall"]:.2f}%</div></div>',
        unsafe_allow_html=True
    )
    mc4.markdown(
        f'<div class="kpi-card"><div class="kpi-label">F1-Score</div>'
        f'<div class="kpi-value" style="color:#4ade80;">{metrics["f1"]:.2f}%</div></div>',
        unsafe_allow_html=True
    )

    st.write("")
    g1, g2 = st.columns(2)
    with g1:
        st.pyplot(plot_confusion_matrix(metrics["cm"], figsize=(5.2, 3.6)))
    with g2:
        fig_dist, ax_dist = plt.subplots(figsize=(5.2, 3.6))
        fig_dist.patch.set_facecolor("#0B0906")
        ax_dist.set_facecolor("#14110C")
        ax_dist.bar(["Safe (Ham)", "Spam"], [metrics["safe_total"], metrics["spam_total"]], color=["#4ADE80", "#F59E0B"], alpha=0.92)
        ax_dist.set_title("Dataset Class Distribution", color="#FAFAFA", fontsize=10)
        ax_dist.tick_params(colors="#e7e5e4")
        for spine in ax_dist.spines.values():
            spine.set_color("#3d3119")
        plt.tight_layout()
        st.pyplot(fig_dist)

    st.write("")
    st.pyplot(plot_top_terms(figsize=(8.5, 4.0), top_n=12))


# ==============================================================================
# TAB 3: SESSION HISTORY
# ==============================================================================
with tab3:
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
    else:
        st.info("No messages analyzed yet in this session. Test a message in the **Live Analyzer** tab!")


# ==============================================================================
# TAB 4: BATCH CSV SCANNER (With Auto-Select for 'message' Column)
# ==============================================================================
with tab4:
    st.subheader("Batch CSV Spam Scanner")
    st.caption("Upload a `.csv` file with a text column (e.g., `message`) to score multiple messages at once.")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)

        if batch_df.empty:
            st.warning("The uploaded CSV file is empty.")
        else:
            cols = batch_df.columns.tolist()
            default_idx = next(
                (i for i, c in enumerate(cols) if any(k in c.lower() for k in ("message", "msg", "text", "sms", "email"))),
                0
            )
            text_col = st.selectbox("Select the message column:", cols, index=default_idx)

            if st.button("Scan All Messages", type="primary", use_container_width=True):
                texts = batch_df[text_col].fillna("").astype(str)
                batch_vec = vectorizer.transform(texts)
                probs = model.predict_proba(batch_vec)[:, 1]
                preds = ["SPAM" if p >= spam_threshold else "SAFE" for p in probs]

                result_df = batch_df.copy()
                result_df["Verdict"] = preds
                result_df["Spam %"] = (probs * 100).round(1)

                spam_count = sum(1 for p in preds if p == "SPAM")
                safe_count = len(preds) - spam_count

                bc1, bc2, bc3 = st.columns(3)
                bc1.markdown(
                    f'<div class="kpi-card"><div class="kpi-label">Total Scanned</div>'
                    f'<div class="kpi-value">{len(preds):,}</div></div>',
                    unsafe_allow_html=True
                )
                bc2.markdown(
                    f'<div class="kpi-card kpi-card-spam"><div class="kpi-label">Spam Detected</div>'
                    f'<div class="kpi-value" style="color:#FBBF24;">{spam_count:,}</div></div>',
                    unsafe_allow_html=True
                )
                bc3.markdown(
                    f'<div class="kpi-card kpi-card-safe"><div class="kpi-label">Safe Messages</div>'
                    f'<div class="kpi-value" style="color:#4ade80;">{safe_count:,}</div></div>',
                    unsafe_allow_html=True
                )

                st.write("")
                fig_b, ax_b = plt.subplots(figsize=(6, 2.2))
                fig_b.patch.set_facecolor("#0B0906")
                ax_b.set_facecolor("#14110C")
                ax_b.barh(["SAFE", "SPAM"], [safe_count, spam_count], color=["#4ADE80", "#F59E0B"], alpha=0.92)
                ax_b.set_title(f"Batch Scan Summary (Threshold: {spam_threshold:.0%})", color="#FAFAFA", fontsize=10)
                ax_b.tick_params(colors="#e7e5e4")
                for spine in ax_b.spines.values():
                    spine.set_color("#3d3119")
                plt.tight_layout()
                st.pyplot(fig_b)

                st.dataframe(result_df, use_container_width=True, hide_index=True)

                csv_bytes = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Labeled CSV",
                    data=csv_bytes,
                    file_name="spam_scan_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )
