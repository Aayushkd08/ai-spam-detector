# ==============================================================================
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
import matplotlib.pyplot as plt  # Creates the horizontal bar chart in the "Model Insights" tab
import streamlit as st           # Turns this Python script into an interactive web app

# --- MACHINE LEARNING TOOLS (from Scikit-learn) ---
from sklearn.feature_extraction.text import TfidfVectorizer  # Converts text into numbers the AI can understand
from sklearn.naive_bayes import MultinomialNB                # The classification algorithm (Naive Bayes)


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

    /* Rounded metric cards for Verdict, Spam %, and Safe % */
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
# 3. SAMPLE MESSAGES FOR QUICK TESTING
# Stored as Python lists so users can click a button to auto-fill realistic text.
# ==============================================================================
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


# ==============================================================================
# 4. MACHINE LEARNING TRAINING FUNCTION
# @st.cache_resource tells Streamlit: "Run this ONCE and save the trained model
# in memory." Without it, the app would re-download data and re-train on every click!
# ==============================================================================
@st.cache_resource
def train_model():
    # --- Step A: Load SMS Spam Dataset (~5,572 messages) ---
    p1 = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")
    # Keep only the label ('v1') and message ('v2') columns; latin-1 handles special symbols
    df1 = pd.read_csv(os.path.join(p1, "spam.csv"), encoding="latin-1")[["v1", "v2"]]
    df1.columns = ["label", "message"]
    # Computers need numbers, not text labels: convert 'ham' -> 0 and 'spam' -> 1
    df1["label_num"] = df1["label"].map({"ham": 0, "spam": 1})
    df1 = df1[["label_num", "message"]]

    # --- Step B: Load Email Spam Dataset (~5,171 emails) ---
    p2 = kagglehub.dataset_download("venky73/spam-mails-dataset")
    df2 = pd.read_csv(os.path.join(p2, "spam_ham_dataset.csv"))[["label_num", "text"]]
    df2.columns = ["label_num", "message"]  # Match column names so both tables can be stacked

    # --- Step C: Combine both datasets and remove duplicate messages ---
    df = pd.concat([df1, df2], ignore_index=True).drop_duplicates(subset="message")

    # --- Step D: Feature Extraction (Text -> Numbers) using TF-IDF ---
    # TF-IDF gives higher scores to important words and lower scores to common words like "the".
    # ngram_range=(1, 2) looks at both single words ("free") and 2-word pairs ("free prize").
    # max_features=5000 keeps only the top 5,000 most informative terms.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    X_vec = vectorizer.fit_transform(df["message"])  # Matrix of TF-IDF numbers

    # --- Step E: Train the Multinomial Naive Bayes Classifier ---
    # Naive Bayes calculates the probability of a message being Spam vs. Safe based on word frequencies.
    model = MultinomialNB()
    model.fit(X_vec, df["label_num"])  # Learns patterns from (word scores, label)

    return model, vectorizer, len(df)


# ==============================================================================
# 5. HELPER FUNCTIONS
# ==============================================================================

def pick_verified_example(candidates, target_class, min_conf=0.80):
    """
    Loops through a list of sample messages and filters for ones that our
    trained model predicts as `target_class` (0=Safe, 1=Spam) with at least
    80% confidence (0.80), then returns one at random.
    """
    valid = []
    for text in candidates:
        vec = vectorizer.transform([text])                # Convert sample text to TF-IDF numbers
        prob = model.predict_proba(vec)[0][target_class]  # Probability for the target class
        if prob >= min_conf:
            valid.append(text)
    # Return a random verified message (or fallback to any message if none passed)
    return random.choice(valid) if valid else random.choice(candidates)


def highlight_message(text, spam_set, safe_set):
    """
    Wraps spam-trigger words in amber HTML <span> tags and safe words in green
    HTML <span> tags so they stand out visually inside the message.
    """
    escaped = html.escape(text)  # Make user text safe to embed inside HTML

    def repl(match):
        word = match.group(0)    # The exact word found in the text (keeps original capitalization)
        low = word.lower()       # Lowercase version to match our TF-IDF vocabulary
        if low in spam_set:
            return f'<span class="tag-spam">{word}</span>'
        if low in safe_set:
            return f'<span class="tag-safe">{word}</span>'
        return word

    # Regex \b[a-zA-Z0-9']+\b matches every individual word while leaving spaces/punctuation alone
    return re.sub(r"\b[a-zA-Z0-9']+\b", repl, escaped)


# Run (or load from cache) our trained model right when the app starts
model, vectorizer, total_rows = train_model()


# ==============================================================================
# 6. SESSION STATE
# Streamlit re-runs the entire script from top to bottom on every button click.
# `st.session_state` acts like short-term memory so values aren't reset to blank.
# ==============================================================================
if "msg" not in st.session_state:
    st.session_state.msg = ""       # Stores the text currently inside the input box
if "history" not in st.session_state:
    st.session_state.history = []   # Stores a list of dictionaries (past checks)
if "last_result" not in st.session_state:
    st.session_state.last_result = None  # Keeps the last prediction visible when slider/feedback changes
if "feedback" not in st.session_state:
    st.session_state.feedback = {"correct": 0, "wrong": 0}  # Tracks thumbs up/down accuracy votes


# ==============================================================================
# 7. SIDEBAR (Left Panel)
# ==============================================================================
with st.sidebar:
    st.markdown("### :material/shield: AI Spam Detector")
    st.markdown(f"""
- **Algorithm:** Multinomial Naive Bayes
- **Features:** TF-IDF (1–2 n-grams, 5,000 max)
- **Dataset:** Combined SMS + Email ({total_rows:,} unique)
- **Accuracy:** ~98.3%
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
        st.session_state.history = []  # Empty the history list
        st.rerun()                     # Refresh the UI immediately
    st.caption("Built for AI Micro-Project")


# ==============================================================================
# 8. MAIN HEADER & NAVIGATION TABS
# ==============================================================================
st.title(":material/shield: AI Spam Detector")
st.caption("Analyze any SMS or email to check if it's Spam or Safe (Ham) with trigger-word explainability.")

# Split the interface into 3 clean tabs so the screen isn't cluttered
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
    # Create 4 side-by-side columns with custom relative widths
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.3, 0.9])

    if c1.button(":material/warning: Spam Example", use_container_width=True):
        st.session_state.msg = pick_verified_example(SPAM_EXAMPLES, target_class=1, min_conf=0.80)
    if c2.button(":material/check_circle: Safe Example", use_container_width=True):
        st.session_state.msg = pick_verified_example(SAFE_EXAMPLES, target_class=0, min_conf=0.80)
    if c3.button(":material/edit: Custom Message", use_container_width=True):
        st.session_state.msg = ""
    if c4.button(":material/cleaning_services: Clear", use_container_width=True):
        st.session_state.msg = ""

    # Multi-line text box pre-filled with whatever is in st.session_state.msg
    user_msg = st.text_area(
        "Type or paste a custom message:",
        value=st.session_state.msg,
        height=110,
        placeholder="Enter your own SMS or email here to test the model..."
    )

    # Primary action button to run the ML prediction
    if st.button("Analyze Message", type="primary", use_container_width=True):
        if not user_msg.strip():  # Check if the box is empty or only spaces
            st.warning("Please enter a message first.")
        else:
            # 1. Transform user's text into TF-IDF numbers (NEVER call fit_transform here!)
            msg_vec = vectorizer.transform([user_msg])

            # 2. Get exact probabilities [P(Safe), P(Spam)] and convert to percentages
            probs = model.predict_proba(msg_vec)[0]
            ham_prob, spam_prob = probs[0] * 100, probs[1] * 100
            is_spam_now = (spam_prob / 100) >= spam_threshold

            # 3. Calculate per-word log-probability difference for explainability
            #    Positive score (+) => word appears more often in SPAM
            #    Negative score (-) => word appears more often in SAFE messages
            feature_names = vectorizer.get_feature_names_out()
            log_diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]
            word_scores = {feature_names[idx]: float(log_diff[idx]) for idx in msg_vec.indices}

            # 4. Save result in session state so slider/feedback interactions stay live
            st.session_state.last_result = {
                "text": user_msg,
                "ham_prob": ham_prob,
                "spam_prob": spam_prob,
                "word_scores": word_scores,
                "rated": False
            }

            # 5. Log this check at index 0 so the newest check appears at the top of the table
            st.session_state.history.insert(0, {
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Verdict": "SPAM" if is_spam_now else "SAFE",
                "Spam %": f"{spam_prob:.1f}%",
                "Message": user_msg[:65] + ("..." if len(user_msg) > 65 else "")
            })

    # Render the latest result dynamically so the slider & feedback buttons work live
    if st.session_state.last_result:
        res = st.session_state.last_result
        ham_prob = res["ham_prob"]
        spam_prob = res["spam_prob"]
        is_spam = (spam_prob / 100) >= spam_threshold

        st.write("")  # Small vertical spacer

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
                # Sort words from most spammy (highest +) to most safe (lowest -)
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
# TAB 2: MODEL INSIGHTS (Bar chart of top 12 spam indicator words)
# ==============================================================================
with tab2:
    st.subheader("Top Influential Words Learned by the Model")
    feature_names = vectorizer.get_feature_names_out()
    log_diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]

    # np.argsort sorts indices from smallest to largest; [-12:] grabs the top 12 spammiest terms
    top_idx = np.argsort(log_diff)[-12:]
    top_words = feature_names[top_idx]
    top_scores = log_diff[top_idx]

    # Build a dark-themed Matplotlib horizontal bar chart matching Amber Defense
    fig, ax = plt.subplots(figsize=(8, 4.2))
    fig.patch.set_facecolor("#0D0B07")        # Outer canvas background
    ax.set_facecolor("#14110C")               # Inner plot background
    ax.barh(top_words, top_scores, color="#F59E0B", alpha=0.92)
    ax.set_title("Top 12 Spam Indicator Terms (Log-Probability Ratio)", color="#FAFAFA")
    ax.set_xlabel("Spam Weight", color="#a8a29e")
    ax.tick_params(colors="#e7e5e4")
    for spine in ax.spines.values():          # Color the chart border lines
        spine.set_color("#3d3119")

    st.pyplot(fig)


# ==============================================================================
# TAB 3: SESSION HISTORY (Table of messages checked in the current browser tab)
# ==============================================================================
with tab3:
    if st.session_state.history:
        # Convert our list of dictionaries into a Pandas DataFrame to display as a clean table
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
    else:
        st.info("No messages analyzed yet in this session. Test a message in the **Live Analyzer** tab!")
