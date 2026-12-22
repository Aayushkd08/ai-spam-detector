import builtins
from unittest.mock import patch
import streamlit as st

st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="🛡️",
    layout="centered",
)

# Import spam_detector.py WITHOUT modifying a single character of it.
# Patching builtins.input prevents the top-level CLI prompt in spam_detector.py from blocking Streamlit.
@st.cache_resource
def load_detector():
    with patch.object(builtins, "input", return_value=""):
        import spam_detector
    return spam_detector

detector = load_detector()

st.markdown(
    """
    <style>
        .stApp {
            background-color: #0D0B07;
            color: #FAFAFA;
        }
        .verdict-box {
            border-radius: 12px;
            padding: 16px 20px;
            margin: 12px 0;
            font-weight: 700;
            font-size: 1.4rem;
            text-align: center;
        }
        .verdict-spam {
            background-color: rgba(245, 158, 11, 0.14);
            border: 1px solid rgba(245, 158, 11, 0.45);
            color: #FBBF24;
        }
        .verdict-safe {
            background-color: rgba(34, 197, 94, 0.14);
            border: 1px solid rgba(34, 197, 94, 0.40);
            color: #4ade80;
        }
        .verdict-unsure {
            background-color: rgba(148, 163, 184, 0.14);
            border: 1px solid rgba(148, 163, 184, 0.40);
            color: #cbd5e1;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛡️ Email Spam Detector")
st.caption("Pure Python Naive Bayes Classifier — Streamlit Web Interface")

user_email = st.text_area(
    "Enter or paste the email text:",
    height=140,
    placeholder="Type or paste an email message here...",
)

if st.button("Check Email", type="primary", use_container_width=True):
    cleaned_input = user_email.strip()
    if not cleaned_input:
        st.warning("No text entered. Please enter an email message to test.")
    else:
        result, spam_pct, normal_pct, found_words = detector.check_email(cleaned_input)

        if result == "SPAM":
            st.markdown('<div class="verdict-box verdict-spam">🚨 SPAM</div>', unsafe_allow_html=True)
        elif result == "NOT SPAM":
            st.markdown('<div class="verdict-box verdict-safe">✅ NOT SPAM</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="verdict-box verdict-unsure">ℹ️ {result}</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        col1.metric("Spam Chance", f"{spam_pct:.1f}%")
        col2.metric("Not Spam Chance", f"{normal_pct:.1f}%")

        st.progress(min(max(spam_pct / 100.0, 0.0), 1.0))

        if found_words:
            st.subheader("Words Used (Spam vs Normal Count)")
            rows = [
                {
                    "Word": w,
                    "Spam Count": detector.spam_counts.get(w, 0),
                    "Normal Count": detector.normal_counts.get(w, 0),
                }
                for w in sorted(set(found_words))
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.info("No familiar words from the training list were found in this message.")
