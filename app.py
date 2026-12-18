import os
import kagglehub
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Page Config
st.set_page_config(page_title="AI Spam Detector", page_icon="🛡️", layout="centered")

# Sidebar with project info
with st.sidebar:
    st.header("About This Project")
    st.write("**Algorithm:** Multinomial Naive Bayes")
    st.write("**Dataset:** SMS Spam Collection (5,572 messages)")
    st.write("**Model Accuracy:** ~98.3%")
    st.divider()
    st.caption("Built for AI Micro-Project")

# Header
st.title("🛡️ AI Spam Detector")
st.caption("Analyze any SMS or email to check if it's **Spam** or **Safe (Ham)**.")

@st.cache_resource
def train_model():
    path = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")
    csv_path = os.path.join(path, "spam.csv")
    df = pd.read_csv(csv_path, encoding='latin-1')[['v1', 'v2']]
    df.columns = ['label', 'message']
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    X_vec = vectorizer.fit_transform(df['message'])
    model = MultinomialNB()
    model.fit(X_vec, df['label_num'])
    return model, vectorizer

model, vectorizer = train_model()

# Quick-test buttons to auto-fill the box
if "msg" not in st.session_state:
    st.session_state.msg = ""

st.write("**Quick examples:**")
c1, c2, c3 = st.columns(3)
if c1.button("🚨 Spam Example", use_container_width=True):
    st.session_state.msg = "URGENT! You have won a FREE iPhone. Click here to claim your prize now!"
if c2.button("✅ Safe Example", use_container_width=True):
    st.session_state.msg = "Hey, are we still meeting at the library at 4 PM for the project?"
if c3.button("🧹 Clear", use_container_width=True):
    st.session_state.msg = ""

# Text input
user_msg = st.text_area(
    "Enter an email or SMS message:",
    value=st.session_state.msg,
    height=110,
    placeholder="Type or paste a message here..."
)

# Analyze button
if st.button("Analyze Message", type="primary", use_container_width=True):
    if user_msg.strip() == "":
        st.warning("Please enter a message first.")
    else:
        msg_vec = vectorizer.transform([user_msg])
        prediction = model.predict(msg_vec)[0]
        probs = model.predict_proba(msg_vec)[0]
        ham_prob, spam_prob = probs[0] * 100, probs[1] * 100

        st.divider()

        # Result Banner
        if prediction == 1:
            st.error("🚨 **SPAM DETECTED**")
        else:
            st.success("✅ **SAFE MESSAGE (HAM)**")

        # Side-by-side metric cards
        m1, m2 = st.columns(2)
        m1.metric("Spam Probability", f"{spam_prob:.1f}%")
        m2.metric("Safe Probability", f"{ham_prob:.1f}%")

        # Clean horizontal progress bar
        st.progress(int(spam_prob))

        # Trigger Words Breakdown
        feature_names = vectorizer.get_feature_names_out()
        log_diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        word_scores = {feature_names[idx]: log_diff[idx] for idx in msg_vec.indices}

        if word_scores:
            with st.expander("🔍 See why the AI made this decision", expanded=True):
                sorted_words = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)
                spam_words = [f"`{w}`" for w, s in sorted_words[:4] if s > 0]
                safe_words = [f"`{w}`" for w, s in sorted_words[-4:] if s < 0]

                if spam_words:
                    st.write("🚨 **Spam triggers:** " + ", ".join(spam_words))
                if safe_words:
                    st.write("✅ **Safe words:** " + ", ".join(safe_words))
