"""Streamlit website. Run: streamlit run app.py"""
import streamlit as st

from detector import check_email, spam_counts, normal_counts
from ui.components import load_css, verdict, word_table

SAMPLES = {
    "Try a spam email": "Urgent! Your bank account is suspended. Click the link to verify your password now.",
    "Try a normal email": "Hi team, the project meeting is shifted to Thursday. Please check the report.",
}

st.set_page_config(page_title="Spam Detector", page_icon="✉️")
st.markdown(load_css(), unsafe_allow_html=True)
st.markdown('<div class="stripe"></div>', unsafe_allow_html=True)
st.title("Is this email spam?")
st.write("Paste the text below. A Naive Bayes model compares its words with sample spam and normal emails.")


def use_sample(text):
    st.session_state.email = text


for column, (name, text) in zip(st.columns(len(SAMPLES)), SAMPLES.items()):
    column.button(name, on_click=use_sample, args=(text,), use_container_width=True)

email = st.text_area("Email text", key="email", height=160, placeholder="Paste or type an email here")

if st.button("Check email", type="primary", use_container_width=True):
    if not email.strip():
        st.warning("Enter some email text first, then press Check email.")
    else:
        label, spam_pct, normal_pct, found_words = check_email(email.strip())
        st.markdown(verdict(label, spam_pct, normal_pct), unsafe_allow_html=True)
        if found_words:
            st.subheader("Words the model used")
            st.markdown(word_table(found_words, spam_counts, normal_counts), unsafe_allow_html=True)

with st.expander("How it works"):
    st.markdown(
        "1. The text is lowercased, symbols are removed and filler words are skipped.\n"
        "2. The model counts how often each word appears in spam and in normal emails.\n"
        "3. Naive Bayes multiplies the word probabilities (adding 1 to avoid zeros).\n"
        "4. The higher score wins. Words never seen in training are ignored."
    )
