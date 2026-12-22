# Email Spam Detector (Streamlit + GitHub)

A Streamlit web app wrapping a pure Python Naive Bayes email spam detector.

## Files
- `spam_detector.py` — Your exact, untouched pure Python Naive Bayes script.
- `app.py` — Separate Streamlit website UI that imports `spam_detector.py` without modifying it.
- `requirements.txt` — Python dependency (`streamlit`).

## Deploy to Streamlit Cloud
1. Upload all files in this folder to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your repository.
3. Set the main file path to **`app.py`** and click **Deploy**.
