# 🛡️ AI Spam Detector

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Theme](https://img.shields.io/badge/Theme-Amber%20Defense-F59E0B)
![Accuracy](https://img.shields.io/badge/Accuracy-~98.3%25-22C55E)

An interactive **SMS & Email Spam Detection** web application powered by **Multinomial Naive Bayes** and **TF-IDF (1–2 n-grams)**, featuring real-time trigger-word explainability, model insights, session history, and the custom **Amber Defense** dark UI theme.

🌐 **Live Demo:** [aispamdetectorr.streamlit.app](https://aispamdetectorr.streamlit.app)

---

## 📋 Table of Contents
1. [Overview](#-overview)
2. [Key Features](#-key-features)
3. [Architecture Pipeline](#-architecture-pipeline)
4. [Machine Learning Pipeline & Math](#-machine-learning-pipeline--math)
5. [Visual Theme: Amber Defense](#-visual-theme-amber-defense)
6. [Project Structure](#-project-structure)
7. [Installation & Local Setup](#-installation--local-setup)
8. [Deployment (Streamlit Community Cloud)](#-deployment-streamlit-community-cloud)
9. [Quick Viva / Presentation Guide](#-quick-viva--presentation-guide)
10. [AI Recreation Master Prompt](#-ai-recreation-master-prompt)
11. [Author](#-author)

---

## 🔍 Overview

Spam SMS and phishing emails are among the most common digital security threats. **AI Spam Detector** provides a fast, transparent, zero-cost way to classify any message as **SPAM** or **SAFE (Ham)**—and unlike black-box classifiers, it explicitly highlights the exact words that triggered the AI's decision.

Built as a **1st-year B.E. CSE AI Micro-Project / Hackathon Prototype** with clean, beginner-friendly documentation designed for live demos and viva explanations.

---

## ✨ Key Features

- **Real-Time Classification:** Paste any SMS or email to receive an instant **SPAM** or **SAFE (HAM)** verdict, exact probability percentages, and a dynamic gradient probability bar.
- **Explainable AI (Trigger-Word Highlighting):** Computes log-probability ratios to highlight spam-trigger words in **amber badges** and safe words in **green badges** directly inside your original message.
- **Verified Quick Examples:** Randomly selects from **20 Spam** and **20 Safe** sample messages. On click, the app silently filters candidates against the live model (`>= 80%` confidence) without cluttering the UI.
- **Custom Message Mode:** Dedicated **Custom Message** and **Clear** buttons for rapid live testing.
- **Model Insights Tab:** Dark-themed **Matplotlib** horizontal bar chart displaying the **Top 12 Spam Indicator Terms** learned by the model.
- **Session History Tab:** Automatically logs every analyzed message in `st.session_state` with timestamp, verdict, spam probability, and message preview (with a one-click clear button in the sidebar).
- **Amber Defense Theme:** Custom obsidian-and-amber UI featuring an inline SVG neural-network mesh background, glowing metric cards, and warm accent borders—no external image files required.

---

## 🏗️ Architecture Pipeline

- **Input Data:** Two public Kaggle datasets (SMS + Email) downloaded automatically via `kagglehub`.
- **Preprocessing:** Combined using `pandas`, cleaned, and deduplicated into **~10,162 unique messages**.
- **Vectorization:** `TfidfVectorizer` (1–2 n-grams, max 5,000 features) converts text into weighted numerical vectors.
- **Model:** `MultinomialNB` (Multinomial Naive Bayes) classifier trained once and cached in memory with `@st.cache_resource`.
- **Frontend UI (Streamlit — Amber Defense):**
  - **Tab 1 — Live Analyzer:** Verdict banner, 3 glowing metric cards, gradient probability bar, and inline trigger-word highlighting.
  - **Tab 2 — Model Insights:** Horizontal bar chart of the top 12 spam indicator terms.
  - **Tab 3 — Session History:** Live check log table for the current browser session.

---

## 🧠 Machine Learning Pipeline & Math

1. **Automated Data Ingestion (`kagglehub`):**
   - [SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) (~5,572 messages, `latin-1` encoded, mapped `ham → 0`, `spam → 1`).
   - [Spam Mails Dataset](https://www.kaggle.com/datasets/venky73/spam-mails-dataset) (~5,171 emails).
   - Concatenated and deduplicated to form **~10,162 unique messages**.
2. **Feature Extraction (`TfidfVectorizer`):**
   - Converts raw text into weighted numerical vectors.
   - `ngram_range=(1, 2)` captures both single words (e.g., `"free"`) and two-word phrases (e.g., `"free prize"`).
   - `max_features=5000` retains the top 5,000 most informative terms.
3. **Classification (`MultinomialNB`):**
   - Computes class probabilities using Bayes' theorem based on word frequencies across spam and safe messages (**~98.3% accuracy**).
4. **Explainability Formula:**
   - For every word in the user's message, the app computes:
     $$\text{Score}(w) = \log P(w \mid \text{Spam}) - \log P(w \mid \text{Safe})$$
   - Positive scores push the prediction toward **SPAM**; negative scores push it toward **SAFE**.
5. **Performance Caching (`@st.cache_resource`):**
   - Dataset download, vectorization, and training run **once on startup** and stay cached in memory for instant predictions on every button click.

---

## 🎨 Visual Theme: Amber Defense

| Element | Hex / Style |
| :--- | :--- |
| Background | `#0D0B07` (Deep Obsidian + inline SVG neural-network mesh) |
| Sidebar / Card Surface | `#14110C` (Dark Charcoal) |
| Primary Accent | `#F59E0B` (Amber) → `#FBBF24` (Gold) |
| Text | `#FAFAFA` |
| Safe Indicator | `#4ADE80` (Green) |

---

## 📂 Project Structure

- `ai-spam-detector/`
  - `.streamlit/config.toml` — Amber Defense dark theme configuration
  - `app.py` — Main Streamlit app, ML pipeline, CSS & UI (fully commented)
  - `requirements.txt` — Python package dependencies (`streamlit`, `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `kagglehub`)
  - `README.md` — Complete project documentation

---

## 🚀 Installation & Local Setup

1. Clone your GitHub repository and open the `ai-spam-detector` folder in your terminal.
2. Install all required packages from `requirements.txt` using `pip`.
3. Launch the Streamlit app with `streamlit run app.py`.
4. Open the local URL shown in your terminal (typically `http://localhost:8501`).

> **Note:** On the first run, `kagglehub` automatically downloads both public datasets and caches the trained model in memory. Subsequent runs are instant.

---

## ☁️ Deployment (Streamlit Community Cloud)

1. Push `app.py`, `requirements.txt`, `README.md`, and `.streamlit/config.toml` to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, branch (`main`), and main file path (`app.py`).
4. Click **Deploy!** — Streamlit Cloud installs dependencies and serves your app live.

---

## 🎓 Quick Viva / Presentation Guide

- **Why Naive Bayes instead of deep learning?** Fast training, tiny memory footprint, strong accuracy (~98.3%) on text classification, and directly interpretable word probabilities.
- **Why `vectorizer.transform()` instead of `fit_transform()` on user input?** `fit_transform()` rebuilds the vocabulary from scratch; `transform()` maps the new message onto the exact 5,000-word vocabulary the model was trained on.
- **Why `@st.cache_resource`?** Streamlit re-runs the entire Python script on every interaction. Caching prevents re-downloading datasets and re-training the model on every button click.
- **Why `st.session_state`?** Preserves the text box content and check history table across Streamlit script reruns.

---

## 🤖 AI Recreation Master Prompt

Build a complete, deployment-ready "AI Spam Detector" web application in Python using Streamlit and Scikit-learn, designed for a 1st-year B.E. CSE student presentation/hackathon.

- **Project Files:** `requirements.txt`, `.streamlit/config.toml` (Amber Defense dark theme), `app.py` (with detailed 1st-year CS comments), and `README.md`.
- **ML Pipeline:** Download `uciml/sms-spam-collection-dataset` and `venky73/spam-mails-dataset` via `kagglehub`, deduplicate (~10,162 unique messages), vectorize with `TfidfVectorizer(ngram_range=(1, 2), max_features=5000)`, train `MultinomialNB()`, and cache with `@st.cache_resource`.
- **Visual Theme ("Amber Defense"):** Deep obsidian background (`#0D0B07`) with inline SVG neural-network mesh data URI, warm amber-glow borders (`#F59E0B`), gradient primary button, glowing verdict banners, 3 metric cards, gradient probability bar, and amber/green pill badges.
- **UI & Features:** Sidebar with model specs and history clear button; 3 tabs (`Live Analyzer` with 20 Spam / 20 Safe silently verified ≥80% examples + Custom Message + inline trigger-word explainability, `Model Insights` with dark-themed Matplotlib bar chart of top 12 spam indicator terms, and `Session History` table via `st.session_state`).

---

## 👤 Author

Built by **Ayush Kumar** — 1st-Year B.E. CSE Student, Siddaganga Institute of Technology (SIT), Tumkur.
