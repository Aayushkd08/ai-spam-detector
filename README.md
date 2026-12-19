# 🛡️ AI Spam Detector

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Theme](https://img.shields.io/badge/Theme-Amber%20Defense-F59E0B)
![Accuracy](https://img.shields.io/badge/Accuracy-~98.3%25-22C55E)

An interactive **SMS & Email Spam Detection** web application powered by **Multinomial Naive Bayes** and **TF-IDF (1–2 n-grams)**, featuring real-time trigger-word explainability, model insights, and the custom **Amber Defense** dark UI theme.

🌐 **Live Demo:** [aispamdetectorr.streamlit.app](https://aispamdetectorr.streamlit.app)

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Key Features](#-key-features)
- [How It Works (Architecture)](#-how-it-works-architecture)
- [Machine Learning Pipeline](#-machine-learning-pipeline)
- [Visual Theme: Amber Defense](#-visual-theme-amber-defense)
- [Project Structure](#-project-structure)
- [Installation & Local Setup](#-installation--local-setup)
- [Deployment (Streamlit Community Cloud)](#-deployment-streamlit-community-cloud)
- [Dependencies](#-dependencies)
- [Quick Viva / Presentation Guide](#-quick-viva--presentation-guide)
- [Author](#-author)

---

## 🔍 Overview

Spam SMS and phishing emails continue to be one of the most common digital security threats. **AI Spam Detector** provides a fast, transparent, zero-cost way to classify any message as **SPAM** or **SAFE (Ham)**—and unlike black-box classifiers, it explicitly highlights the exact words that triggered the AI's decision.

Built as a **1st-year B.E. CSE AI Micro-Project / Hackathon Prototype** with clean, heavily commented code designed for easy learning and presentation.

---

## ✨ Key Features

- **Real-Time Classification:** Paste any SMS or email to receive an instant **SPAM** or **SAFE (HAM)** verdict along with exact probability scores and a dynamic gradient probability bar.
- **Explainable AI (Trigger-Word Highlighting):** Uses log-probability ratios to highlight spam-trigger words in **amber badges** and safe words in **green badges** directly inside your original message.
- **Verified Quick Examples:** Choose from **20 Spam** and **20 Safe** sample messages. On click, the app silently filters candidates against the live model (`>= 80%` confidence) and loads a random verified example.
- **Custom Message Mode:** Dedicated **Custom Message** and **Clear** buttons for rapid live testing.
- **Model Insights Tab:** Displays a dark-themed **Matplotlib** horizontal bar chart of the **Top 12 Spam Indicator Terms** learned by the model.
- **Session History Tab:** Automatically logs every analyzed message in `st.session_state` with timestamp, verdict, spam probability, and message preview (with a one-click clear button in the sidebar).
- **Amber Defense Theme:** Custom obsidian-and-amber UI featuring an inline SVG neural-network mesh background, glowing metric cards, and warm accent borders—no external image assets required.

---

## 🏗️ How It Works (Architecture)

```text
Kaggle Datasets (SMS + Email)
        │
        ▼
  Pandas Cleaning & Deduplication (~10,162 unique messages)
        │
        ▼
  TfidfVectorizer (1–2 n-grams, max 5,000 features)
        │
        ▼
  Multinomial Naive Bayes (MultinomialNB) Classifier
        │
        ▼  [Cached in memory with @st.cache_resource]
  Streamlit UI ("Amber Defense" Theme)
   ├── Tab 1: Live Analyzer (Verdict, Metric Cards, Probability Bar, Word Highlighting)
   ├── Tab 2: Model Insights (Top 12 Spam Indicator Terms Chart)
   └── Tab 3: Session History (Live Check Log Table)
