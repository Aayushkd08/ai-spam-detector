with tab2:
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
