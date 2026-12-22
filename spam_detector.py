# Simple Email Spam Detector (Naive Bayes - Pure Python)

# 1. Training emails (spam vs normal)
spam_emails = [
    "Congratulations you won a free prize claim now",
    "Urgent bank account locked click link to verify password",
    "Win free cash reward today limited offer claim now",
    "Exclusive discount buy now cheap deal limited time",
    "Free gift card worth 500 click link to claim bonus",
    "Final notice unclaimed lottery prize expires urgent reply",
    "Make fast money work from home free bonus offer",
    "Alert unusual login verify account password link now",
    "Cheap loan approved zero interest apply link today",
    "Warning bank account suspended verify password urgent",
    "Urgent otp alert verify kyc link immediately to avoid block",
    "Secret cash bonus unlocked win free credit now",
]

normal_emails = [
    "Hi team please check attached project report for tomorrow meeting",
    "Are you free for lunch after class tomorrow",
    "Reminder our project presentation slides are due Friday morning",
    "Thanks please send class notes for the exam",
    "Can we shift our meeting to Thursday afternoon",
    "Did you finish the python assignment let us compare",
    "Mom asked if you are coming home for dinner weekend",
    "Professor uploaded lecture slides on the college portal",
    "Library books are ready for pickup at main desk",
    "Good morning class lab session shifted to room 204",
    "Happy birthday hope you have great day with friends",
    "Please share pdf copy of chapter notes when free",
]

# Common filler words to ignore
ignore_words = {
    "the", "is", "a", "an", "to", "in", "for", "of", "and", "on",
    "your", "you", "my", "are", "at", "with", "this", "it", "us",
    "we", "our", "from", "by", "be", "if", "can", "please",
}

# 2. Clean text (lowercase, remove symbols, skip filler words)
def clean_text(text):
    text = text.lower()
    for ch in ".,!?:;\"'()[]{}-$₹/%":
        text = text.replace(ch, " ")
    return [w for w in text.split() if w not in ignore_words]

# 3. Train by counting words in Spam vs Normal emails
spam_counts = {}
normal_counts = {}

for email in spam_emails:
    for word in clean_text(email):
        spam_counts[word] = spam_counts.get(word, 0) + 1

for email in normal_emails:
    for word in clean_text(email):
        normal_counts[word] = normal_counts.get(word, 0) + 1

all_words = set(spam_counts) | set(normal_counts)
total_spam_words = sum(spam_counts.values())
total_normal_words = sum(normal_counts.values())
vocab_size = len(all_words)

# 4. Predict using Naive Bayes
def check_email(email):
    total_emails = len(spam_emails) + len(normal_emails)
    spam_prob = len(spam_emails) / total_emails
    normal_prob = len(normal_emails) / total_emails
    found_words = []

    for word in clean_text(email):
        if word in all_words:
            found_words.append(word)
            # "+ 1" prevents multiplying by zero if a word is missing in one list
            p_spam = (spam_counts.get(word, 0) + 1) / (total_spam_words + vocab_size)
            p_normal = (normal_counts.get(word, 0) + 1) / (total_normal_words + vocab_size)

            spam_prob *= p_spam
            normal_prob *= p_normal

            # Rescale so both probabilities always add up to 1 (100%)
            total = spam_prob + normal_prob
            spam_prob /= total
            normal_prob /= total

    if not found_words:
        return "UNSURE (no familiar words found)", 50.0, 50.0, found_words

    label = "SPAM" if spam_prob > normal_prob else "NOT SPAM"
    return label, spam_prob * 100, normal_prob * 100, found_words

# 5. Ask the user to type or paste an email
user_email = input("Enter or paste the email text: ").strip()

if not user_email:
    print("No text entered. Click Play again to test an email.")
else:
    result, spam_pct, normal_pct, found_words = check_email(user_email)
    print("\n--- Result ---")
    print("Email Checked   :", user_email)
    print("Prediction      :", result)
    print(f"Spam Chance     : {spam_pct:.1f}%")
    print(f"Not Spam Chance : {normal_pct:.1f}%")

    if found_words:
        print("\nWords used (Spam count vs Normal count):")
        for w in sorted(set(found_words)):
            print(f"  {w} -> Spam: {spam_counts.get(w, 0)} | Normal: {normal_counts.get(w, 0)}")