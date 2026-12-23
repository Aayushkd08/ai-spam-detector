# Console version, same behaviour as the Colab notebook.  Run: python cli.py
from detector import check_email, spam_counts, normal_counts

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
