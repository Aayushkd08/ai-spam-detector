# Email Spam Detector

A Naive Bayes spam detector written in pure Python, with a Streamlit website.

## Folders

    app.py               website (start file)
    cli.py               console version, like the Colab notebook
    detector/data.py     training emails and filler words
    detector/model.py    cleaning, training and prediction
    ui/components.py     result card and word table
    ui/style.css         design
    .streamlit/          theme settings
    requirements.txt     what Streamlit Cloud installs

## Run on your computer

    pip install -r requirements.txt
    streamlit run app.py

## Put it on GitHub

1. Unzip the file.
2. On github.com choose New repository, name it `spam-detector`, keep it Public and create it.
3. Click "uploading an existing file".
4. Open the `spam-detector` folder, select everything inside it and drag it in. `app.py` must be at the top level of the repository.
5. Click Commit changes.

Folders starting with a dot (`.streamlit`) may be hidden on your computer. On Mac press Cmd+Shift+. to show them. If it does not upload, use Add file > Create new file, type `.streamlit/config.toml` and paste the contents.

## Publish with Streamlit

1. Go to share.streamlit.io and sign in with GitHub.
2. Click Create app and choose to deploy from a GitHub repository.
3. Repository: your `spam-detector`. Branch: `main`. Main file path: `app.py`.
4. Click Deploy.

## Demo inputs

| Input | Expected |
|---|---|
| Congratulations! You won a free prize, claim now | Spam |
| Urgent KYC alert, verify your OTP link immediately | Spam |
| Can we shift our meeting to Friday morning? | Not spam |
| Please send the class notes for tomorrow's exam | Not spam |
| zebra elephant giraffe | Unsure |

## Limitation

The model learns from only 24 short emails, so it can be wrong on real mail.
