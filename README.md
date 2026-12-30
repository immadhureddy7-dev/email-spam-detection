# Email Spam Detection

A simple, beginner-friendly email spam classifier using **TF-IDF** and **scikit-learn** (comparing **Naive Bayes** vs **Logistic Regression**).

## Files
- `data/emails.csv` — Real email dataset from the Apache SpamAssassin Public Corpus (plus 60 modern starter examples), formatted as `label,text`.
- `train.py` — Compares Naive Bayes vs Logistic Regression, prints accuracy/precision/recall/F1, and saves the best model to `model.joblib`.
- `predict.py` — Checks emails from the terminal (supports multi-line paste and shows top spam/normal clue words).
- `app.py` — Simple Streamlit web page to paste an email and check it in your browser.
- `requirements.txt` — Python dependencies.

## How to Run (PowerShell)

1. **Train the model** (already done — re-run anytime you update `data/emails.csv`):
   ```powershell
   py -3.13 train.py
   ```
2. **Run in the terminal (multi-line mode):**
   ```powershell
   py -3.13 predict.py
   ```
   Paste an email, then press **Enter** on a blank line to check it. Type `exit` to quit.

   Or check one email directly:
   ```powershell
   py -3.13 predict.py "Congratulations! Click here to claim your free gift card!"
   ```
3. **Run the simple web page (Streamlit):**
   ```powershell
   py -3.13 -m streamlit run app.py
   ```

> If you use a fresh Python environment without packages installed, run `pip install -r requirements.txt` first.

## Deploy for Free (Streamlit Community Cloud)
1. Push this project (including `model.joblib` and `requirements.txt`) to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **New app**.
3. Pick your repository and set **Main file path** to `app.py`, then click **Deploy**.
