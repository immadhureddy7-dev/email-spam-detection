import streamlit as st
from predict import analyze_email, load_model

st.set_page_config(page_title="Email Spam Detector", page_icon="📧", layout="centered")


@st.cache_resource
def get_model():
    return load_model()


st.title("📧 Email Spam Detector")
st.write("Paste an email below to check whether it looks like **Spam** or **Not Spam**.")

SAMPLE_SPAM = (
    "URGENT: Congratulations! You have won a $1,000 gift card. "
    "Click here immediately to verify your bank account and claim your free prize!"
)
SAMPLE_HAM = (
    "Hi team,\n"
    "Just a reminder that our project standup is tomorrow at 10 AM in Room B.\n"
    "Please bring your status updates. Thanks!"
)

if "email_text" not in st.session_state:
    st.session_state.email_text = ""

col1, col2, col3 = st.columns(3)
with col1:
    if st.button("Try spam example", use_container_width=True):
        st.session_state.email_text = SAMPLE_SPAM
with col2:
    if st.button("Try normal example", use_container_width=True):
        st.session_state.email_text = SAMPLE_HAM
with col3:
    if st.button("Clear", use_container_width=True):
        st.session_state.email_text = ""

email_text = st.text_area(
    "Email text (subject + body)",
    key="email_text",
    height=180,
    max_chars=10000,
    placeholder="Paste the email subject and message here...",
)

st.caption("Privacy note: Do not paste passwords, OTPs, or sensitive info. Submitted emails are not saved.")

if st.button("Check Email", type="primary", use_container_width=True):
    cleaned = email_text.strip()
    if not cleaned:
        st.warning("Please paste some email text first.")
    else:
        try:
            model = get_model()
        except FileNotFoundError:
            st.error("Model file `model.joblib` not found. Run `py -3.13 train.py` first.")
            st.stop()

        label, spam_prob, spam_words, ham_words = analyze_email(model, cleaned)

        st.divider()
        if label == "spam":
            st.error(f"**Result: SPAM** ({spam_prob:.1%} spam probability)")
        else:
            st.success(f"**Result: NOT SPAM (ham)** ({spam_prob:.1%} spam probability)")

        st.progress(spam_prob, text=f"Spam score: {spam_prob:.1%}")

        left, right = st.columns(2)
        with left:
            st.subheader("Spam clues")
            if spam_words:
                for word, _ in spam_words:
                    st.write(f"- `{word}`")
            else:
                st.caption("No strong spam words found.")
        with right:
            st.subheader("Normal clues")
            if ham_words:
                for word, _ in ham_words:
                    st.write(f"- `{word}`")
            else:
                st.caption("No strong normal words found.")
