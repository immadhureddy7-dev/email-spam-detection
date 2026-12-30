import sys
import joblib

MODEL_PATH = "model.joblib"


def load_model(path: str = MODEL_PATH):
    return joblib.load(path)


def explain_words(model, text: str, top_n: int = 5):
    """Return top words/phrases pushing this email toward spam or ham."""
    vectorizer = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    classes = list(clf.classes_)
    spam_idx = classes.index("spam")
    ham_idx = classes.index("ham")

    vec = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()

    # Get each feature's weight toward "spam" (positive = spam, negative = ham)
    if hasattr(clf, "coef_"):
        weights = clf.coef_[0]
        if spam_idx == 0:
            weights = -weights
    elif hasattr(clf, "feature_log_prob_"):
        weights = clf.feature_log_prob_[spam_idx] - clf.feature_log_prob_[ham_idx]
    else:
        return [], []

    indices = vec.indices
    data = vec.data
    scored = [(feature_names[i], float(w * weights[i])) for i, w in zip(indices, data)]

    spam_words = sorted((item for item in scored if item[1] > 0), key=lambda x: x[1], reverse=True)
    ham_words = sorted((item for item in scored if item[1] < 0), key=lambda x: x[1])
    return spam_words[:top_n], ham_words[:top_n]


def analyze_email(model, text: str, top_n: int = 5):
    """Predict label, spam probability, and top contributing words."""
    label = model.predict([text])[0]
    probs = model.predict_proba([text])[0]
    classes = list(model.classes_)
    spam_prob = float(probs[classes.index("spam")])
    spam_words, ham_words = explain_words(model, text, top_n=top_n)
    return label, spam_prob, spam_words, ham_words


def print_result(model, text: str) -> None:
    label, spam_prob, spam_words, ham_words = analyze_email(model, text)
    tag = "SPAM" if label == "spam" else "NOT SPAM (ham)"

    print(f"\nResult: {tag}")
    print(f"Spam probability: {spam_prob:.1%}")

    if spam_words:
        words = ", ".join(w for w, _ in spam_words)
        print(f"Top spam clues: {words}")
    if ham_words:
        words = ", ".join(w for w, _ in ham_words)
        print(f"Top normal clues: {words}")
    print()


def read_multiline_email():
    """Read multi-line input until the user enters a blank line (or 'exit')."""
    print("Paste email text (press Enter on an empty line to check, or type 'exit' to quit):")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if not lines and line.strip().lower() in {"exit", "quit"}:
            return None
        if line == "":
            if lines:
                break
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def main():
    model = load_model()

    # Single-shot mode: pass email text directly as an argument
    if len(sys.argv) > 1:
        print_result(model, " ".join(sys.argv[1:]))
        return

    # Interactive multi-line mode
    print("Email Spam Detector")
    print("-" * 42)
    while True:
        text = read_multiline_email()
        if text is None:
            break
        if text:
            print_result(model, text)


if __name__ == "__main__":
    main()
