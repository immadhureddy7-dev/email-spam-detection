import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_PATH = "data/emails.csv"
MODEL_PATH = "model.joblib"


def make_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=20000)),
        ("clf", classifier),
    ])


def main():
    # 1. Load dataset
    df = pd.read_csv(DATA_PATH).dropna(subset=["label", "text"])
    X = df["text"].astype(str)
    y = df["label"].astype(str).str.strip().str.lower()

    print(f"Loaded {len(df)} emails ({(y == 'spam').sum()} spam, {(y == 'ham').sum()} ham)\n")

    # 2. Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Compare two simple, fast models
    candidates = {
        "Naive Bayes": make_pipeline(MultinomialNB()),
        "Logistic Regression": make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced")),
    }

    best_name = None
    best_model = None
    best_preds = None
    best_f1 = -1.0

    print(f"{'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1 (spam)':>10}")
    print("-" * 63)

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, pos_label="spam", zero_division=0)
        rec = recall_score(y_test, preds, pos_label="spam", zero_division=0)
        f1 = f1_score(y_test, preds, pos_label="spam", zero_division=0)

        print(f"{name:<22} {acc:>8.2%} {prec:>9.2%} {rec:>7.2%} {f1:>9.2%}")

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_model = pipeline
            best_preds = preds

    # 4. Show detailed results for the winner
    print(f"\nBest model: {best_name} (spam F1 = {best_f1:.2%})")
    print("\nClassification Report:")
    print(classification_report(y_test, best_preds, zero_division=0))
    print("Confusion Matrix (rows=actual [ham, spam], cols=predicted [ham, spam]):")
    print(confusion_matrix(y_test, best_preds, labels=["ham", "spam"]))

    # 5. Save the best model
    joblib.dump(best_model, MODEL_PATH)
    print(f"\nSaved {best_name} to {MODEL_PATH}")


if __name__ == "__main__":
    main()
