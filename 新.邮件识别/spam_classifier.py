"""
Spam classifier: trains a Naive Bayes model on the UCI SMS Spam Collection.

Usage:
  python spam_classifier.py train        Download data, train, and save model.
  python spam_classifier.py predict      Paste or pipe an email; prints SPAM / NOT SPAM.
"""

import re
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
ZIP_PATH = HERE / "smsspamcollection.zip"
EXTRACT_DIR = HERE / "smsspamcollection"
RAW_FILE = EXTRACT_DIR / "SMSSpamCollection"
MODEL_PATH = HERE / "spam_model.joblib"
VECTORIZER_PATH = HERE / "vectorizer.joblib"


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------
def download_and_extract():
    if not RAW_FILE.exists():
        print("Downloading SMS Spam Collection ...")
        EXTRACT_DIR.mkdir(exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, ZIP_PATH)
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(EXTRACT_DIR)
        ZIP_PATH.unlink()


def load_raw_dataset():
    download_and_extract()
    records = []
    with open(RAW_FILE, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            label, _, text = line.partition("\t")
            records.append((label.strip(), text.strip()))
    return pd.DataFrame(records, columns=["label", "message"])


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\d+", "num", text)             # numbers → token
    text = re.sub(r"[^\w\s]", " ", text)            # punctuation → space
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train():
    print("Loading dataset ...")
    df = load_raw_dataset()
    y = df["label"].map({"ham": 0, "spam": 1})
    X = df["message"].apply(clean_text)

    print(f"  Messages: {len(X):,}   Spam: {(y==1).sum():,}   Ham: {(y==0).sum():,}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        stop_words=list(ENGLISH_STOP_WORDS),
        max_df=0.95,
        min_df=3,
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB(alpha=0.1)   # light Laplace smoothing
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nTest accuracy: {acc:.4f}  ({acc * 100:.1f} %)")
    print("\nConfusion matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_test, y_pred))
    print("\n" + classification_report(y_test, y_pred, target_names=["NOT SPAM", "SPAM"]))

    # Feature importance peek
    feature_names = vectorizer.get_feature_names()
    spam_inds = model.feature_log_prob_[1].argsort()[::-1]
    print("\nTop spam-indicator tokens:")
    for rank, idx in enumerate(spam_inds[:15], 1):
        print(f"  {rank:>2}. {feature_names[idx]}")

    # Save
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Vectorizer saved to {VECTORIZER_PATH}")


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict(text: str) -> Tuple[int, float]:
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        sys.exit("Model not found. Run `python spam_classifier.py train` first.")

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    proba = model.predict_proba(vec)[0]  # [P(ham), P(spam)]
    label = model.predict(vec)[0]         # 0 = ham, 1 = spam
    return int(label), float(proba[label])


def interactive_predict():
    print("Spam classifier — paste an email and press Enter (Ctrl+C to quit).\n")
    while True:
        try:
            text = input("Email > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        label, conf = predict(text)
        verdict = "SPAM" if label == 1 else "NOT SPAM"
        print(f"  -> {verdict}  (confidence: {conf:.4f})\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    if len(sys.argv) < 2 or sys.argv[1] not in {"train", "predict"}:
        print("Usage:  python spam_classifier.py train | predict")
        sys.exit(1)

    if sys.argv[1] == "train":
        train()
    else:
        interactive_predict()


if __name__ == "__main__":
    main()
