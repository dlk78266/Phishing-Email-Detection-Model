#!/usr/bin/env python3
"""
Phishing Email Detection Model (Mini Project)

- Loads a labeled dataset of phishing and legitimate emails
- Extracts text features (TF-IDF) and handcrafted features
  (URL count, suspicious keyword count, exclamation marks, etc.)
- Trains a classifier (Logistic Regression)
- Reports accuracy, classification report, and confusion matrix
- Lets you classify your own custom email text
"""

import re
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

DATASET_PATH = "emails_dataset.csv"

# Keywords commonly seen in phishing emails
SUSPICIOUS_KEYWORDS = [
    "verify", "account", "password", "urgent", "suspended", "click here",
    "confirm", "bank", "security", "win", "prize", "free", "congratulations",
    "update", "login", "limited time", "act now", "alert", "claim",
    "restricted", "unauthorized",
]


def extract_custom_features(texts):
    """Extract handcrafted numeric features from a list of email texts."""
    features = []
    for text in texts:
        lower = text.lower()

        # Count of URLs
        num_urls = len(re.findall(r"http[s]?://\S+", lower))

        # Count of suspicious keywords
        keyword_count = sum(lower.count(word) for word in SUSPICIOUS_KEYWORDS)

        # Count of exclamation marks
        num_exclamations = text.count("!")

        # Number of uppercase words (e.g., URGENT, FINAL NOTICE)
        num_upper_words = sum(1 for w in text.split() if w.isupper() and len(w) > 1)

        # Email length (word count)
        length = len(text.split())

        features.append([num_urls, keyword_count, num_exclamations, num_upper_words, length])

    return np.array(features, dtype=float)


def load_data(path):
    df = pd.read_csv(path)
    df["label"] = df["label"].str.strip().str.lower()
    return df


def build_feature_matrix(texts, vectorizer, fit=False):
    """Combine TF-IDF text features with custom numeric features."""
    if fit:
        tfidf_matrix = vectorizer.fit_transform(texts)
    else:
        tfidf_matrix = vectorizer.transform(texts)

    custom_features = extract_custom_features(texts)
    custom_sparse = csr_matrix(custom_features)

    return hstack([tfidf_matrix, custom_sparse])


def main():
    print("[*] Loading dataset...")
    df = load_data(DATASET_PATH)
    print(f"[*] Loaded {len(df)} emails "
          f"({(df['label'] == 'phishing').sum()} phishing, "
          f"{(df['label'] == 'legitimate').sum()} legitimate)")

    X_text = df["text"].values
    y = df["label"].values

    # Split into train/test sets
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=0.25, random_state=42, stratify=y
    )

    # TF-IDF vectorizer
    vectorizer = TfidfVectorizer(stop_words="english", max_features=500)

    print("[*] Extracting features (TF-IDF + URL/keyword/length features)...")
    X_train = build_feature_matrix(X_train_text, vectorizer, fit=True)
    X_test = build_feature_matrix(X_test_text, vectorizer, fit=False)

    # Train classifier
    print("[*] Training Logistic Regression classifier...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\n" + "=" * 50)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("=" * 50)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion matrix
    labels = sorted(df["label"].unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("Confusion Matrix:")
    print(f"Labels order: {labels}")
    print(cm)

    # Plot and save confusion matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix - Phishing Email Detection")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    print("\n[*] Confusion matrix plot saved to: confusion_matrix.png")

    # Interactive / custom email prediction
    if len(sys.argv) > 1:
        custom_email = " ".join(sys.argv[1:])
        custom_features = build_feature_matrix([custom_email], vectorizer, fit=False)
        prediction = model.predict(custom_features)[0]
        probability = model.predict_proba(custom_features)[0]
        prob_dict = dict(zip(model.classes_, probability))

        print("\n" + "-" * 50)
        print("Custom Email Prediction")
        print("-" * 50)
        print(f"Email: {custom_email}")
        print(f"Prediction: {prediction.upper()}")
        print(f"Confidence: {prob_dict[prediction] * 100:.2f}%")
    else:
        print("\n[i] Tip: Pass an email text as an argument to classify it, e.g.:")
        print('    python phishing_detector.py "Your account has been suspended, click here to verify"')


if __name__ == "__main__":
    main()
