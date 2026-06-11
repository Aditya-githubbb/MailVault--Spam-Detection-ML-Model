import pandas as pd
import numpy as np
import pickle
import json
import os
import re
import string

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, confusion_matrix,
                              classification_report)


def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', ' url ', text)
    text = re.sub(r'\d+', ' num ', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def train_and_save_model(csv_path='data.csv'):
    print("=" * 60)
    print("MailVault – Spam Detection Model Training")
    print("=" * 60)

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"'{csv_path}' not found. "
            "Place data.csv in the same folder as this script."
        )

    df = pd.read_csv(csv_path, encoding='latin-1')

    col_map = {}
    for c in df.columns:
        cl = c.strip().lower()
        if cl in ('category', 'label', 'class', 'v1'):
            col_map['label'] = c
        if cl in ('message', 'text', 'sms', 'v2'):
            col_map['text'] = c

    if 'label' not in col_map or 'text' not in col_map:
        raise ValueError(
            f"Could not find label/text columns. "
            f"Columns found: {list(df.columns)}"
        )

    df = df[[col_map['label'], col_map['text']]].copy()
    df.columns = ['label', 'text']
    df.dropna(inplace=True)

    df['label'] = df['label'].str.strip().str.lower()
    df = df[df['label'].isin(['spam', 'ham'])]

    print(f"\nDataset size : {len(df):,} samples")
    print(f"  Spam       : {(df['label']=='spam').sum():,}")
    print(f"  Ham        : {(df['label']=='ham').sum():,}")

    df['clean'] = df['text'].apply(preprocess_text)
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

    X_train, X_test, y_train, y_test = train_test_split(
        df['clean'], df['label_num'],
        test_size=0.20, random_state=42,
        stratify=df['label_num']
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2),
                                  max_features=8000,
                                  sublinear_tf=True)
    X_tr = vectorizer.fit_transform(X_train)
    X_te = vectorizer.transform(X_test)

    nb = MultinomialNB(alpha=0.1)
    nb.fit(X_tr, y_train)
    nb_pred = nb.predict(X_te)

    print("\n── Naive Bayes ───────────────────────────────────────")
    print(f"  Accuracy  : {accuracy_score(y_test, nb_pred):.4f}")
    print(f"  Precision : {precision_score(y_test, nb_pred):.4f}")
    print(f"  Recall    : {recall_score(y_test, nb_pred):.4f}")
    print("  Confusion Matrix:")
    print(confusion_matrix(y_test, nb_pred))

    lr = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    lr.fit(X_tr, y_train)
    lr_pred = lr.predict(X_te)

    print("\n── Logistic Regression ───────────────────────────────")
    print(f"  Accuracy  : {accuracy_score(y_test, lr_pred):.4f}")
    print(f"  Precision : {precision_score(y_test, lr_pred):.4f}")
    print(f"  Recall    : {recall_score(y_test, lr_pred):.4f}")
    print("  Confusion Matrix:")
    print(confusion_matrix(y_test, lr_pred))
    print("\nDetailed Report (Logistic Regression):")
    print(classification_report(y_test, lr_pred,
                                 target_names=['Ham', 'Spam']))

    os.makedirs('model', exist_ok=True)

    with open('model/vectorizer.pkl', 'wb') as f: pickle.dump(vectorizer, f)
    with open('model/nb_model.pkl',   'wb') as f: pickle.dump(nb, f)
    with open('model/lr_model.pkl',   'wb') as f: pickle.dump(lr, f)

    metrics = {
        "naive_bayes": {
            "accuracy" : round(accuracy_score(y_test, nb_pred), 4),
            "precision": round(precision_score(y_test, nb_pred), 4),
            "recall"   : round(recall_score(y_test, nb_pred), 4),
        },
        "logistic_regression": {
            "accuracy" : round(accuracy_score(y_test, lr_pred), 4),
            "precision": round(precision_score(y_test, lr_pred), 4),
            "recall"   : round(recall_score(y_test, lr_pred), 4),
        }
    }
    with open('model/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print("\n✓ Models saved to model/")
    print("  vectorizer.pkl  |  nb_model.pkl  |  lr_model.pkl  |  metrics.json")
    return metrics


if __name__ == '__main__':
    train_and_save_model()