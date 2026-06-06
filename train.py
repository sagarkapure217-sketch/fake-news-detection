"""
train.py
========
End-to-end training pipeline for Fake News Detection.

Pipeline
--------
1.  Load the Fake / Real news CSVs (auto-downloaded if missing).
2.  Preprocess text with preprocess.py.
3.  TF-IDF vectorisation.
4.  Train Logistic Regression.
5.  Evaluate → accuracy, precision, recall, F1.
6.  Save model artefacts to  models/

Usage
-----
    python train.py
"""

import os
import sys
import pickle

import numpy as np
import pandas as pd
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
from sklearn.feature_extraction.text import TfidfVectorizer

from preprocess import preprocess_series

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR   = "data"
MODEL_DIR  = "models"
FAKE_CSV   = os.path.join(DATA_DIR, "Fake.csv")
TRUE_CSV   = os.path.join(DATA_DIR, "True.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "lr_model.pkl")
TFIDF_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")

# ────────────────────────────────────────────────────────────────────────────
# 1.  Dataset loading
# ────────────────────────────────────────────────────────────────────────────

def _ensure_dataset() -> None:
    """
    Ensure Fake.csv and True.csv exist.

    Priority:
      1. Already present (Kaggle download or previous generation).
      2. Generate a realistic synthetic dataset locally.

    To use the real Kaggle dataset (~44k articles, higher accuracy):
      Download from https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset
      and place Fake.csv + True.csv in the  data/  folder, then re-run train.py.
    """
    if os.path.exists(FAKE_CSV) and os.path.exists(TRUE_CSV):
        return   # already available

    print("  Dataset CSVs not found. Generating synthetic sample dataset ...")
    print("  (For best results, use the real Kaggle dataset: "
          "https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset)")

    # Import and run the generator
    sys.path.insert(0, os.path.dirname(__file__))
    from data.generate_sample_dataset import generate
    generate(n_fake=3000, n_real=3000)
    print("  [OK]  Synthetic dataset ready.")


def load_data() -> pd.DataFrame:
    """
    Load and merge Fake.csv + True.csv into one DataFrame.

    Returns
    -------
    pd.DataFrame
        Columns: text (str), label (int)  –  0 = REAL, 1 = FAKE
    """
    _ensure_dataset()

    fake_df = pd.read_csv(FAKE_CSV)
    true_df = pd.read_csv(TRUE_CSV)

    # Combine title + text for richer features
    fake_df["text"] = fake_df.get("title", "").fillna("") + " " + fake_df.get("text", "").fillna("")
    true_df["text"] = true_df.get("title", "").fillna("") + " " + true_df.get("text", "").fillna("")

    fake_df["label"] = 1   # FAKE
    true_df["label"] = 0   # REAL

    df = pd.concat([fake_df[["text", "label"]], true_df[["text", "label"]]], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)   # shuffle

    print(f"\n  Dataset loaded  ->  {len(df):,} articles  "
          f"({fake_df.shape[0]:,} FAKE  |  {true_df.shape[0]:,} REAL)")
    return df


# ────────────────────────────────────────────────────────────────────────────
# 2.  Preprocessing
# ────────────────────────────────────────────────────────────────────────────

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    print("\n  Preprocessing text ...  (this may take a minute)")
    df["clean_text"] = preprocess_series(df["text"])
    # Drop empty rows that might appear after cleaning
    df = df[df["clean_text"].str.strip() != ""].reset_index(drop=True)
    print(f"  [OK]  Preprocessing done  ->  {len(df):,} articles remaining")
    return df


# ────────────────────────────────────────────────────────────────────────────
# 3.  TF-IDF Vectorisation
# ────────────────────────────────────────────────────────────────────────────

def vectorise(X_train, X_test):
    print("\n  Fitting TF-IDF vectorizer ...")
    tfidf = TfidfVectorizer(
        max_features=50_000,
        ngram_range=(1, 2),   # unigrams + bigrams
        sublinear_tf=True,    # apply log normalisation
    )
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec  = tfidf.transform(X_test)
    print(f"  [OK]  Vocabulary size: {len(tfidf.vocabulary_):,}")
    return tfidf, X_train_vec, X_test_vec


# ────────────────────────────────────────────────────────────────────────────
# 4.  Model training
# ────────────────────────────────────────────────────────────────────────────

def train_model(X_train_vec, y_train):
    print("\n  Training Logistic Regression ...")
    model = LogisticRegression(
        max_iter=1_000,
        C=5.0,
        solver="lbfgs",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train_vec, y_train)
    print("  [OK]  Training complete")
    return model


# ────────────────────────────────────────────────────────────────────────────
# 5.  Evaluation
# ────────────────────────────────────────────────────────────────────────────

def evaluate(model, X_test_vec, y_test) -> dict:
    y_pred = model.predict(X_test_vec)

    metrics = {
        "Accuracy" : round(accuracy_score(y_test, y_pred)  * 100, 2),
        "Precision": round(precision_score(y_test, y_pred) * 100, 2),
        "Recall"   : round(recall_score(y_test, y_pred)    * 100, 2),
        "F1 Score" : round(f1_score(y_test, y_pred)        * 100, 2),
    }

    print("\n" + "=" * 46)
    print("  MODEL EVALUATION")
    print("=" * 46)
    for k, v in metrics.items():
        print(f"  {k:<12}:  {v:.2f} %")
    print("=" * 46)
    print("\n  Classification Report:\n")
    print(
        classification_report(
            y_test, y_pred, target_names=["REAL", "FAKE"]
        )
    )
    print("  Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"  [[TN={cm[0,0]}  FP={cm[0,1]}]\n"
          f"   [FN={cm[1,0]}  TP={cm[1,1]}]]\n")
    return metrics


# ────────────────────────────────────────────────────────────────────────────
# 6.  Save artefacts
# ────────────────────────────────────────────────────────────────────────────

def save_artefacts(model, tfidf) -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(TFIDF_PATH, "wb") as f:
        pickle.dump(tfidf, f)
    print(f"  [OK]  Model saved      ->  {MODEL_PATH}")
    print(f"  [OK]  Vectorizer saved ->  {TFIDF_PATH}")


def load_artefacts():
    """Load saved model and vectoriser. Used by app.py."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(TFIDF_PATH):
        raise FileNotFoundError(
            "Trained model not found. Please run  python train.py  first."
        )
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(TFIDF_PATH, "rb") as f:
        tfidf = pickle.load(f)
    return model, tfidf


# ────────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("\n" + "=" * 46)
    print("  FAKE NEWS DETECTION - TRAINING PIPELINE")
    print("=" * 46)

    # 1. Load
    df = load_data()

    # 2. Preprocess
    df = preprocess_data(df)

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"],
        test_size=0.2, random_state=42, stratify=df["label"]
    )
    print(f"\n  Train size : {len(X_train):,}")
    print(f"  Test size  : {len(X_test):,}")

    # 4. Vectorise
    tfidf, X_train_vec, X_test_vec = vectorise(X_train, X_test)

    # 5. Train
    model = train_model(X_train_vec, y_train)

    # 6. Evaluate
    evaluate(model, X_test_vec, y_test)

    # 7. Save
    print("\n  Saving model artefacts ...")
    save_artefacts(model, tfidf)

    print("\n  All done! Run  'streamlit run app.py'  to launch the UI.\n")


if __name__ == "__main__":
    main()
