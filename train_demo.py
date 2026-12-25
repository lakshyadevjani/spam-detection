"""Live training demo for presentations.

Trains all five spam models from scratch on spam.csv, prints progress and a
results table as it goes, and finishes with the combined (weighted vote) result.

It saves to demo_models/ and NEVER overwrites the real models in
spam_detector_ai/models/, so it is safe to run on stage.

Run from the project folder:
    python train_demo.py              # full dataset (slowest, most accurate)
    python train_demo.py --rows 4000  # faster demo on a 4000-message sample
"""
import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from spam_detector_ai.classifiers.logistic_regression_classifier import LogisticRegressionSpamClassifier
from spam_detector_ai.classifiers.naive_bayes_classifier import NaiveBayesClassifier
from spam_detector_ai.classifiers.random_forest_classifier import RandomForestSpamClassifier
from spam_detector_ai.classifiers.svm_classifier import SVMClassifier
from spam_detector_ai.classifiers.xgb_classifier import XGBSpamClassifier
from spam_detector_ai.loading_and_processing.data_loader import DataLoader
from spam_detector_ai.loading_and_processing.preprocessor import Preprocessor

ROOT = Path(__file__).parent
DATA = ROOT / "spam_detector_ai" / "data" / "spam.csv"
OUT = ROOT / "demo_models"

MODELS = [
    ("Naive Bayes", "naive_bayes", NaiveBayesClassifier),
    ("Logistic regression", "logistic_regression", LogisticRegressionSpamClassifier),
    ("SVM", "svm", SVMClassifier),
    ("XGBoost", "xgb", XGBSpamClassifier),
    ("Random forest", "random_forest", RandomForestSpamClassifier),
]


def step(msg):
    print(f"\n>> {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=None,
                    help="use only this many random messages (faster demo)")
    args = ap.parse_args()
    logging.disable(logging.CRITICAL)  # keep the console output clean for the audience

    step("1/4  Loading the dataset")
    df = DataLoader(str(DATA)).get_data()
    if args.rows:
        df = df.sample(n=min(args.rows, len(df)), random_state=0).reset_index(drop=True)
    print(f"     {len(df):,} messages  "
          f"({(df['label'] == 'spam').sum():,} spam, {(df['label'] != 'spam').sum():,} legitimate)")

    step("2/4  Cleaning the text (lowercase, remove stopwords, lemmatize)")
    t = time.time()
    data = Preprocessor().preprocess(df)
    print(f"     done in {time.time() - t:.0f}s")

    X_train, X_test, y_train, y_test = train_test_split(
        data["processed_text"], data["label"], test_size=0.2, random_state=0)
    print(f"     training set: {len(X_train):,} messages   "
          f"test set (never shown to the models): {len(X_test):,} messages")

    step("3/4  Training the five models")
    OUT.mkdir(exist_ok=True)
    y_test_arr = np.asarray(y_test) == "spam"  # True = spam
    results = []
    for pretty, key, cls in MODELS:
        print(f"     training {pretty:<20}", end="", flush=True)
        clf = cls()
        t = time.time()
        clf.train(X_train, y_train)
        secs = time.time() - t
        pred = clf.classifier.predict(clf.vectoriser.transform(X_test))
        encoder = getattr(clf, "label_encoder", None)  # XGBoost predicts encoded numbers
        if encoder is not None:
            pred = encoder.inverse_transform(pred)
        pred = np.asarray(pred) == "spam"  # True = spam
        acc = float((pred == y_test_arr).mean())
        ext = "json" if key == "xgb" else "joblib"
        clf.save_model(str(OUT / f"{key}_model.{ext}"), str(OUT / f"{key}_vectoriser.joblib"))
        results.append((pretty, acc, secs, pred))
        print(f"{secs:6.1f}s   accuracy on unseen messages: {acc:.2%}", flush=True)

    step("4/4  Combining the models (accuracy-weighted vote)")
    accs = np.array([r[1] for r in results])
    weights = accs / accs.sum()
    votes = np.vstack([r[3] for r in results]).astype(float)  # models x messages
    score = (weights[:, None] * votes).sum(axis=0)
    ensemble = score > 0.5
    ens_acc = float((ensemble == y_test_arr).mean())

    print("\n" + "=" * 56)
    print(f"{'Model':<24}{'Accuracy':>10}{'Train time':>14}")
    print("-" * 56)
    for pretty, acc, secs, _ in results:
        print(f"{pretty:<24}{acc:>10.2%}{secs:>13.1f}s")
    print("-" * 56)
    print(f"{'COMBINED (final)':<24}{ens_acc:>10.2%}")
    print("=" * 56)
    print(f"\nModels saved to: {OUT}  (the real models were not touched)")


if __name__ == "__main__":
    main()
