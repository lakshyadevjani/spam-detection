"""Run the 5-model voting ensemble over spam.csv and save per-message results.

Usage (from the project root, venv active):
    python run_on_dataset.py            # held-out 20% test split (honest metrics)
    python run_on_dataset.py --all      # whole dataset (metrics inflated: models trained on 80%)
    python run_on_dataset.py --limit 500
"""
import argparse
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from spam_detector_ai.logger_config import init_logging
from spam_detector_ai.prediction.predict import VotingSpamDetector
from spam_detector_ai.training.train_models import ModelTrainer

ROOT = Path(__file__).parent
DATA = ROOT / "spam_detector_ai" / "data" / "spam.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="use the whole dataset instead of the test split")
    ap.add_argument("--limit", type=int, default=None, help="only process the first N rows")
    ap.add_argument("--out", default="dataset_predictions.csv")
    args = ap.parse_args()

    # Same preprocessing + split the trainer used (test_size=0.2, random_state=0)
    processed = ModelTrainer(data_path=str(DATA), logger=init_logging()).preprocess_data_()
    _, test_idx = train_test_split(processed.index, test_size=0.2, random_state=0)
    raw = pd.read_csv(DATA)

    rows = raw.loc[processed.index] if args.all else raw.loc[test_idx]
    if args.limit:
        rows = rows.head(args.limit)
    print(f"Scoring {len(rows)} messages ({'whole dataset' if args.all else 'held-out test split'})...")

    detector = VotingSpamDetector()
    records, t0 = [], time.time()
    for i, (idx, r) in enumerate(rows.iterrows(), 1):
        res = detector.score(str(r["text"])).as_dict()
        rec = {"row": idx, "label": r["label"], "pred_spam": res["is_spam"], "score": round(res["score"], 4)}
        for v in res["votes"]:
            rec[v["classifier"]] = v["vote"]
        rec["text"] = str(r["text"])[:200].replace("\n", " ")
        records.append(rec)
        if i % 500 == 0:
            print(f"  {i}/{len(rows)}  ({time.time() - t0:.0f}s)")

    out = pd.DataFrame(records)
    out.to_csv(args.out, index=False, encoding="utf-8")

    y_true = out["label"].str.lower().eq("spam")
    print(f"\nSaved {args.out}  ({time.time() - t0:.0f}s total)")
    print(f"Ensemble accuracy: {accuracy_score(y_true, out['pred_spam']):.4f}")
    print(confusion_matrix(y_true, out["pred_spam"]))
    print(classification_report(y_true, out["pred_spam"], target_names=["ham", "spam"], digits=4))
    print("Per-model accuracy:")
    for m in ["naive_bayes", "random_forest", "svm", "logistic_regression", "xgb"]:
        print(f"  {m:22} {accuracy_score(y_true, out[m]):.4f}")


if __name__ == "__main__":
    main()
