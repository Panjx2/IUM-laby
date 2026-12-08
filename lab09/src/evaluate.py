import argparse
import json
import os
import sys
from pathlib import Path

import joblib
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

from data_prep import TEST_PATH, load_split

# katalog glowny projektu (jeden poziom nad src/)
BASE_DIR = Path(__file__).resolve().parent.parent

# sciezka modelu i pliku z metrykami ze zmiennych srodowiskowych
load_dotenv(BASE_DIR / ".env")
MODEL_PATH = BASE_DIR / os.environ["MODEL_PATH"]
METRICS_PATH = BASE_DIR / os.environ["METRICS_PATH"]


# metryki zapisanego modelu na zbiorze testowym
def compute_metrics(model, X_test, y_test):
    y_pred = model.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(float(precision), 4),
        "recall_macro": round(float(recall), 4),
        "f1_macro": round(float(f1), 4),
        "test_samples": len(y_test),
    }


# Lab. 9, zadanie 2 - prog jakosci: model przechodzi, gdy accuracy nie jest nizsze od progu
def passes(metrics, min_accuracy):
    return metrics["accuracy"] >= min_accuracy


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Ewaluacja modelu na zbiorze testowym")
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=0.0,
        help="prog jakosci: ponizej tej wartosci accuracy skrypt konczy sie kodem 1",
    )
    return parser.parse_args(argv)


# etap ewaluacji: python src/evaluate.py --min-accuracy 0.8
if __name__ == "__main__":
    args = parse_args()
    if not MODEL_PATH.exists():
        raise SystemExit(f"Brak modelu {MODEL_PATH} - najpierw uruchom: python src/train.py")
    model = joblib.load(MODEL_PATH)
    X_test, y_test = load_split(TEST_PATH)

    metrics = compute_metrics(model, X_test, y_test)
    # obok liczb zapisane jest to, co pozwala je zinterpretowac: parametr modelu i prog
    metrics["model_c"] = model.named_steps["clf"].C
    metrics["min_accuracy"] = args.min_accuracy
    metrics["passed"] = passes(metrics, args.min_accuracy)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(f"Model: {os.path.relpath(MODEL_PATH, BASE_DIR)}, zbior testowy: {len(X_test)} probek")
    print(classification_report(y_test, model.predict(X_test), digits=4, zero_division=0))
    print(f"Metryki zapisane do {os.path.relpath(METRICS_PATH, BASE_DIR)}")
    print(f"Accuracy: {metrics['accuracy']:.4f}, prog: {args.min_accuracy}")
    if not metrics["passed"]:
        # niezerowy kod wyjscia zatrzymuje pipeline na etapie Evaluate
        print("PROG JAKOSCI NIESPELNIONY - model odrzucony")
        sys.exit(1)
    print("Prog jakosci spelniony")
