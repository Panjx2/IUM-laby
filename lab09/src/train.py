import argparse
import os
from pathlib import Path

import joblib
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import TRAIN_PATH, load_split

# katalog glowny projektu (jeden poziom nad src/)
BASE_DIR = Path(__file__).resolve().parent.parent

# sciezka zapisu i stale ustawienia modelu ze zmiennych srodowiskowych
load_dotenv(BASE_DIR / ".env")
MODEL_PATH = BASE_DIR / os.environ["MODEL_PATH"]
MODEL_MAX_ITER = int(os.environ["MODEL_MAX_ITER"])


# pipeline z lab. 2: skalowanie cech + regresja logistyczna
def build_model(c, max_iter=MODEL_MAX_ITER):
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=c, max_iter=max_iter)),
        ]
    )


def save_model(model, path=MODEL_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def positive_float(text):
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' nie jest liczba") from None
    if value <= 0:
        raise argparse.ArgumentTypeError(f"wartosc musi byc dodatnia, podano {text}")
    return value


# Lab. 9, zadanie 4 - sila regularyzacji podawana przy uruchomieniu (parametr builda)
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Trening modelu na zbiorze treningowym")
    parser.add_argument(
        "--c",
        type=positive_float,
        default=os.environ.get("MODEL_C", "1.0"),
        help="odwrotnosc sily regularyzacji regresji logistycznej (domyslnie MODEL_C albo 1.0)",
    )
    return parser.parse_args(argv)


# etap treningu: python src/train.py --c 1.0
if __name__ == "__main__":
    args = parse_args()
    X_train, y_train = load_split(TRAIN_PATH)
    model = build_model(c=args.c).fit(X_train, y_train)
    save_model(model)

    print(f"Parametr: C={args.c}, max_iter={MODEL_MAX_ITER}")
    print(model)
    print(
        f"\nTrening na {len(X_train)} probkach, "
        f"accuracy treningowe: {model.score(X_train, y_train):.4f}"
    )
    print(f"Model zapisany do {os.path.relpath(MODEL_PATH, BASE_DIR)}")
