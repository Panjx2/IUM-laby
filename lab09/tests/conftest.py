import os

# moduly czytaja konfiguracje ze zmiennych srodowiskowych juz przy imporcie, a pliku .env
# nie ma w repozytorium - testy ustawiaja wlasne wartosci, jesli zmienne nie sa ustawione
os.environ.setdefault("DATA_PATH", "data/wine.csv")
os.environ.setdefault("TRAIN_PATH", "data/train.csv")
os.environ.setdefault("TEST_PATH", "data/test.csv")
os.environ.setdefault("TEST_SIZE", "0.2")
os.environ.setdefault("RANDOM_SEED", "42")
os.environ.setdefault("MODEL_PATH", "models/model.pkl")
os.environ.setdefault("MODEL_MAX_ITER", "1000")
os.environ.setdefault("METRICS_PATH", "models/metrics.json")
