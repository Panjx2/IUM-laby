import argparse

import pandas as pd
import pytest

from evaluate import compute_metrics, passes
from train import build_model, positive_float


@pytest.fixture
def zbior():
    # dwie latwo rozdzielne klasy: cecha x rozni sie o 10
    X = pd.DataFrame({"x": [0.0, 0.1, 0.2, 0.3, 10.0, 10.1, 10.2, 10.3]})
    y = pd.Series(["a"] * 4 + ["b"] * 4)
    return X, y


# Lab. 9, zadanie 2 - metryki i prog jakosci
def test_compute_metrics_on_separable_data(zbior):
    X, y = zbior
    metrics = compute_metrics(build_model(c=1.0).fit(X, y), X, y)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1_macro"] == 1.0
    assert metrics["test_samples"] == 8


def test_compute_metrics_counts_errors(zbior):
    X, y = zbior
    wrong = y.copy()
    wrong.iloc[0] = "b"  # jedna z osmiu etykiet niezgodna z przewidywaniem modelu
    metrics = compute_metrics(build_model(c=1.0).fit(X, y), X, wrong)
    assert metrics["accuracy"] == 0.875


@pytest.mark.parametrize(
    ("accuracy", "prog", "wynik"),
    [(0.85, 0.8, True), (0.8, 0.8, True), (0.79, 0.8, False), (1.0, 1.1, False)],
)
def test_passes_compares_accuracy_with_threshold(accuracy, prog, wynik):
    assert passes({"accuracy": accuracy}, prog) is wynik


# Lab. 9, zadanie 4 - parametr C musi byc dodatnia liczba
def test_positive_float_accepts_number():
    assert positive_float("0.5") == 0.5


@pytest.mark.parametrize("tekst", ["0", "-1", "abc", ""])
def test_positive_float_rejects_invalid_values(tekst):
    with pytest.raises(argparse.ArgumentTypeError):
        positive_float(tekst)


def test_build_model_uses_given_c():
    assert build_model(c=0.25).named_steps["clf"].C == 0.25
