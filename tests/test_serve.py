import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

import serve


@pytest.fixture(scope="module")
def client():
    with TestClient(serve.app) as c:  # déclenche le chargement du modèle
        yield c


@pytest.fixture(scope="module")
def held_out():
    """Même découpage que train_tracked.py : ces images n'ont pas servi à l'entraînement."""
    digits = load_digits()
    _, x, _, y = train_test_split(
        digits.data, digits.target, test_size=0.2, random_state=42, stratify=digits.target
    )
    return x, y


def test_health_reports_the_served_model(client):
    meta = json.loads((serve.MODELS_DIR / "best_model.json").read_text(encoding="utf-8"))
    body = client.get("/").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["run_id"] == meta["run_id"]


def test_served_model_matches_its_recorded_accuracy(client, held_out):
    x, y = held_out
    predictions = [
        client.post("/predict", json={"pixels": row.tolist()}).json()["predicted_digit"] for row in x
    ]
    recorded = client.get("/").json()["test_accuracy"]
    assert np.mean(np.array(predictions) == y) == pytest.approx(recorded, abs=0.01)


def test_confidence_is_a_probability(client, held_out):
    body = client.post("/predict", json={"pixels": held_out[0][0].tolist()}).json()
    assert 0.0 <= body["confidence"] <= 1.0


@pytest.mark.parametrize("size", [0, 63, 65])
def test_wrong_image_size_is_rejected(client, size):
    assert client.post("/predict", json={"pixels": [0.0] * size}).status_code == 422
