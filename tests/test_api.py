import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tutortrace.api import app
from tutortrace.pipeline import save_pipeline
from tutortrace.schema import FEATURES, GROUP, LABELS, WINDOW_END, with_history

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def client(small_pipeline, tmp_path, monkeypatch):
    pipeline, _ = small_pipeline
    save_pipeline(pipeline, tmp_path / "model.pkl")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    with TestClient(app) as test_client:
        yield test_client


def load_example(name):
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("example", ["window.json", "window_with_history.json"])
def test_predict_returns_label_and_probabilities(client, example):
    payload = load_example(example)

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"next_state", "probabilities"}
    assert set(body["probabilities"]) == set(LABELS)
    assert sum(body["probabilities"].values()) == pytest.approx(1.0)
    assert body["next_state"] == max(body["probabilities"], key=body["probabilities"].get)


def test_predict_matches_pipeline_without_history(client, small_pipeline):
    pipeline, _ = small_pipeline
    payload = load_example("window.json")
    frame = pd.DataFrame([payload], columns=FEATURES)
    frame[GROUP] = 0
    frame[WINDOW_END] = frame.time_since_session_start_s
    expected = pipeline.predict_proba(with_history(frame)[list(pipeline.feature_names_in_)])[0]

    body = client.post("/predict", json=payload).json()

    assert [body["probabilities"][label] for label in pipeline.classes_] == pytest.approx(expected.tolist())


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.pop("code_events"),
        lambda p: p.update(unknown_field=1),
        lambda p: p.update(delete_ratio=1.5),
        lambda p: p.update(code_events="3"),
        lambda p: p.update(history=[dict(p, time_since_session_start_s=p["time_since_session_start_s"] + 5)]),
    ],
    ids=["missing", "extra", "out_of_range", "wrong_type", "future_history"],
)
def test_predict_rejects_invalid_payload(client, change):
    payload = load_example("window.json")
    change(payload)
    assert client.post("/predict", json=payload).status_code == 422
