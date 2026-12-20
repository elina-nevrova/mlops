import io

import numpy as np
import pandas as pd
import pytest

from tests.conftest import to_csv_bytes
from tutortrace.data import prepare_windows
from tutortrace.modeling import HistoryClassifier, feature_matrix
from tutortrace.pipeline import build_pipeline, load_pipeline, save_pipeline
from tutortrace.schema import LABELS, MODEL_FEATURES, TARGET


def test_column_step_selects_model_features_in_order(small_pipeline):
    pipeline, frame = small_pipeline
    noisy = frame.assign(student_note="ignored")[["student_note", *reversed(MODEL_FEATURES)]]

    transformed = pipeline.named_steps["columns"].transform(noisy)

    assert isinstance(transformed, pd.DataFrame)
    assert list(transformed.columns) == list(MODEL_FEATURES)
    assert len(transformed) == len(frame)
    pd.testing.assert_frame_equal(transformed, frame[list(MODEL_FEATURES)], check_dtype=False)


def test_prediction_count_classes_and_probabilities(small_pipeline):
    pipeline, frame = small_pipeline
    sample = feature_matrix(frame.head(17))

    predictions = pipeline.predict(sample)
    probabilities = pipeline.predict_proba(sample)

    assert predictions.shape == (17,)
    assert set(predictions) <= set(LABELS)
    assert list(pipeline.classes_) == list(LABELS)
    assert probabilities.shape == (17, len(LABELS))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert tuple(pipeline.feature_names_in_) == MODEL_FEATURES


def test_history_classifier_routes_windows_without_history(small_pipeline):
    pipeline, frame = small_pipeline
    model = pipeline.named_steps["classifier"]
    assert isinstance(model, HistoryClassifier)
    features = feature_matrix(frame)
    no_history = features["time_since_session_start_s_lag1"] < 0
    assert no_history.any() and (~no_history).any()

    combined = model.predict_proba(features)

    np.testing.assert_allclose(combined[no_history], model.current_model_.predict_proba(features[no_history]))
    np.testing.assert_allclose(combined[~no_history], model.sequence_model_.predict_proba(features[~no_history]))


@pytest.mark.parametrize("name", ["majority", "logistic_regression", "random_forest"])
def test_baseline_pipelines_predict_one_label_per_row(windows, name):
    frame = prepare_windows(io.BytesIO(to_csv_bytes(windows)), "memory")
    pipeline = build_pipeline(name)
    if name == "random_forest":
        pipeline.set_params(classifier__randomforestclassifier__n_estimators=5)
    pipeline.fit(feature_matrix(frame), frame[TARGET])

    assert len(pipeline.predict(feature_matrix(frame))) == len(frame)


def test_save_and_load_keep_predictions(small_pipeline, tmp_path):
    pipeline, frame = small_pipeline
    sample = feature_matrix(frame)
    path = tmp_path / "nested" / "model.pkl"

    save_pipeline(pipeline, path)
    restored = load_pipeline(path)

    assert path.is_file()
    assert list(tmp_path.joinpath("nested").iterdir()) == [path]  # no leftover temporary file
    np.testing.assert_array_equal(restored.predict(sample), pipeline.predict(sample))
    np.testing.assert_allclose(restored.predict_proba(sample), pipeline.predict_proba(sample))
