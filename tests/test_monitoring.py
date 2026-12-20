import io

import numpy as np
import pandas as pd
import pytest

from tutortrace import monitoring
from tutortrace.batch import PREDICTION, predict_windows
from tutortrace.schema import GROUP, LABELS, TARGET, WINDOW_END


def predictions(classes, confidence=0.8, labels=None):
    frame = pd.DataFrame({PREDICTION: classes})
    for label in LABELS:
        other = (1 - confidence) / (len(LABELS) - 1)
        frame[f"prob_{label}"] = np.where(frame[PREDICTION] == label, confidence, other)
    if labels is not None:
        frame[TARGET] = labels
    return frame


def test_batch_predictions_have_one_row_per_window(small_pipeline):
    pipeline, frame = small_pipeline

    result = predict_windows(pipeline, frame)

    assert len(result) == len(frame)
    assert list(result.columns) == [GROUP, WINDOW_END, PREDICTION, *[f"prob_{x}" for x in LABELS], TARGET]
    assert set(result[PREDICTION]) <= set(LABELS)
    np.testing.assert_allclose(result.filter(like="prob_").sum(axis=1), 1, atol=1e-3)


def test_read_predictions_validates_columns():
    good = predictions(["testing", "thinking"]).to_csv(index=False)
    assert len(monitoring.read_predictions(io.StringIO(good))) == 2
    with pytest.raises(ValueError, match="next_state"):
        monitoring.read_predictions(io.StringIO("label\nx\n"))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        monitoring.read_predictions(io.StringIO("next_state,prob_testing\ntesting,1.5\n"))


def test_summary_counts_confidence_and_quality():
    frame = predictions(["testing"] * 3 + ["thinking"], confidence=0.4, labels=["testing"] * 4)
    frame[GROUP] = [1, 1, 2, 2]

    info = monitoring.summary(frame)
    scores = monitoring.quality(frame)

    assert info["objects"] == 4 and info["students"] == 2
    assert info["top_class"] == "testing" and info["top_class_share"] == 0.75
    assert info["mean_confidence"] == pytest.approx(0.4)
    assert info["low_confidence_share"] == 1.0
    assert scores["labeled_objects"] == 4 and scores["accuracy"] == 0.75
    assert monitoring.quality(frame.drop(columns=TARGET)) is None


def test_identical_samples_show_no_shift():
    frame = predictions(list(LABELS) * 20)

    result = monitoring.compare(frame, frame.copy())

    assert result["psi"] == pytest.approx(0)
    assert result["js_distance"] == pytest.approx(0, abs=1e-6)
    assert result["chi2_p_value"] == pytest.approx(1)
    assert result["psi_level"] == "стабильно"


def test_shifted_sample_is_detected():
    base = predictions(["implementing"] * 80 + ["testing"] * 20, confidence=0.9)
    new = predictions(["implementing"] * 30 + ["testing"] * 50 + ["thinking"] * 20, confidence=0.5)

    counts, shares = monitoring.class_distribution({"base": base, "new": new})
    result = monitoring.compare(base, new)

    assert counts.loc["thinking", "base"] == 0 and counts.loc["thinking", "new"] == 20
    np.testing.assert_allclose(shares.sum(), 1)
    assert result["psi"] > 0.25 and result["psi_level"] == "сильный сдвиг"
    assert result["chi2_p_value"] < 1e-6
    assert result["max_share_shift_class"] == "implementing"
    assert result["mean_confidence_diff"] == pytest.approx(-0.4)
    assert result["confidence_ks"] == pytest.approx(1)
