import io

import numpy as np
import pandas as pd
import pytest

from tutortrace.pipeline import build_pipeline
from tutortrace.schema import FEATURES, GROUP, LABELS, TARGET, WINDOW_END

INTEGER_FEATURES = {
    "code_events", "terminal_runs", "terminal_errors", "test_results", "query_count",
    "query_count_so_far", "net_code_growth", "error_self_fix",
}


def make_windows(students=6, windows=10, seed=0, prefix="s"):
    """Small window-level frame in the TutorTrace CSV layout with every label present."""
    rng = np.random.default_rng(seed)
    rows = []
    for student in range(students):
        for step in range(windows):
            end = 30.0 + 5 * step
            row = {GROUP: f"{prefix}{student}", WINDOW_END: end}
            for name in FEATURES:
                row[name] = int(rng.integers(0, 5)) if name in INTEGER_FEATURES else float(rng.uniform(0, 1))
            row["time_since_session_start_s"] = end
            row["delete_ratio"] = float(rng.uniform(0, 1))
            row[TARGET] = LABELS[(student + step) % len(LABELS)]
            rows.append(row)
    return pd.DataFrame(rows)


def to_csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8")


class FakeS3:
    """Minimal stand-in for a boto3 S3 client that serves CSV bytes by bucket and key."""

    def __init__(self, objects):
        self.objects = objects
        self.requests = []

    def get_object(self, Bucket, Key):
        self.requests.append((Bucket, Key))
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}


@pytest.fixture
def windows():
    return make_windows()


@pytest.fixture
def fake_s3():
    return FakeS3


@pytest.fixture(scope="session")
def small_pipeline():
    """A quickly fitted copy of the production Pipeline (history model with fallback)."""
    from tutortrace.data import prepare_windows
    from tutortrace.modeling import feature_matrix

    frame = prepare_windows(io.BytesIO(to_csv_bytes(make_windows(students=8, windows=12))), "memory")
    pipeline = build_pipeline("history_balanced")
    pipeline.set_params(
        classifier__sequence_model__max_iter=10,
        classifier__sequence_model__min_samples_leaf=5,
        classifier__current_model__randomforestclassifier__n_estimators=10,
    )
    return pipeline.fit(feature_matrix(frame), frame[TARGET]), frame
