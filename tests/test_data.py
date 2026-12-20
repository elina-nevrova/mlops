import io

import numpy as np
import pandas as pd
import pytest

from tutortrace import data
from tutortrace.schema import GROUP, LABELS, MODEL_FEATURES, TARGET, WINDOW_END

from tests.conftest import make_windows, to_csv_bytes


def test_parse_s3_uri():
    assert data.parse_s3_uri("s3://bucket/path/file.csv") == ("bucket", "path/file.csv")
    for bad in ("https://bucket/file.csv", "s3://bucket", "s3://bucket/file.csv?x=1"):
        with pytest.raises(ValueError):
            data.parse_s3_uri(bad)


def test_read_windows_from_mocked_s3_adds_history(windows, fake_s3):
    shuffled = windows.sample(frac=1, random_state=1).assign(extra_column=1)
    client = fake_s3({("bucket", "train.csv"): to_csv_bytes(shuffled)})

    frame = data.read_windows(client, "s3://bucket/train.csv")

    assert client.requests == [("bucket", "train.csv")]
    assert len(frame) == len(windows)
    assert "extra_column" not in frame
    assert set(MODEL_FEATURES) <= set(frame.columns)
    assert frame[GROUP].dtype == "string"

    ordered = frame.sort_values([GROUP, WINDOW_END])
    first = ordered.groupby(GROUP).head(1)
    later = ordered.drop(first.index)
    # The first window of a session has no history; later windows see the previous 5-second step.
    assert (first["time_since_session_start_s_lag1"] == -1).all()
    assert np.allclose(later["time_since_session_start_s_lag1"], 5.0)
    previous = ordered.groupby(GROUP)["code_events"].shift(1).loc[later.index]
    assert (later["code_events_lag1"] == previous).all()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: f.assign(**{TARGET: f[TARGET].where(f.index != 0, "sleeping")}), "Unexpected labels"),
        (lambda f: pd.concat([f, f.head(1)]), "Duplicate student windows"),
        (lambda f: f.assign(event_density=f.event_density.where(f.index != 3, np.inf)), "non-finite"),
        (lambda f: f.assign(**{GROUP: f[GROUP].where(f.index != 2, None)}), "Missing student"),
    ],
)
def test_prepare_windows_rejects_invalid_input(windows, change, message):
    with pytest.raises(ValueError, match=message):
        data.prepare_windows(io.BytesIO(to_csv_bytes(change(windows))), "memory")


def test_load_splits_from_s3_excludes_shared_students_and_unlabeled_rows(monkeypatch, fake_s3):
    train = make_windows(students=6, prefix="a")
    train.loc[train[GROUP] == "a0", GROUP] = "shared"
    train.loc[0:3, TARGET] = np.nan
    test = make_windows(students=5, prefix="b")
    test.loc[test[GROUP] == "b4", GROUP] = "shared"
    client = fake_s3({
        ("bucket", "d1.csv"): to_csv_bytes(train),
        ("bucket", "d2.csv"): to_csv_bytes(test),
    })
    monkeypatch.setattr(data, "make_s3_client", lambda: client)
    monkeypatch.setenv("S3_TRAIN_URI", "s3://bucket/d1.csv")
    monkeypatch.setenv("S3_TEST_URI", "s3://bucket/d2.csv")

    train_split, test_split, summary = data.load_splits()

    assert "shared" not in set(train_split[GROUP])
    assert "shared" in set(test_split[GROUP])
    assert train_split[TARGET].notna().all()
    assert summary["excluded_shared_student_ids"] == 1
    assert summary["train_rows"] == len(train_split) == len(train) - 10
    assert summary["test_rows"] == len(test)
    assert set(train_split[TARGET]) == set(LABELS)


def test_load_splits_requires_distinct_uris(monkeypatch, fake_s3):
    monkeypatch.setattr(data, "make_s3_client", lambda: fake_s3({}))
    monkeypatch.setenv("S3_TRAIN_URI", "s3://bucket/same.csv")
    monkeypatch.setenv("S3_TEST_URI", "s3://bucket/same.csv")
    with pytest.raises(ValueError, match="distinct"):
        data.load_splits()


def test_load_splits_from_local_directory(tmp_path, monkeypatch):
    make_windows(prefix="a").to_csv(tmp_path / "deployment_1_windows.csv", index=False)
    make_windows(prefix="b", seed=1).to_csv(tmp_path / "deployment_2_windows.csv", index=False)
    monkeypatch.setattr(data, "make_s3_client", lambda: pytest.fail("S3 must not be used"))

    train, test, summary = data.load_splits(tmp_path)

    assert len(train) == len(test) == 60
    assert summary["train_students"] == summary["test_students"] == 6
    assert set(MODEL_FEATURES) <= set(train.columns)
