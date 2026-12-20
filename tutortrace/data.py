import os
from pathlib import Path
from urllib.parse import urlsplit

import boto3
import numpy as np
import pandas as pd
from botocore.config import Config
from dotenv import load_dotenv

from tutortrace.schema import FEATURES, GROUP, LABELS, TARGET, WINDOW_END, with_history


def parse_s3_uri(uri):
    parsed = urlsplit(uri)
    key = parsed.path.removeprefix("/")
    if parsed.scheme != "s3" or not parsed.netloc or not key or parsed.query or parsed.fragment:
        raise ValueError(f"Expected an S3 URI with bucket and key, got {uri!r}")
    return parsed.netloc, key


def make_s3_client():
    load_dotenv()
    endpoint = os.getenv("S3_ENDPOINT_URL") or None
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=os.getenv("AWS_DEFAULT_REGION") or "us-east-1",
        config=Config(s3={"addressing_style": "path"} if endpoint else {}),
    )


def read_windows(client, uri):
    bucket, key = parse_s3_uri(uri)
    body = client.get_object(Bucket=bucket, Key=key)["Body"]
    try:
        return prepare_windows(body, uri)
    finally:
        body.close()


def prepare_windows(source, uri):
    """Read a window-level CSV (path or file object), validate it and add history features."""
    frame = pd.read_csv(
        source, usecols=[GROUP, WINDOW_END, TARGET, *FEATURES], dtype={GROUP: "string"}
    )
    if frame[GROUP].isna().any() or frame[WINDOW_END].isna().any():
        raise ValueError(f"Missing student or window timestamp in {uri}")
    if frame.duplicated([GROUP, WINDOW_END]).any():
        raise ValueError(f"Duplicate student windows in {uri}")
    unexpected = set(frame[TARGET].dropna().unique()) - set(LABELS)
    if unexpected:
        raise ValueError(f"Unexpected labels in {uri}: {sorted(unexpected)}")
    numeric = frame[list(FEATURES)].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError(f"Missing or non-finite input features in {uri}")
    frame[list(FEATURES)] = numeric
    return with_history(frame)


def load_splits(data_dir=None):
    """Load D1 for training and D2 for testing from S3, or from local CSVs in ``data_dir``."""
    if data_dir is not None:
        train_uri, test_uri = (
            str(Path(data_dir) / f"deployment_{number}_windows.csv") for number in (1, 2)
        )
        train_raw, test_raw = (prepare_windows(uri, uri) for uri in (train_uri, test_uri))
    else:
        client = make_s3_client()
        train_uri, test_uri = (os.getenv(name) for name in ("S3_TRAIN_URI", "S3_TEST_URI"))
        if not train_uri or not test_uri or train_uri == test_uri:
            raise ValueError("Set distinct S3_TRAIN_URI and S3_TEST_URI values")
        train_raw, test_raw = (read_windows(client, uri) for uri in (train_uri, test_uri))
    overlap = set(train_raw[GROUP]) & set(test_raw[GROUP])
    train = train_raw.loc[~train_raw[GROUP].isin(overlap)].dropna(subset=[TARGET]).copy()
    test = test_raw.dropna(subset=[TARGET]).copy()
    for name, split in (("train", train), ("test", test)):
        if set(split[TARGET].unique()) != set(LABELS):
            raise ValueError(f"{name} split must contain all five classes")
    summary = {
        "train_uri": train_uri,
        "test_uri": test_uri,
        "excluded_shared_student_ids": len(overlap),
        "train_source_rows": len(train_raw),
        "test_source_rows": len(test_raw),
        "train_unlabeled_source_rows": int(train_raw[TARGET].isna().sum()),
        "test_unlabeled_source_rows": int(test_raw[TARGET].isna().sum()),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_students": train[GROUP].nunique(),
        "test_students": test[GROUP].nunique(),
    }
    return train, test, summary
