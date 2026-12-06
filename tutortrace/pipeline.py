import os
import pickle
import tempfile
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from tutortrace.modeling import candidates
from tutortrace.schema import MODEL_FEATURES


def build_pipeline(model_name):
    columns = ColumnTransformer(
        [("telemetry", "passthrough", list(MODEL_FEATURES))],
        remainder="drop", verbose_feature_names_out=False,
    )
    columns.set_output(transform="pandas")
    return Pipeline([("columns", columns), ("classifier", candidates()[model_name])])


def save_pipeline(pipeline, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            pickle.dump(pipeline, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_pipeline(path):
    with Path(path).open("rb") as source:
        return pickle.load(source)
