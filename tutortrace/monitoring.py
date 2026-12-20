"""Statistics for comparing two samples of model predictions (used by app.py)."""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import accuracy_score, f1_score

from tutortrace.batch import PREDICTION, PROBABILITY_PREFIX
from tutortrace.schema import TARGET

EPSILON = 1e-4


def read_predictions(source):
    """Read a prediction CSV and validate the columns the report relies on."""
    frame = pd.read_csv(source)
    if PREDICTION not in frame:
        raise ValueError(f"CSV must contain a '{PREDICTION}' column")
    frame[PREDICTION] = frame[PREDICTION].astype("string")
    if frame[PREDICTION].isna().any():
        raise ValueError(f"Column '{PREDICTION}' has empty values")
    probability_columns = [column for column in frame if column.startswith(PROBABILITY_PREFIX)]
    if probability_columns:
        values = frame[probability_columns].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(values.to_numpy()).all() or ((values < 0) | (values > 1)).any().any():
            raise ValueError("Probability columns must hold finite values in [0, 1]")
        frame[probability_columns] = values
    if frame.empty:
        raise ValueError("CSV has no rows")
    return frame


def probability_columns(frame):
    return [column for column in frame if column.startswith(PROBABILITY_PREFIX)]


def confidence(frame):
    """Probability of the predicted class (maximum class probability)."""
    columns = probability_columns(frame)
    return frame[columns].max(axis=1) if columns else None


def entropy(frame):
    columns = probability_columns(frame)
    if not columns:
        return None
    values = frame[columns].to_numpy().clip(EPSILON, 1)
    return pd.Series(-(values * np.log(values)).sum(axis=1), index=frame.index)


def summary(frame):
    result = {"objects": len(frame), "classes_predicted": int(frame[PREDICTION].nunique())}
    if "student_id" in frame:
        result["students"] = int(frame["student_id"].nunique())
    top = frame[PREDICTION].value_counts(normalize=True)
    result["top_class"] = str(top.index[0])
    result["top_class_share"] = float(top.iloc[0])
    scores = confidence(frame)
    if scores is not None:
        result["mean_confidence"] = float(scores.mean())
        result["median_confidence"] = float(scores.median())
        result["low_confidence_share"] = float((scores < 0.5).mean())
        result["mean_entropy"] = float(entropy(frame).mean())
    return result


def class_distribution(frames):
    """Counts and shares of predicted classes for several named samples, aligned by class."""
    counts = pd.DataFrame({name: frame[PREDICTION].value_counts() for name, frame in frames.items()})
    counts = counts.fillna(0).astype(int).sort_index()
    counts.index.name = "class"
    return counts, counts / counts.sum()


def psi(expected, actual):
    """Population stability index between two share vectors over the same classes."""
    expected = np.clip(np.asarray(expected, dtype=float), EPSILON, None)
    actual = np.clip(np.asarray(actual, dtype=float), EPSILON, None)
    expected, actual = expected / expected.sum(), actual / actual.sum()
    return float(((actual - expected) * np.log(actual / expected)).sum())


def psi_level(value):
    if value < 0.1:
        return "стабильно"
    if value < 0.25:
        return "умеренный сдвиг"
    return "сильный сдвиг"


def compare(base, new):
    """Compare the predicted-class distribution and confidence of two samples."""
    counts, shares = class_distribution({"base": base, "new": new})
    chi2, p_value, _, _ = stats.chi2_contingency(counts.T.to_numpy())
    psi_value = psi(shares["base"], shares["new"])
    result = {
        "psi": psi_value,
        "psi_level": psi_level(psi_value),
        "js_distance": float(jensenshannon(shares["base"], shares["new"], base=2)),
        "chi2": float(chi2),
        "chi2_p_value": float(p_value),
        "max_share_shift_class": str((shares["new"] - shares["base"]).abs().idxmax()),
        "max_share_shift": float((shares["new"] - shares["base"]).abs().max()),
    }
    base_conf, new_conf = confidence(base), confidence(new)
    if base_conf is not None and new_conf is not None:
        ks = stats.ks_2samp(base_conf, new_conf)
        result.update({
            "confidence_ks": float(ks.statistic),
            "confidence_ks_p_value": float(ks.pvalue),
            "mean_confidence_diff": float(new_conf.mean() - base_conf.mean()),
        })
    return result


def quality(frame):
    """Accuracy and macro-F1 on rows with a true label, if the CSV has one."""
    if TARGET not in frame:
        return None
    labeled = frame.dropna(subset=[TARGET])
    if labeled.empty:
        return None
    target, predicted = labeled[TARGET].astype(str), labeled[PREDICTION].astype(str)
    return {
        "labeled_objects": len(labeled),
        "accuracy": float(accuracy_score(target, predicted)),
        "macro_f1": float(f1_score(target, predicted, average="macro", zero_division=0)),
    }
