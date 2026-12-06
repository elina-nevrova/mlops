import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tutortrace.schema import FEATURES, GROUP, MODEL_FEATURES, LABELS, SEED, TARGET


class HistoryClassifier(ClassifierMixin, BaseEstimator):
    """Use the current-window model when the client has no preceding window."""

    def __init__(self, sequence_model, current_model):
        self.sequence_model = sequence_model
        self.current_model = current_model

    def fit(self, X, y):
        self.sequence_model_ = clone(self.sequence_model).fit(X, y)
        self.current_model_ = clone(self.current_model).fit(X, y)
        self.classes_ = self.sequence_model_.classes_
        return self

    def predict_proba(self, X):
        has_history = X["time_since_session_start_s_lag1"].to_numpy() >= 0
        output = np.empty((len(X), len(self.classes_)))
        for mask, model in ((has_history, self.sequence_model_), (~has_history, self.current_model_)):
            if mask.any():
                output[mask] = model.predict_proba(X.loc[mask])
        return output

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def candidates():
    original = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=5, class_weight="balanced_subsample",
            random_state=SEED, n_jobs=1,
        ),
    }
    models = {
        name: make_pipeline(ColumnTransformer([("current", "passthrough", list(FEATURES))]), model)
        for name, model in original.items()
    }
    for weight in ("balanced", None):
        name = "history_balanced" if weight else "history"
        sequence_model = HistGradientBoostingClassifier(
            max_iter=120, max_leaf_nodes=15, min_samples_leaf=35, learning_rate=0.07,
            l2_regularization=5, early_stopping=False, class_weight=weight, random_state=SEED,
        )
        models[name] = HistoryClassifier(sequence_model, models["random_forest"])
    return models


def feature_matrix(frame):
    return frame.loc[:, list(MODEL_FEATURES)]


def evaluate(target, predictions):
    return {
        "macro_f1": f1_score(target, predictions, labels=LABELS, average="macro", zero_division=0),
        "accuracy": accuracy_score(target, predictions),
        "confusion_matrix": confusion_matrix(target, predictions, labels=LABELS).tolist(),
        "class_report": classification_report(
            target, predictions, labels=LABELS, output_dict=True, zero_division=0
        ),
    }


def validate_candidates(models, train):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    fit_indices, validation_indices = next(splitter.split(train, groups=train[GROUP]))
    fit, validation = train.iloc[fit_indices], train.iloc[validation_indices]
    if set(fit[TARGET]) != set(LABELS) or set(validation[TARGET]) != set(LABELS):
        raise ValueError("Grouped validation requires all classes in both subsets")
    scores = {}
    for name, model in models.items():
        model.fit(feature_matrix(fit), fit[TARGET])
        scores[name] = evaluate(validation[TARGET], model.predict(feature_matrix(validation)))
    return scores
