"""Batch inference: window-level CSV in, prediction CSV for the Streamlit report out."""

import argparse
from pathlib import Path

import pandas as pd

from tutortrace.data import prepare_windows
from tutortrace.pipeline import load_pipeline
from tutortrace.schema import GROUP, TARGET, WINDOW_END

PREDICTION = "next_state"
PROBABILITY_PREFIX = "prob_"


def predict_windows(pipeline, windows):
    """Return one row per window with the predicted state and class probabilities."""
    probabilities = pipeline.predict_proba(windows[list(pipeline.feature_names_in_)])
    result = windows[[GROUP, WINDOW_END]].copy()
    result[PREDICTION] = pipeline.classes_[probabilities.argmax(axis=1)]
    for index, label in enumerate(pipeline.classes_):
        result[f"{PROBABILITY_PREFIX}{label}"] = probabilities[:, index].round(4)
    if TARGET in windows:
        result[TARGET] = windows[TARGET]
    return result.sort_values([GROUP, WINDOW_END]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Predict next states for a window-level CSV.")
    parser.add_argument("input", type=Path, help="TutorTrace deployment_N_windows.csv")
    parser.add_argument("output", type=Path, help="CSV with predictions")
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.pkl"))
    args = parser.parse_args()
    predictions = predict_windows(load_pipeline(args.model), prepare_windows(args.input, args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
