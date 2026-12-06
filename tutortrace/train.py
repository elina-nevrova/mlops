import json
import os
from pathlib import Path

from tutortrace.data import load_splits
from tutortrace.modeling import candidates, evaluate, feature_matrix, validate_candidates
from tutortrace.pipeline import build_pipeline, save_pipeline
from tutortrace.schema import LABELS, TARGET


def main():
    train, test, summary = load_splits()
    validation = validate_candidates(candidates(), train)
    selected = max(validation, key=lambda name: validation[name]["macro_f1"])
    pipeline = build_pipeline(selected)
    pipeline.fit(feature_matrix(train), train[TARGET])
    test_metrics = evaluate(test[TARGET], pipeline.predict(feature_matrix(test)))
    report = {
        "data": summary,
        "selected_model": selected,
        "labels": LABELS,
        "validation_macro_f1": {name: metrics["macro_f1"] for name, metrics in validation.items()},
        "test": test_metrics,
    }
    output = Path(os.getenv("MODEL_DIR", "artifacts"))
    save_pipeline(pipeline, output / "model.pkl")
    report_json = json.dumps(report, indent=2)
    (output / "metrics.json").write_text(report_json + "\n", encoding="utf-8")
    print(report_json)


if __name__ == "__main__":
    main()
