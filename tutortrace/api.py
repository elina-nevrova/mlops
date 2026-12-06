import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from tutortrace.pipeline import load_pipeline
from tutortrace.schema import FEATURES, GROUP, HISTORY_SIZE, LABELS, MODEL_FEATURES, WINDOW_END, with_history

Count = Annotated[int, Field(ge=0)]
Nonnegative = Annotated[FiniteFloat, Field(ge=0)]
Ratio = Annotated[FiniteFloat, Field(ge=0, le=1)]


class WindowFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    code_events: Count
    terminal_runs: Count
    terminal_errors: Count
    test_results: Count
    query_count: Count
    event_density: Nonnegative
    longest_idle_s: Nonnegative
    thinking_time_s: Nonnegative
    cum_code_rate: Nonnegative
    cum_query_rate: Nonnegative
    query_count_so_far: Count
    time_since_session_start_s: Nonnegative
    net_code_growth: int
    delete_ratio: Ratio
    time_since_last_query_s: Nonnegative
    error_self_fix: Count


class WindowRequest(WindowFeatures):
    history: list[WindowFeatures] = Field(default_factory=list, max_length=HISTORY_SIZE)

    @model_validator(mode="after")
    def check_history(self):
        times = [row.time_since_session_start_s for row in [*self.history, self]]
        if any(left >= right for left, right in zip(times, times[1:])):
            raise ValueError("History must precede the current window in chronological order")
        return self


class Prediction(BaseModel):
    next_state: str
    probabilities: dict[str, float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_file = Path(os.getenv("MODEL_DIR", "artifacts")) / "model.pkl"
    pipeline = load_pipeline(model_file)
    if tuple(pipeline.feature_names_in_) not in (FEATURES, MODEL_FEATURES) or set(pipeline.classes_) != set(LABELS):
        raise ValueError("model.pkl does not match the API feature and class schema")
    app.state.pipeline = pipeline
    yield


app = FastAPI(title="TutorTrace", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(window: WindowRequest, request: Request):
    pipeline = request.app.state.pipeline
    rows = [row.model_dump() for row in window.history]
    rows.append(window.model_dump(exclude={"history"}))
    windows = pd.DataFrame(rows, columns=FEATURES)
    windows[GROUP] = 0
    windows[WINDOW_END] = windows.time_since_session_start_s
    frame = with_history(windows).iloc[[-1]][list(pipeline.feature_names_in_)]
    probabilities = pipeline.predict_proba(frame)[0]
    return Prediction(
        next_state=str(pipeline.classes_[probabilities.argmax()]),
        probabilities={
            str(label): float(probability)
            for label, probability in zip(pipeline.classes_, probabilities, strict=True)
        },
    )
