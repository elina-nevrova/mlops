FEATURES = (
    "code_events",
    "terminal_runs",
    "terminal_errors",
    "test_results",
    "query_count",
    "event_density",
    "longest_idle_s",
    "thinking_time_s",
    "cum_code_rate",
    "cum_query_rate",
    "query_count_so_far",
    "time_since_session_start_s",
    "net_code_growth",
    "delete_ratio",
    "time_since_last_query_s",
    "error_self_fix",
)

LABELS = ("debugging", "implementing", "seekingHelp", "testing", "thinking")
TARGET = "label_next_state"
GROUP = "student_id"
WINDOW_END = "window_end_s"
SEED = 42

HISTORY_SIZE = 6
LAG_FIELDS = ("time_since_session_start_s", "terminal_errors", "terminal_runs", "code_events",
              "test_results", "query_count", "cum_code_rate", "net_code_growth")
MODEL_FEATURES = FEATURES + tuple(
    f"{field}_lag{lag}" for lag in range(1, HISTORY_SIZE + 1) for field in LAG_FIELDS
) + ("recent_code_edits",)


def with_history(frame):
    import pandas as pd

    ordered = frame.sort_values([GROUP, WINDOW_END])
    grouped = ordered.groupby(GROUP, sort=False)[list(LAG_FIELDS)]
    pieces = [ordered]
    for lag in range(1, HISTORY_SIZE + 1):
        previous = grouped.shift(lag)
        if lag == 1:
            # Cumulative rates are rounded in the source CSV. Recover approximate counts.
            current_total = ordered.cum_code_rate * ordered.time_since_session_start_s
            previous_total = previous.cum_code_rate * previous.time_since_session_start_s
            recent = (current_total.round() - previous_total.round()).rename("recent_code_edits")
        previous["time_since_session_start_s"] = (
            ordered.time_since_session_start_s - previous.time_since_session_start_s
        )
        pieces.append(previous.add_suffix(f"_lag{lag}").fillna(-1))
    return pd.concat([*pieces, recent.fillna(-1)], axis=1).reindex(frame.index)
