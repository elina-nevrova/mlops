"""Streamlit report on TutorTrace inference results. Run with: streamlit run app.py"""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from tutortrace import monitoring
from tutortrace.batch import PREDICTION, PROBABILITY_PREFIX

ROOT = Path(__file__).resolve().parent
EXAMPLES = {
    "base": ROOT / "examples" / "predictions" / "d2_gradebook.csv",
    "new": ROOT / "examples" / "predictions" / "d3_playlist.csv",
}
NAMES = {"base": "Базовая", "new": "Новая"}
COLORS = alt.Scale(domain=list(NAMES.values()), range=["#2a6f97", "#e07a5f"])


@st.cache_data
def read_example(path):
    return monitoring.read_predictions(path)


def load_sample(key, upload):
    if upload is not None:
        return monitoring.read_predictions(upload), upload.name
    return read_example(str(EXAMPLES[key])), f"пример: {EXAMPLES[key].name}"


def percent(value):
    return f"{value:.1%}"


def show_summary(column, title, frame, source):
    info = monitoring.summary(frame)
    column.subheader(title)
    column.caption(source)
    first, second = column.columns(2)
    first.metric("Объектов", f"{info['objects']:,}".replace(",", " "))
    second.metric("Учащихся", info.get("students", "—"))
    first.metric("Частый класс", info["top_class"], percent(info["top_class_share"]), delta_color="off")
    if "mean_confidence" in info:
        second.metric("Средняя уверенность", f"{info['mean_confidence']:.3f}")
        first.metric("Уверенность < 0,5", percent(info["low_confidence_share"]))
        second.metric("Средняя энтропия", f"{info['mean_entropy']:.3f}")
    scores = monitoring.quality(frame)
    if scores:
        column.caption(
            f"Есть истинные метки у {scores['labeled_objects']} объектов: "
            f"accuracy {percent(scores['accuracy'])}, macro-F1 {scores['macro_f1']:.3f}"
        )


st.set_page_config(page_title="TutorTrace: анализ предсказаний", layout="wide")
st.title("Анализ предсказаний следующего этапа")
st.write(
    "Загрузите CSV с предсказаниями модели: обязательна колонка `next_state`, "
    f"необязательны вероятности `{PROBABILITY_PREFIX}<класс>`, `student_id`, `window_end_s` "
    "и истинная метка `label_next_state`. Без загрузки используются готовые примеры: "
    "базовая выборка — группа D2 (задача GradeBook), новая — группа D3 (задача Playlist). "
    "CSV создаётся командой `python -m tutortrace.batch <windows.csv> <predictions.csv>`."
)

with st.sidebar:
    st.header("Данные")
    uploads = {
        key: st.file_uploader(f"{NAMES[key]} выборка (CSV)", type="csv", key=key) for key in NAMES
    }

try:
    samples = {key: load_sample(key, uploads[key]) for key in NAMES}
except ValueError as error:
    st.error(f"Не удалось прочитать CSV: {error}")
    st.stop()

frames = {key: frame for key, (frame, _) in samples.items()}

left, right = st.columns(2)
for column, key in zip((left, right), NAMES):
    show_summary(column, f"{NAMES[key]} выборка", *samples[key])

st.header("Распределение предсказаний")
counts, shares = monitoring.class_distribution({NAMES[key]: frame for key, frame in frames.items()})
long_shares = shares.reset_index().melt("class", var_name="Выборка", value_name="Доля")
bars = (
    alt.Chart(long_shares)
    .mark_bar()
    .encode(
        x=alt.X("class:N", title="Предсказанный класс"),
        xOffset="Выборка:N",
        y=alt.Y("Доля:Q", axis=alt.Axis(format="%")),
        color=alt.Color("Выборка:N", scale=COLORS),
        tooltip=["class", "Выборка", alt.Tooltip("Доля:Q", format=".1%")],
    )
    .properties(height=320)
)
chart_column, table_column = st.columns([3, 2])
chart_column.altair_chart(bars, width="stretch")
table = counts.join(shares.add_suffix(", доля"))
table["Изменение доли, п.п."] = (shares.iloc[:, 1] - shares.iloc[:, 0]) * 100
table_column.dataframe(
    table.style.format({**{c: "{:.1%}" for c in table if c.endswith("доля")}, "Изменение доли, п.п.": "{:+.1f}"}),
    width="stretch",
)

st.header("Сравнение базовой и новой выборок")
result = monitoring.compare(frames["base"], frames["new"])
cols = st.columns(4)
cols[0].metric("PSI по классам", f"{result['psi']:.3f}", result["psi_level"], delta_color="off")
cols[1].metric("Расстояние Йенсена — Шеннона", f"{result['js_distance']:.3f}")
cols[2].metric("χ², p-value", f"{result['chi2_p_value']:.2g}")
cols[3].metric(
    "Сильнее всего изменился класс",
    result["max_share_shift_class"],
    f"{result['max_share_shift'] * 100:.1f} п.п.",
    delta_color="off",
)
st.caption(
    "PSI < 0,1 — распределение стабильно, 0,1–0,25 — умеренный сдвиг, > 0,25 — сильный. "
    "χ²-тест проверяет гипотезу об одинаковом распределении классов в двух выборках."
)

has_probabilities = all(monitoring.probability_columns(frame) for frame in frames.values())
if has_probabilities:
    st.subheader("Уверенность модели")
    confidence = pd.concat(
        [pd.DataFrame({"Уверенность": monitoring.confidence(frame), "Выборка": NAMES[key]})
         for key, frame in frames.items()],
        ignore_index=True,
    )
    histogram = (
        alt.Chart(confidence)
        .transform_bin("bin", "Уверенность", bin=alt.Bin(maxbins=25))
        .transform_aggregate(count="count()", groupby=["bin", "Выборка"])
        .transform_joinaggregate(total="sum(count)", groupby=["Выборка"])
        .transform_calculate(share="datum.count / datum.total")
        .mark_line(point=True, interpolate="step-after")
        .encode(
            x=alt.X("bin:Q", title="Вероятность предсказанного класса"),
            y=alt.Y("share:Q", title="Доля объектов", axis=alt.Axis(format="%")),
            color=alt.Color("Выборка:N", scale=COLORS),
            tooltip=[alt.Tooltip("bin:Q", title="от"), "Выборка:N", alt.Tooltip("share:Q", format=".1%")],
        )
        .properties(height=300)
    )
    first, second = st.columns(2)
    first.altair_chart(histogram, width="stretch")
    first.caption(
        f"KS-статистика {result['confidence_ks']:.3f} (p = {result['confidence_ks_p_value']:.2g}), "
        f"средняя уверенность изменилась на {result['mean_confidence_diff']:+.3f}."
    )

    mean_probabilities = pd.DataFrame({
        NAMES[key]: frame[monitoring.probability_columns(frame)].mean() for key, frame in frames.items()
    })
    mean_probabilities.index = mean_probabilities.index.str.removeprefix(PROBABILITY_PREFIX)
    long_probabilities = mean_probabilities.rename_axis("class").reset_index().melt(
        "class", var_name="Выборка", value_name="Средняя вероятность"
    )
    profile = (
        alt.Chart(long_probabilities)
        .mark_bar()
        .encode(
            y=alt.Y("class:N", title=None),
            yOffset="Выборка:N",
            x=alt.X("Средняя вероятность:Q", axis=alt.Axis(format="%")),
            color=alt.Color("Выборка:N", scale=COLORS),
            tooltip=["class", "Выборка", alt.Tooltip("Средняя вероятность:Q", format=".1%")],
        )
        .properties(height=300, title="Средняя вероятность каждого класса")
    )
    second.altair_chart(profile, width="stretch")
else:
    st.info("В одном из файлов нет колонок с вероятностями, поэтому графики уверенности не строятся.")

if all("window_end_s" in frame for frame in frames.values()):
    st.subheader("Предсказания по ходу сессии")
    timeline = pd.concat(
        [frame.assign(**{"Минута сессии": (frame["window_end_s"] // 300 * 5).clip(upper=60),
                         "Выборка": NAMES[key]})
         for key, frame in frames.items()],
        ignore_index=True,
    )
    timeline = (
        timeline.groupby(["Выборка", "Минута сессии"])[PREDICTION]
        .value_counts(normalize=True)
        .rename("Доля")
        .reset_index()
    )
    area = (
        alt.Chart(timeline)
        .mark_area()
        .encode(
            x=alt.X("Минута сессии:Q", title="Минута сессии (5-минутные интервалы, 60+ объединены)"),
            y=alt.Y("Доля:Q", stack="normalize", axis=alt.Axis(format="%")),
            color=alt.Color(f"{PREDICTION}:N", title="Класс"),
            tooltip=["Выборка", "Минута сессии", PREDICTION, alt.Tooltip("Доля:Q", format=".1%")],
        )
        .properties(height=220)
        .facet(column=alt.Column("Выборка:N", title=None))
    )
    st.altair_chart(area)

with st.expander("Первые строки загруженных данных"):
    for key, frame in frames.items():
        st.write(f"**{NAMES[key]} выборка**")
        st.dataframe(frame.head(20), width="stretch")
