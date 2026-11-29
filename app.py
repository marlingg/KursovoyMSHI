import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


FOLDER = Path(__file__).resolve().parent
LABELS = {
    "WALKING": "Ходьба",
    "WALKING_UPSTAIRS": "Підйом сходами",
    "WALKING_DOWNSTAIRS": "Спуск сходами",
    "SITTING": "Положення сидячи",
    "STANDING": "Положення стоячи",
    "LAYING": "Положення лежачи",
}

st.set_page_config(
    page_title="Розпізнавання активності людини",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown("""
<style>
.block-container {max-width: 1120px; padding-top: 2.5rem; padding-bottom: 2rem;}
h1 {font-size: 1.9rem !important; font-weight: 600 !important; letter-spacing: -.025em;}
h2 {font-size: 1.25rem !important; font-weight: 600 !important;}
h3 {font-size: 1.05rem !important; font-weight: 600 !important;}
[data-testid="stMetricValue"] {font-size: 1.5rem;}
[data-testid="stMetricLabel"] {font-size: .85rem;}
[data-testid="stBaseButton-primary"] {background-color: #475569; border-color: #475569; color: white;}
[data-testid="stBaseButton-primary"]:hover {background-color: #334155; border-color: #334155; color: white;}
[data-testid="stBaseButton-primary"]:disabled {opacity: .45;}
@media (max-width: 700px) {
 .block-container {padding-top: 1.5rem;}
 h1 {font-size: 1.5rem !important;}
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_model(path, modified_time):
    # The timestamp invalidates the cached model when its file is replaced.
    from tensorflow.keras.models import load_model

    return load_model(path, compile=False)


model_path = FOLDER / "model.h5"
info_path = FOLDER / "model_info.json"
info = None
settings_error = None
if info_path.exists():
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if (not isinstance(info.get("columns"), list) or len(info["columns"]) != 561
                or not all(isinstance(c, str) for c in info["columns"])
                or len(set(info["columns"])) != 561
                or not isinstance(info.get("classes"), list)
                or len(info["classes"]) != 6
                or set(info["classes"]) != set(LABELS)):
            raise ValueError("Очікуються 561 унікальна ознака та шість класів активності.")
    except Exception as error:
        info = None
        settings_error = str(error)
ready = model_path.is_file() and info is not None

st.title("Розпізнавання активності людини")
st.write("Визначення рухової активності та положення тіла за підготовленими даними датчиків.")
st.caption("Завантажте CSV, перевірте дані та запустіть розпізнавання.")

if settings_error:
    st.error(f"Не вдалося прочитати model_info.json: {settings_error}")
elif not ready:
    st.warning("Для розпізнавання потрібні model.h5 і model_info.json поруч із app.py. Використайте файли з одного навчання моделі.")

with st.expander("Формат даних і класи розпізнавання"):
    requirements, classes_column = st.columns([1.2, 1], gap="large")
    with requirements:
        st.markdown("**Вимоги до CSV**")
        st.write("Один рядок — один запис із 561 числовою ознакою UCI HAR. Заголовки обов’язкові; назви ознак мають відповідати навчанню моделі. Порядок колонок може відрізнятися.")
        st.write("Пропуски та нескінченні значення не допускаються. Колонки Activity та subject необов’язкові. Максимальний розмір файла — 30 МБ.")
        st.caption("Сирі записи x/y/z із Sensor Logger або phyphox потребують попереднього обчислення ознак. Цей застосунок не виконує таке перетворення.")
        if info is not None:
            st.caption("Приклади назв ознак: " + ", ".join(info["columns"][:5]))
    with classes_column:
        st.markdown("**Рухова активність**")
        st.write("Ходьба · Підйом сходами · Спуск сходами")
        st.markdown("**Положення тіла**")
        st.write("Положення сидячи · Положення стоячи · Положення лежачи")
        st.caption("Модель обирає один із шести класів для кожного запису.")

st.divider()
st.header("Вхідні дані")
uploaded = st.file_uploader(
    "CSV-файл із підготовленими ознаками",
    type=["csv"], key="csv_upload",
    help="Наприклад, test.csv з навчального набору UCI HAR; до 30 МБ.",
)

data = None
values = None
signature = None
if uploaded is not None:
    try:
        raw = uploaded.getvalue()
        if len(raw) > 30 * 1024 * 1024:
            raise ValueError("Файл перевищує 30 МБ. Завантажте меншу частину даних.")
        data = pd.read_csv(io.BytesIO(raw), sep=None, engine="python")
        # Discard the previous result as soon as a different input is selected.
        if ready:
            signature = (hashlib.sha256(raw).hexdigest(), model_path.stat().st_mtime_ns,
                         info_path.stat().st_mtime_ns)
        saved = st.session_state.get("prediction")
        if saved and saved[0] != signature:
            st.session_state.pop("prediction", None)
        a, b, c = st.columns(3)
        a.metric("Записів у файлі", f"{len(data):,}".replace(",", " "), border=False)
        b.metric("Колонок", len(data.columns), border=False)
        c.metric("Еталонні класи в CSV", "Є" if "Activity" in data else "Немає", border=False)
        with st.expander("Переглянути вхідні дані · перші 20 записів", expanded=False):
            st.dataframe(data.head(20), hide_index=True, width="stretch")
        if ready:
            features = data.drop(columns=["Activity", "subject"], errors="ignore")
            missing = [c for c in info["columns"] if c not in features.columns]
            extra = [c for c in features.columns if c not in info["columns"]]
            if missing or extra:
                st.error("Формат не підходить: потрібні 561 ознака з навчального набору.")
                if missing:
                    st.write("Відсутні колонки (перші 5):", missing[:5])
                if extra:
                    st.write("Зайві колонки (перші 5):", extra[:5])
            elif data.empty:
                st.warning("У файлі є заголовки, але немає записів для аналізу.")
            else:
                values = features[info["columns"]].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
                if not np.isfinite(values).all():
                    values = None
                    st.error("У даних є пропуски або нескінченні значення. Виправте їх і завантажте файл повторно.")
                else:
                    st.caption("Перевірка пройдена: усі потрібні ознаки наявні, значення числові та без пропусків.")
    except Exception as error:
        values = None
        st.session_state.pop("prediction", None)
        st.error(f"Не вдалося прочитати CSV: {error}")
else:
    st.session_state.pop("prediction", None)

can_predict = ready and values is not None
action, explanation = st.columns([1, 1.65], gap="large")
with action:
    predict = st.button("Розпізнати активність", type="primary", disabled=not can_predict,
                        width="stretch", key="recognize")
with explanation:
    st.caption("Модель обробить усі записи у файлі." if can_predict else
               "Кнопка стане доступною після завантаження сумісного CSV та підключення моделі.")

if predict and can_predict:
    st.session_state.pop("prediction", None)
    try:
        with st.spinner("Модель аналізує дані…"):
            model = get_model(str(model_path), model_path.stat().st_mtime_ns)
            if tuple(model.input_shape[1:]) != (561, 1) or model.output_shape[-1] != 6:
                raise ValueError("Форма входу чи виходу model.h5 не відповідає цій системі.")
            X = np.expand_dims(values, axis=2)
            probabilities = np.concatenate([model(X[i:i + 128], training=False).numpy()
                                             for i in range(0, len(X), 128)])
            if not np.isfinite(probabilities).all():
                raise ValueError("Модель повернула некоректні значення. Перевірте вхідні дані.")
            predictions = [info["classes"][i] for i in probabilities.argmax(axis=1)]
            result = pd.DataFrame({"Рядок": np.arange(1, len(data) + 1),
                                   "Код класу": predictions,
                                   "Результат розпізнавання": [LABELS[name] for name in predictions],
                                   "Оцінка моделі": probabilities.max(axis=1)})
            if "Activity" in data:
                result.insert(1, "Клас із CSV", data["Activity"].map(lambda value: LABELS.get(value, value)).to_numpy())
            st.session_state["prediction"] = (signature, result)
    except Exception as error:
        st.error(f"Не вдалося виконати розпізнавання: {error}")

st.divider()
st.header("Результати розпізнавання")
saved = st.session_state.get("prediction")
if can_predict and saved and saved[0] == signature:
    result = saved[1]
    counts = result["Результат розпізнавання"].value_counts()
    a, b = st.columns(2)
    a.metric("Оброблено записів", f"{len(result):,}".replace(",", " "))
    b.metric("Виявлено класів", len(counts))
    most_common = counts[counts == counts.max()]
    st.write("**Найчастіший результат:** " + ", ".join(most_common.index))
    share_label = "Частка класу" if len(most_common) == 1 else "Частка кожного з цих класів"
    st.caption(
        f"{share_label}: {counts.max() / len(result):.1%} "
        f"({counts.max()} із {len(result)} записів)."
    )

    table_tab, distribution_tab = st.tabs(["Результати за записами", "Розподіл класів"])
    with table_tab:
        st.dataframe(
            result.drop(columns=["Код класу"]), hide_index=True, width="stretch",
            column_config={
                "Оцінка моделі": st.column_config.NumberColumn(
                    "Оцінка моделі (0–1)", format="%.3f",
                    help="Значення Softmax для обраного класу; не є виміряною точністю.",
                ),
            },
        )
        st.caption("Рядок — номер запису після заголовка CSV. Оцінка моделі — значення Softmax від 0 до 1, а не виміряна точність прогнозу.")
        if "Клас із CSV" in result:
            st.caption("Клас із CSV — початкова мітка з завантаженого файла, наведена для порівняння.")
    with distribution_tab:
        # Keep all six classes visible, including classes with zero predictions.
        distribution = (
            counts.reindex(list(LABELS.values()), fill_value=0)
            .rename_axis("Клас").reset_index(name="Кількість записів")
        )
        distribution["Частка (%)"] = distribution["Кількість записів"] / len(result) * 100
        st.bar_chart(
            distribution, x="Клас", y="Кількість записів",
            horizontal=True, color="#64748b", height=320,
        )
        st.dataframe(
            distribution, hide_index=True, width="stretch",
            column_config={"Частка (%)": st.column_config.NumberColumn(format="%.1f")},
        )
        st.caption("Розподіл показує кількість записів кожного класу, а не тривалість активності.")

    st.download_button(
        "Завантажити результати CSV",
        result.to_csv(index=False).encode("utf-8-sig"),
        file_name="result.csv", mime="text/csv",
    )
    st.caption("CSV містить українські назви результатів, оцінки моделі та початкові коди класів.")
else:
    st.caption("Результатів ще немає. Завантажте сумісний файл і натисніть «Розпізнати активність».")
