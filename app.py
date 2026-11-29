import hashlib
import io
import json
from pathlib import Path
from html import escape
from time import perf_counter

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

COLORS = dict(zip(LABELS, ["#60a5fa", "#34d399", "#fbbf24", "#a78bfa", "#fb7185", "#22d3ee"]))
LABEL_COLORS = {LABELS[k]: color for k, color in COLORS.items()}
RESULT_VERSION = "detailed-2"

st.set_page_config(page_title="Розпізнавання активності", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container {max-width: 1480px; padding-top: 2rem; padding-bottom: 2rem;}
h1 {font-size: 1.9rem !important; font-weight: 650 !important; letter-spacing: -.025em;}
h2 {font-size: 1.35rem !important;}
h3 {font-size: 1.1rem !important;}
[data-testid="stMetric"] {border-top: 3px solid #60a5fa; background: rgba(96,165,250,.06); border-radius: 7px; padding: 12px 15px;}
[data-testid="stMetricValue"] {font-size: 1.6rem; overflow-wrap: anywhere; white-space: normal;}
[data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stMetric"] {border-top-color: #34d399; background: rgba(52,211,153,.06);}
[data-testid="stHorizontalBlock"] > div:nth-child(3) [data-testid="stMetric"] {border-top-color: #a78bfa; background: rgba(167,139,250,.06);}
[data-testid="stHorizontalBlock"] > div:nth-child(4) [data-testid="stMetric"] {border-top-color: #fbbf24; background: rgba(251,191,36,.06);}
[data-testid="stBaseButton-primary"] {background: #2563eb; border-color: #3b82f6; color: #fff; min-height: 44px;}
[data-testid="stBaseButton-primary"]:disabled {opacity: .4;}
.har-brand {font-size: 22px; font-weight: 650; color: #60a5fa;}
.har-legend {display: flex; align-items: center; gap: 9px; margin: 11px 0; font-size: 14px;}
.har-dot {width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0;}
.har-note {border-left: 3px solid #60a5fa; padding: 8px 14px; margin: 10px 0 20px; background: rgba(96,165,250,.06);}
.har-class {border-left: 3px solid var(--class-color); padding: 10px 14px; margin: 6px 0; background: rgba(127,127,127,.06);}
.har-class b {color: var(--class-color); font-size: 1.3rem;}
.har-class small {opacity: .75;}
@media (max-width: 700px) { .block-container {padding-top: 1rem;} h1 {font-size: 1.5rem !important;} }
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

with st.sidebar:
    st.markdown('<div class="har-brand">HAR / Аналіз активності</div>', unsafe_allow_html=True)
    st.caption("Рухова активність і положення тіла")
    st.divider()
    st.markdown("**Стан системи**")
    if ready:
        st.success("Файли моделі підключено")
        st.caption("Модель завантажиться під час першого розпізнавання.")
    else:
        st.warning("Модель потребує налаштування")
    st.markdown("**Параметри аналізу**")
    st.write("Вхід: 561 числова ознака\n\nВихід: 6 класів\n\nФормат: CSV до 30 МБ")
    st.divider()
    st.markdown("**Види активності**")
    for code, label in LABELS.items():
        st.markdown(f'<div class="har-legend"><span class="har-dot" style="background:{COLORS[code]}"></span>{label}</div>', unsafe_allow_html=True)
    st.caption("Однакові кольори позначають ті самі класи на діаграмах.")
    with st.expander("Дані для моделі"):
        st.write("Готові ознаки UCI HAR. Сирі записи акселерометра й гіроскопа x/y/z потребують попереднього обчислення ознак.")
        st.caption("У цьому застосунку навчання не виконується.")

st.title("Розпізнавання активності людини")
st.markdown('<div class="har-note">Аналіз підготовлених даних датчиків: прогноз для кожного запису, розподіл класів та оцінки моделі.</div>', unsafe_allow_html=True)
if settings_error:
    st.error(f"Не вдалося прочитати model_info.json: {settings_error}")
elif not ready:
    st.warning("Додайте model.h5 і model_info.json поруч із app.py. Обидва файли потрібно отримати з одного навчання моделі.")

upload_column, help_column = st.columns([1.6, 1], gap="large")
with upload_column:
    with st.container(border=True):
        st.subheader("01 / Завантаження даних")
        uploaded = st.file_uploader("Оберіть CSV-файл", type=["csv"], key="csv_upload", help="Підготовлені ознаки UCI HAR; максимальний розмір — 30 МБ.")
        st.caption("561 числова ознака · заголовки обов’язкові · до 30 МБ")
with help_column:
    st.subheader("Порядок роботи")
    st.markdown("1. Завантажте CSV та перевірте перші 20 записів.\n2. Натисніть **«Розпізнати активність»**.\n3. Перегляньте таблицю, діаграми й деталі та збережіть CSV.")
    st.caption("Один рядок файла — один приклад для класифікації. Модель аналізує всі рядки.")

with st.expander("Який CSV підходить для аналізу?"):
    st.write("Потрібні ті самі 561 ознака, що використовувалися під час навчання: один рядок заголовків і числові значення без пропусків. Порядок колонок може відрізнятися.")
    st.write("Колонки Activity та subject необов’язкові. Вони не передаються моделі. Якщо Activity є, її початкові значення будуть показані поруч із прогнозом.")
    st.caption("Сирі записи Sensor Logger та phyphox ця версія не перетворює. Сумісні назви колонок не підтверджують правильність масштабу та способу обчислення ознак.")
    if info is not None:
        st.code(", ".join(info["columns"][:5]), language=None)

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
                         info_path.stat().st_mtime_ns, RESULT_VERSION)
        saved = st.session_state.get("prediction")
        if saved and saved[0] != signature:
            st.session_state.pop("prediction", None)
        a, b, c, d = st.columns(4)
        a.metric("Записів у файлі", f"{len(data):,}".replace(",", " "), border=True)
        b.metric("Колонок", len(data.columns), border=True)
        c.metric("Початкові мітки", "Є" if "Activity" in data else "Немає", border=True)
        d.metric("Розмір файла", f"{len(raw) / 1024 / 1024:.2f} МБ", border=True)
        with st.expander("Переглянути вхідні дані · перші 20 записів", expanded=True):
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
                    st.success("Перевірку пройдено. Дані готові до розпізнавання.")
                    with st.expander("Докладніше про вхідні дані"):
                        st.caption("Статистика обчислена тільки для 561 ознаки, що передаються моделі.")
                        x, y, z = st.columns(3)
                        x.metric("Діапазон значень", f"{values.min():.3f} … {values.max():.3f}")
                        y.metric("Пропущених значень", int(np.isnan(values).sum()))
                        z.metric("Учасників у CSV", data["subject"].nunique() if "subject" in data else "Не вказано")
                        numeric = pd.DataFrame(values, columns=info["columns"])
                        stats = numeric.agg(["min", "max", "mean", "std"]).T.rename(columns={"min": "Мінімум", "max": "Максимум", "mean": "Середнє", "std": "Станд. відхилення"})
                        st.dataframe(stats.rename_axis("Ознака"), width="stretch", height=240)
                        st.caption("Стандартне відхилення для одного запису не визначене. Одиниці та масштаб залежать від конкретної ознаки.")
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
            started = perf_counter()
            model = get_model(str(model_path), model_path.stat().st_mtime_ns)
            if tuple(model.input_shape[1:]) != (561, 1) or model.output_shape[-1] != 6:
                raise ValueError("Форма входу чи виходу model.h5 не відповідає цій системі.")
            X = np.expand_dims(values, axis=2)
            probabilities = np.concatenate([model(X[i:i + 128], training=False).numpy()
                                             for i in range(0, len(X), 128)])
            if (probabilities.shape != (len(X), 6)
                    or not np.isfinite(probabilities).all()
                    or (probabilities < 0).any() or (probabilities > 1).any()
                    or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-3)):
                raise ValueError("Модель повернула некоректні значення. Перевірте вхідні дані.")
            predictions = [info["classes"][i] for i in probabilities.argmax(axis=1)]
            result = pd.DataFrame({"Рядок": np.arange(1, len(data) + 1),
                                   "Прогноз": predictions,
                                   "Активність": [LABELS[name] for name in predictions],
                                   "Оцінка моделі": probabilities.max(axis=1)})
            if "Activity" in data:
                result.insert(1, "Activity з CSV", data["Activity"].to_numpy())
            st.session_state["prediction"] = (signature, result, probabilities, perf_counter() - started)
    except Exception as error:
        st.error(f"Не вдалося виконати розпізнавання: {error}")

st.divider()
with st.container(key="results_panel"):
    st.subheader("02 / Результати аналізу")
    saved = st.session_state.get("prediction")
    if can_predict and saved and saved[0] == signature:
        result, scores, elapsed = saved[1:]
        counts = result["Активність"].value_counts()
        all_counts = counts.reindex(list(LABELS.values()), fill_value=0)
        top = counts[counts == counts.max()]
        a, b, c = st.columns([1, 1, 1.5])
        a.metric("Оброблено записів", f"{len(result):,}".replace(",", " "), border=True)
        b.metric("Виявлено видів активності", len(counts), border=True)
        c.metric("Найчастіша активність", top.index[0] if len(top) == 1 else f"{len(top)} класи мають однакову частоту", border=True)
        if len(top) > 1:
            st.caption("Однакова частота: " + ", ".join(top.index))
        st.caption(f"Час оброблення: {elapsed:.2f} с (включно із завантаженням моделі за потреби). Результати для всіх {len(result)} записів.")

        table_column, chart_column = st.columns([1.5, 1], gap="large")
        with table_column:
            st.markdown("**Прогноз для кожного запису**")
            st.dataframe(
                result, hide_index=True, width="stretch", height=330,
                column_config={"Оцінка моделі": st.column_config.NumberColumn(format="%.3f")},
            )
        with chart_column:
            st.markdown("**Розподіл активностей**")
            chart = all_counts.rename_axis("Активність").reset_index(name="Кількість записів")
            chart["Колір"] = chart["Активність"].map(LABEL_COLORS)
            st.bar_chart(chart, x="Активність", y="Кількість записів", horizontal=True,
                         color="Колір", height=330)
        st.caption("Оцінка моделі — максимальне значення Softmax від 0 до 1. Воно не є гарантією правильності прогнозу. Діаграма показує кількість записів, а не точність чи тривалість активності.")
        st.download_button(
            "Завантажити результати · CSV", result.to_csv(index=False).encode("utf-8-sig"),
            file_name="result.csv", mime="text/csv", key="download_results",
        )

        st.divider()
        st.subheader("Докладний аналіз")
        summary_tab, score_tab, record_tab, order_tab = st.tabs([
            "Статистика класів", "Оцінки моделі", "Окремий запис", "Порядок записів"
        ])
        with summary_tab:
            class_summary = result.groupby("Активність")["Оцінка моделі"].agg(["mean", "min", "max"]).reindex(list(LABELS.values()))
            class_summary.columns = ["Середня оцінка", "Мінімальна оцінка", "Максимальна оцінка"]
            class_summary.insert(0, "Частка (%)", all_counts / len(result) * 100)
            class_summary.insert(0, "Кількість записів", all_counts)
            for offset in (0, 3):
                columns = st.columns(3)
                for column, (code, label) in zip(columns, list(LABELS.items())[offset:offset + 3]):
                    count = int(all_counts[label])
                    with column:
                        st.markdown(
                            f'<div class="har-class" style="--class-color:{COLORS[code]}">'
                            f'{label}<br><b>{count}</b> <small>записів · {count / len(result):.1%}</small></div>',
                            unsafe_allow_html=True,
                        )
            st.dataframe(class_summary.rename_axis("Активність"), width="stretch",
                         column_config={name: st.column_config.NumberColumn(format="%.3f") for name in class_summary.columns if "оцінка" in name.lower()})
            st.caption("Нуль означає, що клас не був обраний моделлю. Для такого класу середня, мінімальна та максимальна оцінки не обчислюються.")
            moving = result["Прогноз"].isin(["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS"]).sum()
            left, right = st.columns(2)
            left.metric("Записів із руховою активністю", int(moving))
            right.metric("Записів зі статичним положенням", int(len(result) - moving))

        with score_tab:
            confidence = result["Оцінка моделі"]
            a, b, c, d = st.columns(4)
            a.metric("Середня оцінка", f"{confidence.mean():.3f}")
            b.metric("Медіанна оцінка", f"{confidence.median():.3f}")
            c.metric("Мінімальна оцінка", f"{confidence.min():.3f}")
            d.metric("Максимальна оцінка", f"{confidence.max():.3f}")
            bins = np.linspace(0, 1, 11)
            histogram, _ = np.histogram(confidence, bins=bins)
            histogram_data = pd.DataFrame({
                "Інтервал оцінки": [f"{bins[i]:.1f}–{bins[i+1]:.1f}" for i in range(10)],
                "Записів": histogram,
            })
            st.bar_chart(histogram_data, x="Інтервал оцінки", y="Записів", color="#60a5fa", height=240)
            threshold = st.slider("Показати записи з оцінкою нижче порога", 0.0, 1.0, 0.7, 0.05, key="score_threshold")
            low_scores = result[confidence < threshold]
            st.write(f"Нижче порога {threshold:.2f}: **{len(low_scores)} із {len(result)}** ({len(low_scores) / len(result):.1%}).")
            st.dataframe(low_scores, hide_index=True, width="stretch", height=230,
                         column_config={"Оцінка моделі": st.column_config.NumberColumn(format="%.3f")})
            st.caption("Поріг лише фільтрує таблицю для перегляду; він не змінює прогнози та повний CSV. Низька оцінка не доводить помилку, а висока — правильність.")

        with record_tab:
            number = int(st.number_input("Номер запису", min_value=1, max_value=len(result), value=1, step=1, key=f"record_{signature[0][:16]}"))
            row = result.iloc[number - 1]
            code = row["Прогноз"]
            st.markdown(
                f'<div class="har-class" style="--class-color:{COLORS[code]}">Результат розпізнавання<br><b>{escape(row["Активність"])}</b><br><small>Код класу: {code} · оцінка: {row["Оцінка моделі"]:.3f}</small></div>',
                unsafe_allow_html=True,
            )
            if "Activity з CSV" in row:
                st.write("Початкова мітка з CSV:", str(row["Activity з CSV"]))
            if "subject" in data:
                st.write("Учасник із CSV:", str(data.iloc[number - 1]["subject"]))
            record_scores = pd.DataFrame({
                "Активність": [LABELS[name] for name in info["classes"]],
                "Оцінка Softmax": scores[number - 1],
                "Колір": [COLORS[name] for name in info["classes"]],
            })
            left, right = st.columns([1.2, 1])
            with left:
                st.bar_chart(record_scores, x="Активність", y="Оцінка Softmax", color="Колір", horizontal=True, height=280)
            with right:
                st.dataframe(record_scores.drop(columns="Колір").sort_values("Оцінка Softmax", ascending=False),
                             hide_index=True, width="stretch",
                             column_config={"Оцінка Softmax": st.column_config.NumberColumn(format="%.4f")})
            ranked = np.sort(scores[number - 1])
            st.caption(f"Різниця між двома найбільшими оцінками: {ranked[-1] - ranked[-2]:.4f}. Менша різниця означає ближчі вихідні оцінки цих класів.")

        with order_tab:
            if len(result) > 500:
                first = int(st.number_input("Початковий запис фрагмента", min_value=1, max_value=len(result), value=1, step=1, key=f"sequence_{signature[0][:16]}"))
            else:
                first = 1
            sequence = result.iloc[first - 1:first - 1 + 500].copy()
            sequence["Колір"] = sequence["Активність"].map(LABEL_COLORS)
            st.scatter_chart(sequence, x="Рядок", y="Активність", color="Колір", height=260)
            st.caption(f"Показано записи {first}–{first + len(sequence) - 1} у порядку CSV. Це не часова шкала: порядок рядків може об’єднувати різних учасників та окремі вимірювання.")
    else:
        st.info("Завантажте сумісний CSV та натисніть «Розпізнати активність».")
        st.markdown("**Після аналізу будуть доступні:**")
        left, right = st.columns(2)
        with left:
            st.write("Таблиця прогнозів і експорт CSV\n\nКількість та частка кожного класу\n\nСередня, мінімальна та максимальна оцінки")
        with right:
            st.write("Усі шість оцінок для вибраного запису\n\nЗаписи з оцінкою нижче обраного порога\n\nПослідовність прогнозів у порядку CSV")
st.caption("UCI HAR · 561 ознака · CNN · 6 класів")
