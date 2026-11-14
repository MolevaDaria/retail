import numpy as np
import pandas as pd
import plotly.express as px
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

from src.utils import CFG, MART, MODELS, DASH, log


FORECAST_DASH = DASH / "forecast"

MODELS.mkdir(parents=True, exist_ok=True)
FORECAST_DASH.mkdir(parents=True, exist_ok=True)

TEST_WEEKS = 20

BASE_FEATURES = [
    "week_of_year",
    "month",
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_52",
    "rolling_mean_4"
]

EXTERNAL_FEATURES = BASE_FEATURES + [
    "holiday_count",
    "has_holiday",
    "temperature_lag_1",
    "precipitation_lag_1"
]


# Загрузка аналитической витрины

def load_data():

    df = pd.read_csv(
        MART / "fact_weekly_sales.csv"
    )

    df["week"] = pd.to_datetime(df["week"])

    df = df.sort_values(
        ["cat_id", "week"]
    ).reset_index(drop=True)

    assert not df.duplicated(
        ["week", "cat_id"]
    ).any(), "Обнаружены дубликаты"

    return df


# Формирование признаков

def build_features(df):

    groups = []

    for category, group in df.groupby("cat_id"):

        g = group.sort_values("week").copy()

        assert g["week"].diff().dropna().eq(
            pd.Timedelta(days=7)
        ).all(), "Нарушена недельная периодичность"

        g["week_of_year"] = (
            g["week"].dt.isocalendar().week.astype(int)
        )

        g["month"] = g["week"].dt.month

        for lag in [1, 2, 4, 52]:

            g[f"lag_{lag}"] = (
                g["sales"].shift(lag)
            )

        g["rolling_mean_4"] = (
            g["sales"]
            .shift(1)
            .rolling(4)
            .mean()
        )

        # Используем только уже известную погоду

        g["temperature_lag_1"] = (
            g["temperature_mean_c"].shift(1)
        )

        g["precipitation_lag_1"] = (
            g["precipitation_mm"].shift(1)
        )

        groups.append(g)

    result = pd.concat(
        groups,
        ignore_index=True
    )

    result = result.dropna(
        subset=EXTERNAL_FEATURES + ["sales"]
    )

    return result


# Метрики качества прогнозирования

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    smape = np.mean(
        200 * np.abs(actual - predicted)
        / np.maximum(
            np.abs(actual) + np.abs(predicted),
            1e-8
        )
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "sMAPE_percent": float(smape)
    }


# Создание модели Random Forest

def create_model():

    return RandomForestRegressor(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=3,
        random_state=CFG.get("random_state", 42),
        n_jobs=-1
    )


# Проверка отсутствия утечки данных

def validate_features(original, prepared):

    for category, group in original.groupby("cat_id"):

        g = group.sort_values("week").set_index("week")

        p = prepared[
            prepared["cat_id"] == category
        ].set_index("week")

        for lag in [1, 2, 4, 52]:

            expected = g["sales"].shift(lag)

            np.testing.assert_allclose(
                p[f"lag_{lag}"],
                expected.loc[p.index]
            )

        expected_mean = (
            g["sales"].shift(1).rolling(4).mean()
        )

        np.testing.assert_allclose(
            p["rolling_mean_4"],
            expected_mean.loc[p.index]
        )

        np.testing.assert_allclose(
            p["temperature_lag_1"],
            g["temperature_mean_c"]
            .shift(1).loc[p.index]
        )

        np.testing.assert_allclose(
            p["precipitation_lag_1"],
            g["precipitation_mm"]
            .shift(1).loc[p.index]
        )

    print("Проверка лаговых признаков: OK")
    print("Использование будущих продаж: отсутствует")
    print("Использование будущей погоды: отсутствует")


# Обучение и временная валидация

def train_models(df):

    metric_rows = []
    prediction_rows = []
    importance_rows = []
    split_rows = []

    for category, group in df.groupby("cat_id"):

        g = group.sort_values("week").copy()

        assert len(g) > TEST_WEEKS

        train = g.iloc[:-TEST_WEEKS].copy()
        test = g.iloc[-TEST_WEEKS:].copy()

        assert train["week"].max() < test["week"].min()

        print(f"\n--- {category} ---")

        print(
            "Обучение:",
            train["week"].min().date(),
            "—",
            train["week"].max().date()
        )

        print(
            "Тестирование:",
            test["week"].min().date(),
            "—",
            test["week"].max().date()
        )

        print(f"Обучающих наблюдений: {len(train)}")
        print(f"Тестовых наблюдений: {len(test)}")

        split_rows.append({
            "category": category,
            "train_start": train["week"].min(),
            "train_end": train["week"].max(),
            "test_start": test["week"].min(),
            "test_end": test["week"].max(),
            "train_weeks": len(train),
            "test_weeks": len(test)
        })

        actual = test["sales"].to_numpy()

        # Базовая сезонная модель

        predictions = {
            "SeasonalNaive":
                test["lag_52"].to_numpy()
        }

        # Random Forest без внешних факторов

        rf_base = create_model()

        rf_base.fit(
            train[BASE_FEATURES],
            train["sales"]
        )

        predictions["RandomForest_Base"] = (
            rf_base.predict(test[BASE_FEATURES])
        )

        # Random Forest с внешними факторами

        rf_external = create_model()

        rf_external.fit(
            train[EXTERNAL_FEATURES],
            train["sales"]
        )

        predictions["RandomForest_External"] = (
            rf_external.predict(
                test[EXTERNAL_FEATURES]
            )
        )

        # Сохранение обученных моделей

        joblib.dump(
            {
                "model": rf_base,
                "features": BASE_FEATURES
            },
            MODELS / f"{category}_rf_base.joblib"
        )

        joblib.dump(
            {
                "model": rf_external,
                "features": EXTERNAL_FEATURES
            },
            MODELS / f"{category}_rf_external.joblib"
        )

        # Значимость признаков

        for model_name, model, features in [
            ("RandomForest_Base", rf_base, BASE_FEATURES),
            (
                "RandomForest_External",
                rf_external,
                EXTERNAL_FEATURES
            )
        ]:

            for feature, importance in zip(
                features,
                model.feature_importances_
            ):

                importance_rows.append({
                    "category": category,
                    "model": model_name,
                    "feature": feature,
                    "importance": float(importance)
                })

        # Расчёт метрик и сохранение прогнозов

        for model_name, predicted in predictions.items():

            metrics = calculate_metrics(
                actual, predicted
            )

            metric_rows.append({
                "category": category,
                "model": model_name,
                "train_weeks": len(train),
                "test_weeks": len(test),
                **metrics
            })

            for week, a, p in zip(
                test["week"],
                actual,
                predicted
            ):

                prediction_rows.append({
                    "week": week,
                    "category": category,
                    "model": model_name,
                    "actual": float(a),
                    "prediction": float(p),
                    "absolute_error": float(abs(a - p))
                })

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(prediction_rows)
    importance = pd.DataFrame(importance_rows)
    splits = pd.DataFrame(split_rows)

    metrics.to_csv(
        MODELS / "validation_metrics.csv",
        index=False
    )

    predictions.to_csv(
        MODELS / "validation_predictions.csv",
        index=False
    )

    importance.to_csv(
        MODELS / "feature_importance.csv",
        index=False
    )

    splits.to_csv(
        MODELS / "temporal_split.csv",
        index=False
    )

    return metrics, predictions, importance


# Сравнение моделей

def compare_models(metrics):

    comparison = metrics.pivot(
        index="category",
        columns="model",
        values="sMAPE_percent"
    ).reset_index()

    comparison["external_gain_pp"] = (
        comparison["RandomForest_Base"]
        - comparison["RandomForest_External"]
    )

    comparison["external_vs_baseline_pp"] = (
        comparison["SeasonalNaive"]
        - comparison["RandomForest_External"]
    )

    comparison.to_csv(
        MODELS / "model_comparison.csv",
        index=False
    )

    best = metrics.loc[
        metrics.groupby("category")[
            "sMAPE_percent"
        ].idxmin()
    ]

    best.to_csv(
        MODELS / "best_models.csv",
        index=False
    )

    print("\n--- Сравнение моделей по sMAPE ---")
    print(
        comparison.round(3).to_string(index=False)
    )

    print("\n--- Лучшие модели по категориям ---")
    print(
        best[
            ["category", "model", "sMAPE_percent"]
        ].round(3).to_string(index=False)
    )

    return comparison


# Визуализация фактических и прогнозных продаж

def build_forecast_dashboard(
    metrics, predictions, importance
):

    figures = []

    for category, group in predictions.groupby("category"):

        actual = group[
            ["week", "actual"]
        ].drop_duplicates("week")

        actual = actual.rename(
            columns={"actual": "value"}
        )

        actual["series"] = "Фактические продажи"

        predicted = group[
            ["week", "model", "prediction"]
        ].rename(columns={
            "model": "series",
            "prediction": "value"
        })

        plot_data = pd.concat(
            [actual, predicted],
            ignore_index=True
        ).sort_values("week")

        fig = px.line(
            plot_data,
            x="week",
            y="value",
            color="series",
            markers=True,
            title=f"Фактические и прогнозные продажи: {category}",
            labels={
                "week": "Неделя",
                "value": "Продано единиц",
                "series": "Ряд"
            },
            color_discrete_map={
                "Фактические продажи": "#172033",
                "SeasonalNaive": "#94a3b8",
                "RandomForest_Base": "#2563eb",
                "RandomForest_External": "#16a34a"
            }
        )

        figures.append(fig)

    # Сравнение метрик

    fig_metrics = px.bar(
        metrics,
        x="category",
        y="sMAPE_percent",
        color="model",
        barmode="group",
        text_auto=".2f",
        title="Сравнение точности прогнозных моделей",
        labels={
            "category": "Категория",
            "sMAPE_percent": "sMAPE, %",
            "model": "Модель"
        }
    )

    figures.append(fig_metrics)

    # Значимость внешних и исторических признаков

    external = importance[
        importance["model"] == "RandomForest_External"
    ].sort_values("importance")

    fig_importance = px.bar(
        external,
        x="importance",
        y="feature",
        color="category",
        orientation="h",
        barmode="group",
        title="Значимость признаков Random Forest External",
        labels={
            "importance": "Значимость",
            "feature": "Признак",
            "category": "Категория"
        }
    )

    figures.append(fig_importance)

    charts = []

    for i, fig in enumerate(figures):

        fig.update_layout(
            template="plotly_white",
            height=550,
            font=dict(family="Arial", size=13),
            legend=dict(
                orientation="h",
                y=-0.2
            )
        )

        charts.append(
            fig.to_html(
                full_html=False,
                include_plotlyjs=(i == 0),
                config={
                    "responsive": True,
                    "displaylogo": False
                }
            )
        )

    table = metrics.round(3).to_html(index=False)

    html = """
    <!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <title>Прогнозное ядро</title>
        <style>
            body {
                margin: 0;
                background: #f1f5f9;
                font-family: Arial, sans-serif;
                color: #172033;
            }
            header {
                background: #172033;
                color: white;
                padding: 28px 36px;
            }
            main {
                max-width: 1500px;
                margin: auto;
                padding: 24px;
            }
            section {
                background: white;
                border-radius: 12px;
                padding: 20px;
                margin-bottom: 20px;
            }
            table {
                width: 100%;
                border-collapse: collapse;
            }
            th, td {
                padding: 12px;
                border: 1px solid #e2e8f0;
                text-align: center;
            }
            th {
                background: #172033;
                color: white;
            }
        </style>
    </head>
    <body>
        <header>
            <h1>Прогнозное ядро</h1>
            <p>Прогнозирование недельных продаж |
            Временная валидация</p>
        </header>
        <main>
    """

    html += "<section><h2>Метрики качества</h2>"
    html += table + "</section>"

    for chart in charts:
        html += "<section>" + chart + "</section>"

    html += "</main></body></html>"

    path = FORECAST_DASH / "index.html"

    path.write_text(
        html,
        encoding="utf-8"
    )

    print(f"\nПрогнозный дашборд: {path}")

    return path


# Общий запуск прогнозного ядра

def run_forecasting():

    print("\n--- FORECASTING ---")

    original = load_data()

    print(
        f"Прочитано строк витрины: {len(original)}"
    )

    prepared = build_features(original)

    print(
        f"Наблюдений после формирования признаков: "
        f"{len(prepared)}"
    )

    print("\n--- Проверка отсутствия утечки ---")

    validate_features(original, prepared)

    metrics, predictions, importance = (
        train_models(prepared)
    )

    print("\n--- Метрики прогнозирования ---")

    print(
        metrics.round(3).to_string(index=False)
    )

    compare_models(metrics)

    build_forecast_dashboard(
        metrics,
        predictions,
        importance
    )

    log(
        "forecasting",
        "MART",
        "success",
        read=len(original),
        written=len(predictions),
        watermark=str(
            original["week"].max().date()
        ),
        message="Обучение и временная валидация моделей"
    )

    print("\nПрогнозное ядро успешно сформировано")

    return metrics


if __name__ == "__main__":
    run_forecasting()
