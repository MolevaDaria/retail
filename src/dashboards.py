import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from datetime import datetime, timezone
from html import escape

from src.utils import (
    CFG, MART, DASH, LOG, LOGFILE, log
)


SUBJECT = DASH / "subject"
OPERATIONAL = DASH / "operational"

SUBJECT.mkdir(parents=True, exist_ok=True)
OPERATIONAL.mkdir(parents=True, exist_ok=True)

COLORS = {
    "FOODS": "#2563eb",
    "HOBBIES": "#16a34a",
    "HOUSEHOLD": "#ea580c"
}


# Загрузка актуальной витрины

def load_mart():

    path = MART / "fact_weekly_sales.csv"

    if not path.exists():
        raise FileNotFoundError(
            "Сначала выполните python -m src.mart"
        )

    df = pd.read_csv(path)

    df["week"] = pd.to_datetime(df["week"])

    df["holiday_names"] = (
        df["holiday_names"].fillna("")
    )

    df["holiday_status"] = df["has_holiday"].map({
        0: "Без праздников",
        1: "С праздниками"
    })

    return df.sort_values(
        ["week", "cat_id"]
    )


# Общий стиль графиков

def style_figure(fig, height=500):

    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(
            family="Arial",
            size=13
        ),
        margin=dict(
            l=65, r=35, t=80, b=70
        ),
        legend=dict(
            orientation="h",
            y=-0.2
        )
    )

    return fig


# Формирование HTML-страницы

def save_dashboard(path, title, subtitle,
                   indicators, figures):

    generated = datetime.now(
        timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S UTC")

    cards = ""

    for name, value in indicators.items():

        cards += f"""
        <div class="indicator">
            <div class="label">{escape(str(name))}</div>
            <div class="value">{escape(str(value))}</div>
        </div>
        """

    charts = ""

    for index, fig in enumerate(figures):

        charts += '<div class="chart">'

        charts += fig.to_html(
            full_html=False,
            include_plotlyjs=(index == 0),
            config={
                "responsive": True,
                "displaylogo": False
            }
        )

        charts += "</div>"

    html = f"""
    <!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport"
              content="width=device-width, initial-scale=1">
        <title>{escape(title)}</title>
        <style>
            body {{
                background: #f1f5f9;
                color: #172033;
                font-family: Arial, sans-serif;
                margin: 0;
            }}
            .header {{
                background: #172033;
                color: white;
                padding: 28px 36px;
            }}
            .header h1 {{
                margin: 0 0 12px;
                font-size: 28px;
            }}
            .header p {{
                color: #cbd5e1;
                margin: 0;
            }}
            .container {{
                max-width: 1500px;
                margin: auto;
                padding: 24px;
            }}
            .indicators {{
                display: grid;
                grid-template-columns:
                    repeat(auto-fit, minmax(180px, 1fr));
                gap: 16px;
                margin-bottom: 24px;
            }}
            .indicator {{
                background: white;
                border-radius: 12px;
                padding: 22px;
                border: 1px solid #e2e8f0;
            }}
            .label {{
                color: #64748b;
                font-size: 14px;
                margin-bottom: 12px;
            }}
            .value {{
                font-size: 26px;
                font-weight: bold;
            }}
            .chart {{
                background: white;
                border-radius: 12px;
                padding: 16px;
                margin-bottom: 20px;
                border: 1px solid #e2e8f0;
            }}
            .footer {{
                color: #64748b;
                padding: 20px;
                text-align: center;
                font-size: 13px;
            }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>{escape(title)}</h1>
            <p>{escape(subtitle)}</p>
        </div>
        <div class="container">
            <div class="indicators">
                {cards}
            </div>
            {charts}
        </div>
        <div class="footer">
            ПАС розничной торговли |
            Сформировано: {generated}
        </div>
    </body>
    </html>
    """

    path.write_text(
        html,
        encoding="utf-8"
    )


# 1. Динамика продаж

def sales_dynamics(df):

    fig = px.line(
        df,
        x="week",
        y="sales",
        color="cat_id",
        color_discrete_map=COLORS,
        title="Динамика недельных продаж",
        labels={
            "week": "Неделя",
            "sales": "Продано единиц",
            "cat_id": "Категория"
        },
        hover_data=[
            "temperature_mean_c",
            "precipitation_mm",
            "holiday_names"
        ]
    )

    fig.update_layout(
        xaxis=dict(
            type="date",
            rangeselector=dict(
                buttons=[
                    dict(
                        count=6,
                        label="6 мес.",
                        step="month",
                        stepmode="backward"
                    ),
                    dict(
                        count=1,
                        label="1 год",
                        step="year",
                        stepmode="backward"
                    ),
                    dict(
                        count=2,
                        label="2 года",
                        step="year",
                        stepmode="backward"
                    ),
                    dict(
                        step="all",
                        label="Весь период"
                    )
                ]
            ),
            rangeslider=dict(visible=True)
        )
    )

    categories = sorted(df["cat_id"].unique())

    buttons = [
        dict(
            label="Все категории",
            method="update",
            args=[{
                "visible": [
                    True for trace in fig.data
                ]
            }]
        )
    ]

    for category in categories:

        buttons.append(dict(
            label=category,
            method="update",
            args=[{
                "visible": [
                    trace.name == category
                    for trace in fig.data
                ]
            }]
        ))

    fig.update_layout(
        updatemenus=[
            dict(
                buttons=buttons,
                direction="down",
                x=1,
                y=1.18,
                xanchor="right"
            )
        ]
    )

    return style_figure(fig, 650)


# 2. Продажи в праздничные недели

def holiday_comparison(df):

    grouped = df.groupby(
        ["cat_id", "holiday_status"],
        as_index=False
    ).agg(
        mean_sales=("sales", "mean"),
        weeks=("week", "nunique")
    )

    fig = px.bar(
        grouped,
        x="cat_id",
        y="mean_sales",
        color="holiday_status",
        barmode="group",
        text_auto=".0f",
        title="Средние продажи в праздничные и обычные недели",
        color_discrete_map={
            "Без праздников": "#94a3b8",
            "С праздниками": "#2563eb"
        },
        labels={
            "cat_id": "Категория",
            "mean_sales": "Средние недельные продажи",
            "holiday_status": "Тип недели"
        },
        hover_data=["weeks"]
    )

    return style_figure(fig)


# 3. Температура и продажи

def temperature_sales(df):

    fig = px.scatter(
        df,
        x="temperature_mean_c",
        y="sales",
        color="cat_id",
        color_discrete_map=COLORS,
        title="Зависимость продаж от температуры",
        labels={
            "temperature_mean_c":
                "Средняя температура, °C",
            "sales": "Недельные продажи",
            "cat_id": "Категория"
        },
        hover_data=["week", "holiday_names"]
    )

    fig.update_traces(
        marker=dict(size=7, opacity=0.65)
    )

    return style_figure(fig)


# 4. Осадки и продажи

def precipitation_sales(df):

    fig = px.scatter(
        df,
        x="precipitation_mm",
        y="sales",
        color="cat_id",
        color_discrete_map=COLORS,
        title="Зависимость продаж от количества осадков",
        labels={
            "precipitation_mm":
                "Недельная сумма осадков, мм",
            "sales": "Недельные продажи",
            "cat_id": "Категория"
        },
        hover_data=["week"]
    )

    fig.update_traces(
        marker=dict(size=7, opacity=0.65)
    )

    return style_figure(fig)


# 5. Корреляционный анализ

def correlation_analysis(df):

    factors = [
        "temperature_mean_c",
        "precipitation_mm",
        "has_holiday"
    ]

    rows = []

    for category, group in df.groupby("cat_id"):

        correlations = group[
            ["sales"] + factors
        ].corr()["sales"]

        rows.append({
            "Категория": category,
            "Температура":
                correlations["temperature_mean_c"],
            "Осадки":
                correlations["precipitation_mm"],
            "Праздники":
                correlations["has_holiday"]
        })

    result = pd.DataFrame(rows)

    result.to_csv(
        SUBJECT / "correlations.csv",
        index=False
    )

    matrix = result.set_index("Категория")

    fig = px.imshow(
        matrix,
        text_auto=".3f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Корреляция продаж с внешними факторами",
        labels=dict(
            color="Корреляция Пирсона"
        )
    )

    print("\n--- Корреляционный анализ ---")
    print(result.round(3).to_string(index=False))

    return style_figure(fig, 420)


# Предметный дашборд

def build_subject_dashboard(df):

    indicators = {
        "Всего продано единиц":
            f"{df['sales'].sum():,}".replace(",", " "),
        "Товарных категорий":
            df["cat_id"].nunique(),
        "Полных недель":
            df["week"].nunique(),
        "Недель с праздниками":
            df.loc[
                df["has_holiday"] == 1, "week"
            ].nunique()
    }

    figures = [
        sales_dynamics(df),
        holiday_comparison(df),
        temperature_sales(df),
        precipitation_sales(df),
        correlation_analysis(df)
    ]

    path = SUBJECT / "index.html"

    save_dashboard(
        path,
        "Предметный дашборд",
        "Мониторинг продаж и внешних факторов | "
        f"{CFG['region']} | "
        f"{df['week'].min().date()} — "
        f"{df['week'].max().date()}",
        indicators,
        figures
    )

    log(
        "subject_dashboard",
        "MART",
        "success",
        read=len(df),
        written=1,
        message="Сформирован предметный HTML-дашборд"
    )

    print(f"\nПредметный дашборд: {path}")

    return path


# Операционный дашборд

def build_operational_dashboard(df):

    logs = pd.read_csv(LOGFILE)

    status_counts = logs.groupby(
        ["stage", "status"],
        as_index=False
    ).size()

    fig_status = px.bar(
        status_counts,
        x="stage",
        y="size",
        color="status",
        barmode="group",
        title="Количество операций по этапам и статусам",
        labels={
            "stage": "Этап",
            "size": "Количество операций",
            "status": "Статус"
        },
        color_discrete_map={
            "success": "#16a34a",
            "skipped": "#94a3b8",
            "failed": "#dc2626"
        }
    )

    raw_logs = logs[
        logs["stage"].str.startswith("raw_")
    ]

    volumes = raw_logs.groupby(
        "stage",
        as_index=False
    )[
        ["rows_read", "rows_written"]
    ].sum()

    fig_volume = px.bar(
        volumes,
        x="stage",
        y=["rows_read", "rows_written"],
        barmode="group",
        title="Объёмы чтения и записи данных RAW",
        labels={
            "stage": "Источник",
            "value": "Количество строк",
            "variable": "Операция"
        }
    )

    required = [
        "week", "cat_id", "sales",
        "temperature_mean_c",
        "precipitation_mm", "days",
        "holiday_count", "has_holiday",
        "region", "week_id", "category_id"
    ]

    duplicates = int(
        df.duplicated(["week", "cat_id"]).sum()
    )

    missing = int(
        df[required].isna().sum().sum()
    )

    negative_sales = int(
        (df["sales"] < 0).sum()
    )

    quality = pd.DataFrame({
        "Проверка": [
            "Дубликаты ключей",
            "Пропуски обязательных полей",
            "Отрицательные продажи"
        ],
        "Нарушения": [
            duplicates,
            missing,
            negative_sales
        ]
    })

    quality["Результат"] = quality[
        "Нарушения"
    ].map(
        lambda value:
            "OK" if value == 0 else "FAILED"
    )

    fig_quality = go.Figure(
        data=[go.Table(
            header=dict(
                values=list(quality.columns),
                fill_color="#172033",
                font=dict(color="white", size=14),
                align="left",
                height=35
            ),
            cells=dict(
                values=[
                    quality[column]
                    for column in quality.columns
                ],
                fill_color="#f1f5f9",
                align="left",
                height=32
            )
        )]
    )

    fig_quality.update_layout(
        title="Предварительный контроль качества витрины"
    )

    recent = logs.tail(12).copy()

    recent["time_utc"] = recent[
        "time_utc"
    ].str.slice(0, 19)

    columns = [
        "time_utc", "stage", "status",
        "rows_read", "rows_written",
        "watermark"
    ]

    fig_logs = go.Figure(
        data=[go.Table(
            header=dict(
                values=[
                    "Время UTC", "Этап", "Статус",
                    "Прочитано", "Записано",
                    "Watermark"
                ],
                fill_color="#172033",
                font=dict(color="white", size=12),
                align="left",
                height=35
            ),
            cells=dict(
                values=[
                    recent[column]
                    for column in columns
                ],
                fill_color="#f1f5f9",
                align="left",
                height=28
            )
        )]
    )

    fig_logs.update_layout(
        title="Последние операции системы"
    )

    indicators = {
        "Строк витрины": len(df),
        "Операций в журнале": len(logs),
        "Успешных операций":
            int((logs["status"] == "success").sum()),
        "Пропущенных операций":
            int((logs["status"] == "skipped").sum()),
        "Ошибок в журнале":
            int((logs["status"] == "failed").sum()),
        "Последняя неделя данных":
            str(df["week"].max().date())
    }

    pd.DataFrame(
        list(indicators.items()),
        columns=["indicator", "value"]
    ).to_csv(
        OPERATIONAL / "summary.csv",
        index=False
    )

    quality.to_csv(
        OPERATIONAL / "quality_summary.csv",
        index=False
    )

    logs.to_csv(
        OPERATIONAL / "load_log_snapshot.csv",
        index=False
    )

    figures = [
        style_figure(fig_status, 550),
        style_figure(fig_volume, 450),
        style_figure(fig_quality, 300),
        style_figure(fig_logs, 520)
    ]

    path = OPERATIONAL / "index.html"

    save_dashboard(
        path,
        "Операционный дашборд",
        "Мониторинг загрузки, обработки "
        "и качества данных",
        indicators,
        figures
    )

    log(
        "operational_dashboard",
        "MART and LOG",
        "success",
        read=len(logs),
        written=1,
        message="Сформирован операционный HTML-дашборд"
    )

    print("\n--- Операционные показатели ---")

    for name, value in indicators.items():
        print(f"{name}: {value}")

    print(f"\nОперационный дашборд: {path}")

    return path


# Общий запуск

def run_dashboards():

    df = load_mart()

    print("\n--- DASHBOARDS ---")
    print(f"Прочитано строк витрины: {len(df)}")

    subject = build_subject_dashboard(df)

    operational = build_operational_dashboard(df)

    print("\nОба дашборда успешно сформированы")

    return subject, operational


if __name__ == "__main__":
    run_dashboards()
