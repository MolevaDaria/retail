from html import escape

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.utils import (
    P, META, DASH, log, load_json
)

QUALITY = META / "quality"
CATALOG = META / "catalog"
HISTORY = P / "data/history"
OUTPUT = DASH / "governance"


def table(frame):

    return frame.to_html(
        index=False,
        border=0,
        classes="data-table",
        escape=True
    )


def chart(fig):

    fig.update_layout(
        template="plotly_white",
        font=dict(
            family="Arial",
            color="#172033"
        ),
        margin=dict(
            l=40, r=40, t=60, b=40
        )
    )

    return fig.to_html(
        full_html=False,
        include_plotlyjs=False
    )


def section(title, content):

    return f"""
    <section>
        <h2>{escape(title)}</h2>
        {content}
    </section>
    """


def card(title, value):

    return f"""
    <div class="card">
        <div class="card-label">
            {escape(str(title))}
        </div>
        <div class="card-value">
            {escape(str(value))}
        </div>
    </div>
    """


def run_governance_dashboard():

    print("\n--- DATA GOVERNANCE DASHBOARD ---")

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # Загрузка результатов контроля качества

    quality = pd.read_csv(
        QUALITY / "quality_checks.csv"
    )

    # Загрузка метаданных

    sources = pd.read_csv(
        CATALOG / "source_catalog.csv"
    )

    dictionary = pd.read_csv(
        CATALOG / "data_dictionary.csv"
    )

    column_lineage = pd.read_csv(
        CATALOG / "column_lineage.csv"
    )

    pipeline_lineage = pd.read_csv(
        CATALOG / "pipeline_lineage.csv"
    )

    passport = load_json(
        CATALOG / "dataset_passport.json"
    )

    inventory = pd.read_csv(
        CATALOG / "file_inventory.csv"
    )

    # Загрузка истории версий

    registry = load_json(
        HISTORY / "version_registry.json"
    )

    versions = pd.DataFrame(
        registry.get("versions", [])
    )

    # Основные показатели

    total = len(quality)

    passed = int(
        (quality["status"] == "OK").sum()
    )

    failed = total - passed

    quality_percent = (
        passed / total * 100
        if total else 0
    )

    cards = "".join([

        card("Строк витрины",
             passport["rows"]),

        card("Проверок качества",
             total),

        card("Успешных проверок",
             passed),

        card("Неуспешных проверок",
             failed),

        card("Качество данных",
             f"{quality_percent:.1f}%"),

        card("Источников данных",
             len(sources)),

        card("Полей витрины",
             len(dictionary)),

        card("Версий витрины",
             len(versions))
    ])

    # Диаграмма качества данных

    quality_summary = pd.DataFrame({

        "Результат": [
            "Успешно",
            "Неуспешно"
        ],

        "Количество": [
            passed,
            failed
        ]
    })

    fig_quality = px.pie(

        quality_summary,

        names="Результат",

        values="Количество",

        hole=0.65,

        title="Результаты контроля качества",

        color="Результат",

        color_discrete_map={
            "Успешно": "#16a34a",
            "Неуспешно": "#dc2626"
        }
    )

    fig_quality.update_traces(
        textinfo="label+value+percent"
    )

    fig_quality.update_layout(
        height=400,
        annotations=[dict(
            text=f"{quality_percent:.0f}%",
            x=0.5,
            y=0.5,
            font_size=30,
            showarrow=False
        )]
    )

    # Схема происхождения данных

    nodes = [
        "M5",
        "Nager.Date",
        "Open-Meteo",
        "RAW",
        "STAGING",
        "Контроль качества",
        "MART",
        "Предметный дашборд",
        "Операционный дашборд",
        "Прогнозное ядро",
        "Метаданные",
        "История версий"
    ]

    links = [

        (0, 3),
        (1, 3),
        (2, 3),

        (3, 4),
        (4, 5),
        (5, 6),

        (6, 7),
        (6, 8),
        (6, 9),
        (6, 10),
        (6, 11)
    ]

    fig_lineage = go.Figure(

        go.Sankey(

            arrangement="snap",

            node=dict(
                label=nodes,
                pad=25,
                thickness=22,
                color=[
                    "#64748b",
                    "#64748b",
                    "#64748b",
                    "#6366f1",
                    "#6366f1",
                    "#16a34a",
                    "#2563eb",
                    "#0d9488",
                    "#0d9488",
                    "#0d9488",
                    "#d97706",
                    "#d97706"
                ]
            ),

            link=dict(
                source=[x[0] for x in links],
                target=[x[1] for x in links],
                value=[1] * len(links),
                color="rgba(100,116,139,0.22)"
            )
        )
    )

    fig_lineage.update_layout(
        title="Происхождение и движение данных",
        height=550
    )

    # Паспорт аналитической витрины

    passport_table = pd.DataFrame([

        ["Идентификатор",
         passport["dataset_id"]],

        ["Наименование",
         passport["name"]],

        ["Предметная область",
         passport["domain"]],

        ["Ответственный",
         passport["owner_role"]],

        ["Версия схемы",
         passport["schema_version"]],

        ["Формат хранения",
         passport["storage_format"]],

        ["Гранулярность",
         passport["grain"]],

        ["Первичный ключ",
         ", ".join(passport["primary_key"])],

        ["Количество строк",
         passport["rows"]],

        ["Количество столбцов",
         passport["columns"]],

        ["Количество недель",
         passport["weeks"]],

        ["Регион",
         passport["region"]],

        ["Начало периода",
         passport["period_start"]],

        ["Последняя неделя",
         passport["period_end"]],

        ["Метод обновления",
         passport["update_method"]],

        ["SHA-256",
         passport["sha256"]]

    ], columns=["Параметр", "Значение"])

    # История версий

    if not versions.empty:

        version_columns = [

            "version_name",
            "created_at_utc",
            "schema_version",
            "rows",
            "inserted",
            "updated",
            "deleted",
            "unchanged"
        ]

        history_table = versions[
            version_columns
        ].copy()

        history_table.columns = [

            "Версия",
            "Дата создания UTC",
            "Версия схемы",
            "Строк",
            "Добавлено",
            "Изменено",
            "Удалено",
            "Без изменений"
        ]

        latest = registry["versions"][-1]

        changes = pd.read_csv(

            HISTORY / latest["changes_file"],

            keep_default_na=False
        )

        fig_history = px.bar(

            history_table,

            x="Версия",

            y=[
                "Добавлено",
                "Изменено",
                "Удалено"
            ],

            barmode="group",

            title="Изменения данных по версиям",

            labels={
                "value": "Количество записей",
                "variable": "Тип изменения"
            }
        )

        history_content = (

            table(history_table)

            + chart(fig_history)
        )

        changes_content = (

            f"<p>Всего записей журнала: "
            f"{len(changes)}. "
            f"Показано не более 20.</p>"

            + table(changes.head(20))
        )

    else:

        history_content = (
            "<p>Исторические версии отсутствуют.</p>"
        )

        changes_content = (
            "<p>Изменения отсутствуют.</p>"
        )

    # Формирование разделов страницы

    content = "".join([

        section(
            "Контроль качества данных",
            chart(fig_quality) + table(quality)
        ),

        section(
            "Каталог источников",
            table(sources)
        ),

        section(
            "Паспорт аналитической витрины",
            table(passport_table)
        ),

        section(
            "Словарь данных",
            table(dictionary)
        ),

        section(
            "Data Lineage",
            chart(fig_lineage)
            + "<p>Схема отображает основные "
              "направления движения данных. "
              "Ширина связей условная.</p>"
            + "<h3>Связи между компонентами</h3>"
            + table(pipeline_lineage)
            + "<h3>Происхождение полей</h3>"
            + table(column_lineage)
        ),

        section(
            "История версий витрины",
            history_content
        ),

        section(
            "Журнал изменений последней версии",
            changes_content
        ),

        section(
            "Реестр файлов проекта",
            f"<p>Зарегистрировано файлов: "
            f"{len(inventory)}.</p>"
            + table(inventory.head(20))
        )
    ])

    # HTML-страница

    html = f"""
    <!DOCTYPE html>
    <html lang="ru">

    <head>

        <meta charset="UTF-8">

        <meta name="viewport"
              content="width=device-width,
              initial-scale=1">

        <title>Управление данными</title>

        <script src="plotly.min.js"></script>

        <style>

            * {{
                box-sizing: border-box;
            }}

            body {{
                margin: 0;
                background: #f1f5f9;
                color: #172033;
                font-family: Arial, sans-serif;
            }}

            header {{
                background: #172033;
                color: white;
                padding: 32px;
            }}

            header h1 {{
                margin-top: 0;
            }}

            main {{
                padding: 24px;
            }}

            .cards {{
                display: grid;
                grid-template-columns:
                    repeat(auto-fit,
                    minmax(190px, 1fr));
                gap: 16px;
                margin-bottom: 24px;
            }}

            .card {{
                background: white;
                border-radius: 12px;
                padding: 22px;
                border: 1px solid #e2e8f0;
            }}

            .card-label {{
                color: #64748b;
                font-size: 14px;
                margin-bottom: 12px;
            }}

            .card-value {{
                font-size: 30px;
                font-weight: bold;
            }}

            section {{
                background: white;
                padding: 24px;
                border-radius: 12px;
                margin-bottom: 24px;
                overflow-x: auto;
                border: 1px solid #e2e8f0;
            }}

            h2 {{
                margin-top: 0;
            }}

            .data-table {{
                width: 100%;
                border-collapse: collapse;
                font-size: 14px;
            }}

            .data-table th {{
                background: #172033;
                color: white;
                padding: 12px;
                text-align: left;
            }}

            .data-table td {{
                padding: 10px;
                border-bottom:
                    1px solid #e2e8f0;
                overflow-wrap: anywhere;
            }}

            .data-table tr:nth-child(even) {{
                background: #f1f5f9;
            }}

            footer {{
                padding: 24px;
                text-align: center;
                color: #64748b;
            }}

        </style>

    </head>

    <body>

        <header>

            <h1>Управление данными</h1>

            <p>
                Data Governance |
                Контроль качества |
                Метаданные |
                Data Lineage |
                Историзация
            </p>

        </header>

        <main>

            <div class="cards">
                {cards}
            </div>

            {content}

        </main>

        <footer>
            Прогнозно-аналитическая система
            мониторинга продаж
        </footer>

    </body>

    </html>
    """

    # Локальная библиотека Plotly:
    # дашборд работает без интернета

    from plotly.offline import get_plotlyjs

    (OUTPUT / "plotly.min.js").write_text(

        get_plotlyjs(),

        encoding="utf-8"
    )

    path = OUTPUT / "index.html"

    path.write_text(
        html,
        encoding="utf-8"
    )

    log(
        "governance_dashboard",
        "METADATA / HISTORY",
        "success",
        read=total,
        written=1,
        message="Сформирован дашборд управления данными"
    )

    print(f"Проверок качества: {total}")
    print(f"Успешных проверок: {passed}")
    print(f"Неуспешных проверок: {failed}")
    print(f"Качество данных: {quality_percent:.1f}%")
    print(f"Источников: {len(sources)}")
    print(f"Полей витрины: {len(dictionary)}")
    print(f"Связей Data Lineage: {len(pipeline_lineage)}")
    print(f"Версий витрины: {len(versions)}")

    print(f"\nДашборд: {path}")

    print(
        "\nДашборд управления данными "
        "успешно сформирован"
    )


if __name__ == "__main__":

    run_governance_dashboard()
