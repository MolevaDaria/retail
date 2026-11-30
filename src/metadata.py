from datetime import datetime, timezone

import pandas as pd

from src.utils import (
    P, CFG, MART, META, RUN_ID,
    log, save_json, load_json, file_hash
)


def run_metadata():

    print("\n--- METADATA & DATA LINEAGE ---")

    path = MART / "fact_weekly_sales.csv"

    mart = pd.read_csv(
        path,
        parse_dates=["week"],
        keep_default_na=False
    )

    output = META / "catalog"
    output.mkdir(parents=True, exist_ok=True)

    # 1. Каталог источников данных

    sources = pd.DataFrame([
        {
            "source_id": "M5",
            "name": "M5 Forecasting Accuracy",
            "type": "CSV",
            "url": (
                "https://www.kaggle.com/"
                "competitions/m5-forecasting-accuracy/data"
            ),
            "description": "Исторические продажи Walmart",
            "granularity": "Товар — магазин — день",
            "loading": "Локальные исходные файлы",
            "storage": "data/raw/m5"
        },
        {
            "source_id": "NAGER",
            "name": "Nager.Date",
            "type": "REST API / JSON",
            "url": "https://date.nager.at",
            "description": "Календарь праздничных дней",
            "granularity": "Праздничная дата",
            "loading": "По годам",
            "storage": "data/raw"
        },
        {
            "source_id": "METEO",
            "name": "Open-Meteo",
            "type": "REST API / JSON",
            "url": "https://archive-api.open-meteo.com",
            "description": "Исторические погодные данные",
            "granularity": "День",
            "loading": "По месяцам",
            "storage": "data/raw"
        }
    ])

    sources.to_csv(
        output / "source_catalog.csv",
        index=False
    )

    # 2. Паспорт аналитической витрины

    schema = load_json(META / "schema.json")

    passport = {
        "dataset_id": "fact_weekly_sales",
        "name": "Недельные продажи категорий товаров",
        "description": (
            "Аналитическая витрина продаж "
            "с погодными и календарными факторами"
        ),
        "domain": "Розничная торговля",
        "owner_role": "Аналитик данных",
        "schema_version": CFG["schema_version"],
        "storage_format": "CSV",
        "path": str(path.relative_to(P)),
        "grain": "Неделя — категория товаров",
        "primary_key": ["week", "cat_id"],
        "rows": len(mart),
        "columns": len(mart.columns),
        "weeks": mart["week"].nunique(),
        "categories": CFG["categories"],
        "stores": CFG["stores"],
        "region": CFG["region"],
        "period_start": str(mart["week"].min().date()),
        "period_end": str(mart["week"].max().date()),
        "weather_reference": {
            "city": "Madison",
            "latitude": CFG["lat"],
            "longitude": CFG["lon"],
            "timezone": CFG["timezone"],
            "limitation": (
                "Погода в репрезентативной точке, "
                "а не среднее по штату"
            )
        },
        "sources": sources["source_id"].tolist(),
        "update_method": "Повторный запуск ETL",
        "sha256": file_hash(path),
        "run_id": RUN_ID,
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat()
    }

    save_json(
        output / "dataset_passport.json",
        passport
    )

    # 3. Словарь полей аналитической витрины

    fields = [
        (
            "week",
            "Дата начала недели",
            "Дата",
            "M5 / calendar.csv",
            "Начало недели — понедельник"
        ),
        (
            "cat_id",
            "Код категории товаров",
            "Код",
            "M5",
            "Отбор категорий из конфигурации"
        ),
        (
            "sales",
            "Недельный объём продаж",
            "Штуки",
            "M5",
            "Сумма продаж по магазинам и категории"
        ),
        (
            "temperature_mean_c",
            "Средняя недельная температура",
            "°C",
            "Open-Meteo",
            "Среднее дневных температур за неделю"
        ),
        (
            "precipitation_mm",
            "Недельное количество осадков",
            "мм",
            "Open-Meteo",
            "Сумма дневных осадков за неделю"
        ),
        (
            "days",
            "Количество дней погодных наблюдений",
            "Дни",
            "Open-Meteo",
            "Количество уникальных дат недели"
        ),
        (
            "holiday_count",
            "Количество праздничных дней",
            "Дни",
            "Nager.Date",
            "Количество уникальных праздничных дат"
        ),
        (
            "holiday_names",
            "Названия праздников",
            "Текст",
            "Nager.Date",
            "Объединение уникальных названий"
        ),
        (
            "has_holiday",
            "Признак праздничной недели",
            "0 / 1",
            "Nager.Date",
            "1, если holiday_count больше 0"
        ),
        (
            "region",
            "Регион исследования",
            "Текст",
            "config.json",
            "Значение региона из конфигурации"
        ),
        (
            "week_id",
            "Идентификатор недели",
            "Код",
            "dim_week",
            "Соединение со справочником недель"
        ),
        (
            "category_id",
            "Идентификатор категории",
            "Код",
            "dim_category",
            "Соединение со справочником категорий"
        )
    ]

    dictionary = pd.DataFrame(
        fields,
        columns=[
            "field",
            "description",
            "unit",
            "source",
            "transformation"
        ]
    )

    dictionary["data_type"] = dictionary["field"].map(
        schema["columns"]
    )

    dictionary["nullable"] = False

    dictionary["empty_string_allowed"] = (
        dictionary["field"] == "holiday_names"
    )

    dictionary["primary_key"] = (
        dictionary["field"].isin(["week", "cat_id"])
    )

    dictionary["foreign_key"] = (
        dictionary["field"].map({
            "week_id": "dim_week.week_id",
            "category_id": "dim_category.category_id"
        }).fillna("")
    )

    assert set(dictionary["field"]) == set(mart.columns)

    dictionary.to_csv(
        output / "data_dictionary.csv",
        index=False
    )

    # 4. Data Lineage на уровне полей

    lineage = dictionary[[
        "field",
        "source",
        "transformation"
    ]].copy()

    lineage["raw_layer"] = lineage["source"].map({
        "M5": "RAW",
        "M5 / calendar.csv": "RAW",
        "Open-Meteo": "RAW",
        "Nager.Date": "RAW",
        "config.json": "CONFIG",
        "dim_week": "DICTIONARIES",
        "dim_category": "DICTIONARIES"
    })

    lineage["intermediate_layer"] = (
        lineage["raw_layer"].map({
            "RAW": "STAGING",
            "CONFIG": "CONFIG",
            "DICTIONARIES": "DICTIONARIES"
        })
    )

    lineage["target"] = (
        "fact_weekly_sales." + lineage["field"]
    )

    lineage["consumer"] = (
        lineage["field"].map({
            "week": "Предметный и прогнозный дашборды",
            "cat_id": "Предметный и прогнозный дашборды",
            "sales": "Дашборды и прогнозные модели",
            "temperature_mean_c": "Анализ погоды и прогноз",
            "precipitation_mm": "Анализ погоды и прогноз",
            "days": "Контроль качества",
            "holiday_count": "Анализ праздников и прогноз",
            "holiday_names": "Календарная аналитика",
            "has_holiday": "Анализ праздников и прогноз",
            "region": "Контроль качества и метаданные",
            "week_id": "Контроль ссылочной целостности",
            "category_id": "Контроль ссылочной целостности"
        })
    )

    lineage.to_csv(
        output / "column_lineage.csv",
        index=False
    )

    # 5. Data Lineage на уровне компонентов

    edges = [
        ("M5", "RAW M5", "Загрузка CSV"),
        ("Nager.Date", "RAW Holidays", "Загрузка JSON"),
        ("Open-Meteo", "RAW Weather", "Загрузка JSON"),

        ("RAW M5", "STAGING Sales", "Агрегация продаж"),
        ("RAW Holidays", "STAGING Holidays", "Агрегация праздников"),
        ("RAW Weather", "STAGING Weather", "Агрегация погоды"),

        ("STAGING Sales", "MART Candidate", "Продажи"),
        ("STAGING Holidays", "MART Candidate", "Праздники"),
        ("STAGING Weather", "MART Candidate", "Погода"),
        ("Dictionaries", "MART Candidate", "Идентификаторы"),

        ("MART Candidate", "Data Quality", "Проверка данных"),
        ("Data Quality", "Schema Validation", "Успешная проверка"),
        ("Schema Validation", "MART", "Публикация"),

        ("MART", "Subject Dashboard", "Аналитика"),
        ("MART", "Forecasting", "Признаки"),
        ("Forecasting", "Forecast Dashboard", "Прогнозы и метрики"),

        ("Load Log", "Operational Dashboard", "Журнал операций"),
        ("MART", "Operational Dashboard", "Состояние витрины"),
        ("MART", "Metadata Catalog", "Паспорт и контрольная сумма"),
        ("Data Quality", "Quality Reports", "Результаты проверок")
    ]

    graph = pd.DataFrame(
        edges,
        columns=["source", "target", "transformation"]
    )

    graph.to_csv(
        output / "pipeline_lineage.csv",
        index=False
    )

    # 6. Реестр файлов и контрольных сумм

    inventory = []

    for folder in [
        "data/raw",
        "data/staging",
        "data/mart",
        "dictionaries",
        "models",
        "dashboards"
    ]:

        for file in sorted((P / folder).rglob("*")):

            if not file.is_file():
                continue

            if file.name.startswith("."):
                continue

            inventory.append({
                "path": str(file.relative_to(P)),
                "layer": folder,
                "format": file.suffix.lstrip("."),
                "size_bytes": file.stat().st_size,
                "sha256": file_hash(file),
                "modified_at_utc": datetime.fromtimestamp(
                    file.stat().st_mtime,
                    tz=timezone.utc
                ).isoformat()
            })

    inventory = pd.DataFrame(inventory)

    inventory.to_csv(
        output / "file_inventory.csv",
        index=False
    )

    # 7. Журналирование результата

    log(
        "metadata",
        "PROJECT",
        "success",
        read=len(mart),
        written=0,
        message=(
            f"Источников: {len(sources)}; "
            f"полей: {len(dictionary)}; "
            f"связей: {len(graph)}; "
            f"файлов: {len(inventory)}"
        )
    )

    print("\n--- Каталог источников ---")
    print(
        sources[[
            "source_id", "name", "type"
        ]].to_string(index=False)
    )

    print("\n--- Словарь данных ---")
    print(
        dictionary[[
            "field", "data_type", "source"
        ]].to_string(index=False)
    )

    print("\n--- Data Lineage ---")
    print(
        lineage[[
            "source", "target"
        ]].to_string(index=False)
    )

    print("\n--- Итог ---")
    print(f"Источников: {len(sources)}")
    print(f"Описано полей: {len(dictionary)}")
    print(f"Связей между компонентами: {len(graph)}")
    print(f"Файлов в реестре: {len(inventory)}")
    print(f"Версия схемы: {CFG['schema_version']}")
    print(f"SHA-256 витрины: {passport['sha256']}")

    print("\nМетаданные успешно сформированы")


if __name__ == "__main__":
    run_metadata()
