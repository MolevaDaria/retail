import pandas as pd

from src.utils import (
    CFG, MART, DICT, META,
    log, save_json, load_json
)

from src.preprocessing import run_preprocessing


# Формирование справочников

def build_dimensions(sales):

    categories = pd.DataFrame({
        "category_id": range(
            1, len(CFG["categories"]) + 1
        ),
        "cat_id": CFG["categories"]
    })

    category_names = {
        "FOODS": "Продукты питания",
        "HOBBIES": "Товары для хобби",
        "HOUSEHOLD": "Товары для дома"
    }

    categories["category_name"] = (
        categories["cat_id"].map(category_names)
    )

    stores = pd.DataFrame({
        "store_key": range(
            1, len(CFG["stores"]) + 1
        ),
        "store_id": CFG["stores"],
        "region_id": 1
    })

    weeks = pd.DataFrame({
        "week": sorted(sales["week"].unique())
    })

    weeks["week_id"] = range(1, len(weeks) + 1)
    weeks["year"] = weeks["week"].dt.year
    weeks["month"] = weeks["week"].dt.month

    weeks["week_of_year"] = (
        weeks["week"].dt.isocalendar().week.astype(int)
    )

    regions = pd.DataFrame({
        "region_id": [1],
        "region": [CFG["region"]],
        "weather_reference": ["Madison"],
        "latitude": [CFG["lat"]],
        "longitude": [CFG["lon"]]
    })

    holiday_types = pd.DataFrame({
        "holiday_type_id": [1],
        "holiday_type": ["Public holiday"],
        "source": ["Nager.Date"]
    })

    dimensions = {
        "dim_category": categories,
        "dim_store": stores,
        "dim_week": weeks,
        "dim_region": regions,
        "dim_holiday_type": holiday_types
    }

    for name, frame in dimensions.items():

        frame.to_csv(
            DICT / f"{name}.csv",
            index=False
        )

        print(f"{name}: {len(frame)} строк")

    return categories, weeks


# Контроль схемы данных

def validate_schema(mart):

    schema_path = META / "schema.json"

    schema = {
        "version": CFG["schema_version"],
        "dataset": "fact_weekly_sales",
        "grain": "week x category",
        "primary_key": ["week", "cat_id"],
        "columns": {
            column: str(dtype)
            for column, dtype in mart.dtypes.items()
        }
    }

    previous = load_json(schema_path)

    if previous and previous != schema:

        save_json(
            META / "schema_change.json",
            {
                "previous": previous,
                "current": schema
            }
        )

        log(
            "schema_validation",
            "MART",
            "failed",
            message="Обнаружено изменение схемы"
        )

        raise ValueError(
            "Схема изменилась. "
            "Требуется согласование изменений."
        )

    save_json(schema_path, schema)

    print(
        f"Схема данных: версия {schema['version']}"
    )


# Формирование аналитической витрины

def build_mart(sales, holidays, weather):

    print("\n--- Справочники ---")

    categories, weeks = build_dimensions(sales)

    mart = sales.merge(
        weather,
        on="week",
        how="left",
        validate="many_to_one"
    )

    mart = mart.merge(
        holidays,
        on="week",
        how="left",
        validate="many_to_one"
    )

    for column in ["holiday_count", "has_holiday"]:

        mart[column] = (
            mart[column].fillna(0).astype(int)
        )

    mart["holiday_names"] = (
        mart["holiday_names"].fillna("")
    )

    mart["region"] = CFG["region"]

    mart = mart.merge(
        weeks[["week", "week_id"]],
        on="week",
        how="left",
        validate="many_to_one"
    )

    mart = mart.merge(
        categories[["cat_id", "category_id"]],
        on="cat_id",
        how="left",
        validate="many_to_one"
    )

    mart = mart.sort_values(
        ["week", "cat_id"]
    ).reset_index(drop=True)

    # Предварительные проверки качества

    if mart.duplicated(["week", "cat_id"]).any():
        raise ValueError("Дубликаты ключей витрины")

    required = [
        "week", "cat_id", "sales",
        "temperature_mean_c", "precipitation_mm",
        "week_id", "category_id"
    ]

    if mart[required].isna().any().any():
        raise ValueError(
            "Пропуски в обязательных полях витрины"
        )

    expected = (
        mart["week"].nunique()
        * len(CFG["categories"])
    )

    if len(mart) != expected:
        raise ValueError(
            "Неполный набор недель и категорий"
        )

    validate_schema(mart)

    path = MART / "fact_weekly_sales.csv"
    temporary = path.with_suffix(".tmp")

    mart.to_csv(temporary, index=False)
    temporary.replace(path)

    log(
        "mart",
        "STAGING",
        "success",
        read=len(sales),
        written=len(mart),
        watermark=mart["week"].max().date(),
        message="Сформирована аналитическая витрина"
    )

    print("\n--- Аналитическая витрина ---")
    print(f"Количество строк: {len(mart)}")
    print(f"Количество столбцов: {len(mart.columns)}")
    print(f"Количество недель: {mart['week'].nunique()}")
    print(f"Количество категорий: {mart['cat_id'].nunique()}")

    print(
        f"Начало периода: {mart['week'].min().date()}"
    )

    print(
        f"Конец периода: {mart['week'].max().date()}"
    )

    print("\nПервые строки:")
    print(mart.head(9).to_string(index=False))

    print("\nВитрина успешно сформирована")

    return mart


def run_mart():

    sales, holidays, weather = run_preprocessing()

    return build_mart(
        sales, holidays, weather
    )


if __name__ == "__main__":
    run_mart()
