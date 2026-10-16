import pandas as pd

from src.utils import CFG, STG, log
from src.ingestion import run_ingestion


# Обработка продаж M5

def preprocess_sales(sales_file, calendar_file):

    calendar = pd.read_csv(
        calendar_file,
        usecols=["d", "date"]
    )

    calendar["date"] = pd.to_datetime(
        calendar["date"]
    )

    calendar = calendar.drop_duplicates()

    if calendar["d"].duplicated().any():
        raise ValueError(
            "Конфликт идентификаторов календаря"
        )

    calendar = calendar[
        calendar["date"].between(
            CFG["start"], CFG["end"]
        )
    ]

    day_columns = calendar["d"].tolist()

    date_map = calendar.set_index(
        "d"
    )["date"].to_dict()

    columns = [
        "id", "store_id", "cat_id"
    ] + day_columns

    parts = []
    rows_read = 0
    selected_rows = 0
    seen_ids = set()

    for chunk in pd.read_csv(
        sales_file,
        usecols=columns,
        chunksize=500
    ):

        rows_read += len(chunk)

        chunk = chunk[
            chunk["store_id"].isin(CFG["stores"])
            & chunk["cat_id"].isin(CFG["categories"])
        ]

        chunk = chunk.drop_duplicates()

        if (
            chunk["id"].duplicated().any()
            or chunk["id"].isin(seen_ids).any()
        ):
            raise ValueError(
                "Обнаружены повторные идентификаторы M5"
            )

        seen_ids.update(chunk["id"])
        selected_rows += len(chunk)

        if chunk.empty:
            continue

        values = chunk[day_columns]

        if values.isna().any().any():
            raise ValueError("Пропуски в продажах")

        if (values < 0).any().any():
            raise ValueError("Отрицательные продажи")

        grouped = chunk.groupby(
            "cat_id"
        )[day_columns].sum()

        parts.append(grouped)

    if not parts:
        raise ValueError(
            "Нет данных для выбранных магазинов"
        )

    daily = pd.concat(parts).groupby(
        level=0
    ).sum()

    daily = daily.reset_index().melt(
        id_vars="cat_id",
        var_name="d",
        value_name="sales"
    )

    daily["date"] = daily["d"].map(date_map)

    daily = daily.drop(columns="d")

    daily["week"] = (
        daily["date"]
        .dt.to_period("W-SUN")
        .dt.start_time
    )

    weekly = daily.groupby(
        ["week", "cat_id"],
        as_index=False
    ).agg(
        sales=("sales", "sum"),
        days=("date", "nunique")
    )

    # Оставляем только полные недели
    weekly = weekly[weekly["days"] == 7]

    weekly = weekly.drop(columns="days")

    weekly = weekly.sort_values(
        ["week", "cat_id"]
    ).reset_index(drop=True)

    daily.to_csv(
        STG / "sales_daily.csv",
        index=False
    )

    weekly.to_csv(
        STG / "sales_weekly.csv",
        index=False
    )

    log(
        "staging_sales",
        "M5 CSV",
        "success",
        read=rows_read,
        written=len(weekly),
        watermark=weekly["week"].max().date(),
        message="Недельная агрегация продаж"
    )

    print(f"Прочитано строк M5: {rows_read}")
    print(f"Выбрано товарных позиций: {selected_rows}")
    print(f"Дневных агрегатов: {len(daily)}")
    print(f"Недельных агрегатов: {len(weekly)}")

    return weekly


# Обработка праздничных дат

def preprocess_holidays(holidays):

    holidays = holidays.copy()
    rows_read = len(holidays)

    holidays["date"] = pd.to_datetime(
        holidays["date"]
    )

    holidays = holidays[
        holidays["date"].between(
            CFG["start"], CFG["end"]
        )
    ]

    holidays = holidays.drop_duplicates(
        subset=["date", "localName"]
    )

    holidays = holidays.sort_values("date")

    holidays["week"] = (
        holidays["date"]
        .dt.to_period("W-SUN")
        .dt.start_time
    )

    weekly = holidays.groupby(
        "week",
        as_index=False
    ).agg(
        holiday_count=("date", "nunique"),
        holiday_names=(
            "localName",
            lambda x: "; ".join(
                sorted(set(map(str, x)))
            )
        )
    )

    weekly["has_holiday"] = (
        weekly["holiday_count"] > 0
    ).astype(int)

    holidays.to_csv(
        STG / "holidays_daily.csv",
        index=False
    )

    weekly.to_csv(
        STG / "holidays_weekly.csv",
        index=False
    )

    log(
        "staging_holidays",
        "Nager.Date",
        "success",
        read=rows_read,
        written=len(weekly),
        watermark=CFG["end"],
        message="Агрегация праздничных дат"
    )

    print(f"Праздничных записей: {len(holidays)}")
    print(
        f"Уникальных праздничных дат: "
        f"{holidays['date'].nunique()}"
    )
    print(f"Недель с праздниками: {len(weekly)}")

    return weekly


# Обработка погодных данных

def preprocess_weather(weather):

    weather = weather.copy()
    rows_read = len(weather)

    weather["date"] = pd.to_datetime(
        weather["date"]
    )

    weather = weather.drop_duplicates()

    if weather["date"].duplicated().any():
        raise ValueError(
            "Конфликт погодных наблюдений"
        )

    columns = [
        "temperature_mean_c",
        "precipitation_mm"
    ]

    if weather[columns].isna().any().any():
        raise ValueError("Пропуски в погодных данных")

    if (weather["precipitation_mm"] < 0).any():
        raise ValueError("Отрицательные осадки")

    weather["week"] = (
        weather["date"]
        .dt.to_period("W-SUN")
        .dt.start_time
    )

    weekly = weather.groupby(
        "week",
        as_index=False
    ).agg(
        temperature_mean_c=(
            "temperature_mean_c", "mean"
        ),
        precipitation_mm=(
            "precipitation_mm", "sum"
        ),
        days=("date", "nunique")
    )

    weekly = weekly[weekly["days"] == 7]

    weather.to_csv(
        STG / "weather_daily.csv",
        index=False
    )

    weekly.to_csv(
        STG / "weather_weekly.csv",
        index=False
    )

    log(
        "staging_weather",
        "Open-Meteo",
        "success",
        read=rows_read,
        written=len(weekly),
        watermark=CFG["end"],
        message="Недельная агрегация погоды"
    )

    print(f"Дневных наблюдений: {len(weather)}")
    print(f"Полных недель: {len(weekly)}")

    return weekly


# Общий запуск обработки

def run_preprocessing():

    sales_file, calendar_file, holidays, weather = (
        run_ingestion()
    )

    print("\n--- STAGING: M5 ---")
    sales_weekly = preprocess_sales(
        sales_file, calendar_file
    )

    print("\n--- STAGING: Holidays ---")
    holidays_weekly = preprocess_holidays(
        holidays
    )

    print("\n--- STAGING: Weather ---")
    weather_weekly = preprocess_weather(
        weather
    )

    print("\nОбработка данных завершена")

    return (
        sales_weekly,
        holidays_weekly,
        weather_weekly
    )


if __name__ == "__main__":
    run_preprocessing()
