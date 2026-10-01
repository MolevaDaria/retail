import pandas as pd

from src.utils import (
    RAW, CFG, log,
    get_json, save_json,
    load_json, file_hash
)


# 1. Загрузка исходных данных M5

def load_m5():

    directory = RAW / "m5"
    directory.mkdir(exist_ok=True)

    files = [
        "sales_train_validation.csv",
        "calendar.csv"
    ]

    manifest_path = directory / "manifest.json"
    manifest = load_json(manifest_path)

    for name in files:

        path = directory / name

        try:
            if not path.exists():
                raise FileNotFoundError(
                    f"Отсутствует файл: {path}"
                )

            checksum = file_hash(path)

            if manifest.get(name, {}).get("hash") == checksum:

                log(
                    "raw_m5", "M5 CSV", "skipped",
                    watermark=CFG["end"],
                    message=f"{name}: файл не изменился"
                )

                print(f"M5: {name} уже зарегистрирован")
                continue

            rows = sum(
                len(chunk)
                for chunk in pd.read_csv(
                    path,
                    usecols=[0],
                    chunksize=10000
                )
            )

            manifest[name] = {
                "hash": checksum,
                "rows": rows
            }

            save_json(manifest_path, manifest)

            log(
                "raw_m5", "M5 CSV", "success",
                read=rows,
                written=0,
                watermark=CFG["end"],
                message=f"{name}: зарегистрирован в RAW"
            )

            print(f"M5: {name}, строк: {rows}")

        except Exception as error:

            log(
                "raw_m5", "M5 CSV", "failed",
                message=str(error)
            )

            raise

    return (
        directory / files[0],
        directory / files[1]
    )


# 2. Загрузка праздничных дат

def load_holidays():

    directory = RAW / "holidays"
    directory.mkdir(exist_ok=True)

    start_year = pd.Timestamp(CFG["start"]).year
    end_year = pd.Timestamp(CFG["end"]).year
    country = CFG["country"]

    frames = []

    for year in range(start_year, end_year + 1):

        path = directory / f"{country}_{year}.json"

        try:
            cached = path.exists()

            if cached:
                records = load_json(path)

            else:
                records = get_json(
                    "https://date.nager.at/api/v3/"
                    f"PublicHolidays/{year}/{country}"
                )

            if not isinstance(records, list):
                raise ValueError("Некорректный ответ Nager.Date")

            if not all(
                "date" in row and "name" in row
                for row in records
            ):
                raise ValueError("Отсутствуют обязательные поля")

            if not cached:
                save_json(path, records)

            frames.append(pd.DataFrame(records))

            log(
                "raw_holidays", "Nager.Date",
                "skipped" if cached else "success",
                read=len(records),
                written=0 if cached else len(records),
                watermark=year,
                message="cached" if cached else "downloaded"
            )

            print(
                f"Nager.Date: {year}, "
                f"строк: {len(records)}, "
                f"{'cached' if cached else 'downloaded'}"
            )

        except Exception as error:

            log(
                "raw_holidays", "Nager.Date", "failed",
                watermark=year,
                message=str(error)
            )

            raise

    return pd.concat(frames, ignore_index=True)


# 3. Загрузка погодных данных

def load_weather():

    location = (
        f"{CFG['lat']}_{CFG['lon']}_"
        f"{CFG['timezone'].replace('/', '_')}"
    )

    directory = RAW / "weather" / location
    directory.mkdir(parents=True, exist_ok=True)

    start = pd.Timestamp(CFG["start"])
    end = pd.Timestamp(CFG["end"])

    months = pd.period_range(start, end, freq="M")

    frames = []

    for month in months:

        month_start = month.start_time.normalize()
        month_end = month.end_time.normalize()

        path = directory / f"{month}.json"

        try:
            cached = path.exists()

            if cached:
                data = load_json(path)

            else:
                data = get_json(
                    "https://archive-api.open-meteo.com/v1/archive",
                    params={
                        "latitude": CFG["lat"],
                        "longitude": CFG["lon"],
                        "start_date": month_start.date().isoformat(),
                        "end_date": month_end.date().isoformat(),
                        "daily": (
                            "temperature_2m_mean,"
                            "precipitation_sum"
                        ),
                        "timezone": CFG["timezone"]
                    }
                )

            daily = data["daily"]

            frame = pd.DataFrame({
                "date": pd.to_datetime(daily["time"]),
                "temperature_mean_c": daily["temperature_2m_mean"],
                "precipitation_mm": daily["precipitation_sum"]
            })

            expected = pd.date_range(month_start, month_end)

            if not frame["date"].equals(pd.Series(expected)):
                raise ValueError("Неполный погодный период")

            if not cached:
                save_json(path, data)

            frames.append(frame)

            log(
                "raw_weather", "Open-Meteo",
                "skipped" if cached else "success",
                read=len(frame),
                written=0 if cached else len(frame),
                watermark=month_end.date(),
                message="cached" if cached else "downloaded"
            )

            print(
                f"Open-Meteo: {month}, "
                f"строк: {len(frame)}, "
                f"{'cached' if cached else 'downloaded'}"
            )

        except Exception as error:

            log(
                "raw_weather", "Open-Meteo", "failed",
                watermark=str(month),
                message=str(error)
            )

            raise

    weather = pd.concat(frames, ignore_index=True)

    weather = weather[
        weather["date"].between(start, end)
    ]

    return weather.reset_index(drop=True)


# 4. Общий запуск загрузки

def run_ingestion():

    print("\n--- M5 ---")
    sales_file, calendar_file = load_m5()

    print("\n--- Nager.Date ---")
    holidays = load_holidays()

    print("\n--- Open-Meteo ---")
    weather = load_weather()

    print("\nЗагрузка завершена")
    print(f"Праздничных записей RAW: {len(holidays)}")
    print(f"Погодных наблюдений за период: {len(weather)}")

    return sales_file, calendar_file, holidays, weather


if __name__ == "__main__":
    run_ingestion()
