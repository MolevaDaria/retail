from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.utils import (
    CFG, META, DICT, MART, RUN_ID,
    log, save_json
)


def validate_quality(mart):
    print("\n--- DATA QUALITY ---")

    checks = []

    def check(name, description, violations):
        violations = int(violations)

        checks.append({
            "check": name,
            "description": description,
            "violations": violations,
            "status": "OK" if violations == 0 else "FAILED"
        })

    required = [
        "week", "cat_id", "sales",
        "temperature_mean_c", "precipitation_mm",
        "days", "holiday_count", "holiday_names",
        "has_holiday", "region",
        "week_id", "category_id"
    ]

    missing = set(required) - set(mart.columns)

    check(
        "required_columns",
        "Наличие обязательных столбцов",
        len(missing)
    )

    if not missing:
        # Полнота данных
        non_nullable = [
            c for c in required
            if c != "holiday_names"
        ]

        check(
            "completeness",
            "Пропуски обязательных значений",
            mart[non_nullable].isna().sum().sum()
        )

        # Уникальность ключей
        check(
            "uniqueness",
            "Дубликаты ключа неделя — категория",
            mart.duplicated(["week", "cat_id"]).sum()
        )

        # Типы данных
        numeric_columns = [
            "sales", "temperature_mean_c",
            "precipitation_mm", "days",
            "holiday_count", "has_holiday",
            "week_id", "category_id"
        ]

        invalid_types = sum(
            not pd.api.types.is_numeric_dtype(mart[c])
            for c in numeric_columns
        )

        invalid_types += int(
            not pd.api.types.is_datetime64_any_dtype(
                mart["week"]
            )
        )

        check(
            "data_types",
            "Соответствие типов данных",
            invalid_types
        )

        # Преобразование для проверки диапазонов
        num = mart[numeric_columns].apply(
            pd.to_numeric, errors="coerce"
        )

        dates = pd.to_datetime(
            mart["week"], errors="coerce"
        )

        check(
            "finite_values",
            "Конечность числовых значений",
            (~np.isfinite(num.to_numpy(dtype=float))).sum()
        )

        # Допустимость значений
        check(
            "sales_range",
            "Неотрицательные целочисленные продажи",
            (
                (num["sales"] < 0)
                | (num["sales"] % 1 != 0)
            ).sum()
        )

        check(
            "temperature_range",
            "Температура от -60 до +60 °C",
            (~num["temperature_mean_c"].between(-60, 60)).sum()
        )

        check(
            "precipitation_range",
            "Неотрицательное количество осадков",
            (num["precipitation_mm"] < 0).sum()
        )

        check(
            "holiday_count_range",
            "Допустимое количество праздничных дней",
            (
                ~num["holiday_count"].between(0, 7)
                | (num["holiday_count"] % 1 != 0)
            ).sum()
        )

        check(
            "holiday_flag",
            "Согласованность признака праздника",
            (
                ~num["has_holiday"].isin([0, 1])
                | (
                    num["has_holiday"]
                    != (num["holiday_count"] > 0).astype(int)
                )
            ).sum()
        )

        check(
            "full_weeks",
            "Наличие семи дней в каждой неделе",
            (num["days"] != 7).sum()
        )

        check(
            "week_start",
            "Начало недели в понедельник",
            (dates.dt.day_of_week != 0).sum()
        )

        # Проверка категорий и региона
        check(
            "valid_categories",
            "Допустимые категории товаров",
            (~mart["cat_id"].isin(CFG["categories"])).sum()
        )

        check(
            "valid_region",
            "Соответствие региону исследования",
            (mart["region"] != CFG["region"]).sum()
        )

        # Полнота временного ряда
        start = pd.Timestamp(CFG["start"])
        end = pd.Timestamp(CFG["end"])

        expected_weeks = pd.date_range(
            start=start,
            end=end - pd.Timedelta(days=6),
            freq="W-MON"
        )

        expected_keys = {
            (week, category)
            for week in expected_weeks
            for category in CFG["categories"]
        }

        actual_keys = set(
            zip(dates, mart["cat_id"])
        )

        check(
            "temporal_completeness",
            "Полнота временного ряда",
            len(expected_keys - actual_keys)
            + len(actual_keys - expected_keys)
        )

        check(
            "freshness",
            "Актуальность относительно конца периода",
            int(
                len(expected_weeks) == 0
                or dates.max() != expected_weeks.max()
            )
        )

        # Ссылочная целостность
        categories = pd.read_csv(
            DICT / "dim_category.csv"
        )

        weeks = pd.read_csv(
            DICT / "dim_week.csv",
            parse_dates=["week"]
        )

        category_pairs = set(zip(
            categories["category_id"],
            categories["cat_id"]
        ))

        week_pairs = set(zip(
            weeks["week_id"],
            weeks["week"]
        ))

        check(
            "category_fk",
            "Ссылочная целостность категорий",
            sum(
                pair not in category_pairs
                for pair in zip(
                    mart["category_id"],
                    mart["cat_id"]
                )
            )
        )

        check(
            "week_fk",
            "Ссылочная целостность недель",
            sum(
                pair not in week_pairs
                for pair in zip(
                    mart["week_id"], dates
                )
            )
        )

    results = pd.DataFrame(checks)

    passed = bool(
        (results["violations"] == 0).all()
    )

    report = {
        "run_id": RUN_ID,
        "checked_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "dataset": "fact_weekly_sales",
        "rows": len(mart),
        "total_checks": len(results),
        "passed_checks": int(
            (results["status"] == "OK").sum()
        ),
        "failed_checks": int(
            (results["status"] == "FAILED").sum()
        ),
        "passed": passed,
        "checks": checks
    }

    output = META / "quality"
    output.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output / "quality_checks.csv",
        index=False
    )

    save_json(
        output / "quality_report.json",
        report
    )

    save_json(
        output / "runs" / f"{RUN_ID}.json",
        report
    )

    print(results.to_string(index=False))

    print(f"\nВсего проверок: {len(results)}")
    print(f"Успешных: {report['passed_checks']}")
    print(f"Неуспешных: {report['failed_checks']}")

    log(
        "data_quality",
        "MART",
        "success" if passed else "failed",
        read=len(mart),
        written=0,
        message=(
            f"Проверок: {len(results)}, "
            f"нарушено: {report['failed_checks']}"
        )
    )

    if not passed:
        raise ValueError(
            "Контроль качества не пройден. "
            "Публикация витрины запрещена."
        )

    print("\nКонтроль качества успешно пройден")

    return report


if __name__ == "__main__":
    mart = pd.read_csv(
        MART / "fact_weekly_sales.csv",
        parse_dates=["week"],
        keep_default_na=False
    )

    validate_quality(mart)
