import sys
import json
import subprocess
import time
import uuid

from pathlib import Path
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"

STAGES = [
    ("Загрузка исходных данных", "src.ingestion"),
    ("Предварительная обработка", "src.preprocessing"),
    ("Формирование витрины", "src.mart"),
    ("Контроль качества", "src.quality"),
    ("Историзация данных", "src.history"),
    ("Прогнозирование продаж", "src.forecasting"),
    ("Формирование дашбордов", "src.dashboards"),
    ("Формирование метаданных", "src.metadata"),
    ("Дашборд управления данными", "src.governance_dashboard")
]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def run_pipeline():

    LOGS.mkdir(parents=True, exist_ok=True)

    run_id = str(uuid.uuid4())
    started_at = utc_now()
    start = time.perf_counter()

    results = []

    print("=" * 65)
    print("ПРОГНОЗНО-АНАЛИТИЧЕСКАЯ СИСТЕМА")
    print("Мониторинг продаж категорий товаров")
    print("=" * 65)

    print(f"Идентификатор запуска: {run_id}")
    print(f"Начало выполнения UTC: {started_at}")
    print(f"Количество этапов: {len(STAGES)}")

    success = True

    for number, (name, module) in enumerate(STAGES, 1):

        print("\n" + "=" * 65, flush=True)
        print(f"ЭТАП {number}/{len(STAGES)}. {name}", flush=True)
        print("=" * 65, flush=True)

        stage_start = time.perf_counter()
        stage_started_at = utc_now()

        process = subprocess.run(
            [sys.executable, "-m", module],
            cwd=ROOT
        )

        duration = round(
            time.perf_counter() - stage_start, 2
        )

        status = (
            "success"
            if process.returncode == 0
            else "failed"
        )

        results.append({
            "stage": number,
            "name": name,
            "module": module,
            "started_at_utc": stage_started_at,
            "finished_at_utc": utc_now(),
            "duration_seconds": duration,
            "status": status,
            "return_code": process.returncode
        })

        print(f"\nСтатус: {status}")
        print(f"Время выполнения: {duration} сек.")

        if process.returncode != 0:

            success = False

            print(f"\nОшибка на этапе: {name}")
            print("Выполнение конвейера остановлено")

            break

    total_duration = round(
        time.perf_counter() - start, 2
    )

    completed = sum(
        item["status"] == "success"
        for item in results
    )

    report = {
        "run_id": run_id,
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
        "status": "success" if success else "failed",
        "total_stages": len(STAGES),
        "completed_stages": completed,
        "duration_seconds": total_duration,
        "stages": results
    }

    report_path = LOGS / f"pipeline_{run_id}.json"

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    (LOGS / "pipeline_latest.json").write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("ИТОГИ ВЫПОЛНЕНИЯ КОНВЕЙЕРА")
    print("=" * 65)

    for item in results:

        label = (
            "OK"
            if item["status"] == "success"
            else "ERROR"
        )

        print(
            f"[{label}] {item['name']}: "
            f"{item['duration_seconds']} сек."
        )

    print(f"\nУспешных этапов: {completed}/{len(STAGES)}")
    print(f"Общее время: {total_duration} сек.")
    print(f"Отчёт о запуске: {report_path}")

    if success:

        print("\nСистема успешно обновлена")

    else:

        print("\nСистема завершила работу с ошибкой")
        sys.exit(1)


if __name__ == "__main__":
    run_pipeline()
