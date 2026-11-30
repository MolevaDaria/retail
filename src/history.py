from datetime import datetime, timezone
from pathlib import Path
import shutil

import pandas as pd

from src.utils import (
    P, CFG, MART, META, RUN_ID,
    log, save_json, load_json, file_hash
)

HISTORY = P / "data/history"
REGISTRY = HISTORY / "version_registry.json"

KEY = ["week", "cat_id"]


# Сравнение двух версий витрины

def compare_versions(previous, current):

    old = previous.set_index(KEY)
    new = current.set_index(KEY)

    added = new.index.difference(old.index)
    deleted = old.index.difference(new.index)
    common = old.index.intersection(new.index)

    changes = []

    for key in added:
        changes.append({
            "week": key[0],
            "cat_id": key[1],
            "change_type": "INSERT",
            "field": "",
            "old_value": "",
            "new_value": ""
        })

    for key in deleted:
        changes.append({
            "week": key[0],
            "cat_id": key[1],
            "change_type": "DELETE",
            "field": "",
            "old_value": "",
            "new_value": ""
        })

    changed_keys = set()

    columns = old.columns.intersection(new.columns)

    for key in common:

        for column in columns:

            old_value = old.loc[key, column]
            new_value = new.loc[key, column]

            if old_value != new_value:

                changed_keys.add(key)

                changes.append({
                    "week": key[0],
                    "cat_id": key[1],
                    "change_type": "UPDATE",
                    "field": column,
                    "old_value": old_value,
                    "new_value": new_value
                })

    summary = {
        "inserted": len(added),
        "deleted": len(deleted),
        "updated": len(changed_keys),
        "unchanged": len(common) - len(changed_keys)
    }

    return summary, changes


# Создание исторической версии

def run_history(
    source=None,
    history_dir=None,
    test_mode=False
):

    print("\n--- DATA HISTORIZATION ---")

    source = Path(
        source or MART / "fact_weekly_sales.csv"
    )

    history_dir = Path(history_dir or HISTORY)

    history_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    registry_path = (
        history_dir / "version_registry.json"
    )

    registry = load_json(registry_path)

    versions = registry.get("versions", [])

    current_hash = file_hash(source)

    current = pd.read_csv(
        source,
        keep_default_na=False
    )

    if current.duplicated(KEY).any():
        raise ValueError(
            "Обнаружены дубликаты ключей"
        )

    print(f"Строк витрины: {len(current)}")
    print(f"SHA-256: {current_hash}")

    # Проверка наличия изменений

    if versions:

        latest = versions[-1]

        previous_path = (
            history_dir / latest["snapshot"]
        )

        if file_hash(previous_path) != latest["sha256"]:
            raise ValueError(
                "Нарушена целостность снимка"
            )

        if latest["sha256"] == current_hash:

            print(
                "Изменения данных отсутствуют"
            )

            print(
                f"Текущая версия: {latest['version']}"
            )

            print(
                "Создание снимка пропущено"
            )

            if not test_mode:
                log(
                    "historization",
                    "MART",
                    "skipped",
                    read=len(current),
                    written=0,
                    message="Данные не изменились"
                )

            return latest

    # Определение номера новой версии

    version = (
        versions[-1]["version"] + 1
        if versions else 1
    )

    version_name = f"v{version:04d}"

    snapshot_name = (
        f"fact_weekly_sales_{version_name}.csv"
    )

    changes_name = (
        f"changes_{version_name}.csv"
    )

    # Сравнение с предыдущей версией

    if versions:

        previous = pd.read_csv(
            history_dir / versions[-1]["snapshot"],
            keep_default_na=False
        )

        summary, changes = compare_versions(
            previous,
            current
        )

    else:

        empty = current.iloc[0:0].copy()

        summary, changes = compare_versions(
            empty,
            current
        )

    # Сохранение снимка

    snapshot = history_dir / snapshot_name

    temporary = snapshot.with_suffix(".tmp")

    shutil.copyfile(source, temporary)

    if file_hash(temporary) != current_hash:
        temporary.unlink()
        raise ValueError(
            "Исходный файл изменился при копировании"
        )

    temporary.replace(snapshot)

    # Сохранение журнала изменений

    change_columns = [
        "week",
        "cat_id",
        "change_type",
        "field",
        "old_value",
        "new_value"
    ]

    pd.DataFrame(
        changes,
        columns=change_columns
    ).to_csv(
        history_dir / changes_name,
        index=False
    )

    # Регистрация версии

    record = {
        "version": version,
        "version_name": version_name,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "run_id": RUN_ID,
        "schema_version": CFG["schema_version"],
        "snapshot": snapshot_name,
        "changes_file": changes_name,
        "sha256": current_hash,
        "rows": len(current),
        "period_start": str(current["week"].min()),
        "period_end": str(current["week"].max()),
        "test_mode": test_mode,
        **summary
    }

    versions.append(record)

    save_json(
        registry_path,
        {
            "dataset": "fact_weekly_sales",
            "method": "Snapshot Versioning",
            "current_version": version,
            "versions": versions
        }
    )

    if not test_mode:

        log(
            "historization",
            "MART",
            "success",
            read=len(current),
            written=len(current),
            watermark=current["week"].max(),
            message=f"Создана версия {version_name}"
        )

    print(f"\nСоздана версия: {version_name}")
    print(f"Добавлено записей: {summary['inserted']}")
    print(f"Удалено записей: {summary['deleted']}")
    print(f"Изменено записей: {summary['updated']}")
    print(f"Без изменений: {summary['unchanged']}")
    print(f"Снимок: {snapshot}")
    print(f"Всего версий: {len(versions)}")

    print("\nИсторизация успешно выполнена")

    return record


if __name__ == "__main__":
    run_history()
