from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.utils import MART, file_hash
from src.history import run_history


def test_history():

    source = MART / "fact_weekly_sales.csv"

    original_hash = file_hash(source)

    with TemporaryDirectory() as directory:

        root = Path(directory)

        history = root / "history"

        test_file = root / "test_mart.csv"

        data = pd.read_csv(
            source,
            keep_default_na=False
        )

        data.to_csv(test_file, index=False)

        print("\n--- ТЕСТ 1. Первичная версия ---")

        first = run_history(
            source=test_file,
            history_dir=history,
            test_mode=True
        )

        assert first["version"] == 1

        print("\n--- ТЕСТ 2. Повторный запуск ---")

        repeated = run_history(
            source=test_file,
            history_dir=history,
            test_mode=True
        )

        assert repeated["version"] == 1

        print("\n--- ТЕСТ 3. Изменение продаж ---")

        old_value = int(data.loc[0, "sales"])

        data.loc[0, "sales"] = old_value + 100

        data.to_csv(test_file, index=False)

        print(f"Старое значение: {old_value}")
        print(f"Новое значение: {old_value + 100}")

        second = run_history(
            source=test_file,
            history_dir=history,
            test_mode=True
        )

        assert second["version"] == 2
        assert second["updated"] == 1
        assert second["unchanged"] == len(data) - 1
        assert second["inserted"] == 0
        assert second["deleted"] == 0

        print("\n--- Журнал изменений ---")

        changes = pd.read_csv(
            history / second["changes_file"]
        )

        print(changes.to_string(index=False))

        print("\n--- Проверка сохранения истории ---")

        old_snapshot = pd.read_csv(
            history / first["snapshot"]
        )

        new_snapshot = pd.read_csv(
            history / second["snapshot"]
        )

        assert old_snapshot.loc[0, "sales"] == old_value

        assert (
            new_snapshot.loc[0, "sales"]
            == old_value + 100
        )

        print("Предыдущая версия сохранена: OK")
        print("Новая версия сохранена: OK")

    assert file_hash(source) == original_hash

    print("\nИсходная витрина не изменена: OK")
    print("Все тесты историзации пройдены")


if __name__ == "__main__":
    test_history()
