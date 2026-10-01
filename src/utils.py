from pathlib import Path
from datetime import datetime, timezone
import json
import time
import uuid
import hashlib

import pandas as pd
import requests


# Пути проекта
P = Path(__file__).resolve().parents[1]

RAW = P / "data/raw"
STG = P / "data/staging"
MART = P / "data/mart"
DICT = P / "dictionaries"
LOG = P / "logs"
META = P / "metadata"
DASH = P / "dashboards"
MODELS = P / "models"

for path in [RAW, STG, MART, DICT, LOG, META, DASH, MODELS]:
    path.mkdir(parents=True, exist_ok=True)


# Конфигурация
CFG = json.loads(
    (P / "config.json").read_text(encoding="utf-8")
)

RUN_ID = str(uuid.uuid4())
LOGFILE = LOG / "load_log.csv"

LOGCOLS = [
    "run_id",
    "time_utc",
    "stage",
    "source",
    "status",
    "rows_read",
    "rows_written",
    "watermark",
    "message"
]


def log(stage, source, status, read=0, written=0,
        watermark="", message=""):

    row = pd.DataFrame([[
        RUN_ID,
        datetime.now(timezone.utc).isoformat(),
        stage,
        source,
        status,
        int(read),
        int(written),
        str(watermark),
        str(message)
    ]], columns=LOGCOLS)

    row.to_csv(
        LOGFILE,
        mode="a",
        header=not LOGFILE.exists(),
        index=False
    )


def get_json(url, params=None):

    tries = CFG["api_retries"]
    timeout = CFG["api_timeout"]

    for attempt in range(tries):
        try:
            response = requests.get(
                url,
                params=params,
                timeout=timeout
            )

            response.raise_for_status()
            return response.json()

        except (requests.RequestException, ValueError) as error:

            if attempt == tries - 1:
                raise RuntimeError(
                    f"API недоступен: {error}"
                ) from error

            delay = min(2 ** attempt, 16)

            print(
                f"Ошибка запроса: {error}. "
                f"Повтор через {delay} сек."
            )

            time.sleep(delay)


def save_json(path, data):

    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    tmp.replace(path)


def load_json(path):

    if path.exists():
        return json.loads(
            path.read_text(encoding="utf-8")
        )

    return {}


def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()
