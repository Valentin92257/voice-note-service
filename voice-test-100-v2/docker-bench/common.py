import json
from pathlib import Path

DATASET = Path("/dataset")
BOT_TOKEN = "900001:local_benchmark_token"
BOT_USER = {"id": 900001, "is_bot": True, "first_name": "Local benchmark", "username": "local_benchmark_bot"}
TG_BASE = "http://telegram:8081"
CRM_KEY = "bench-crm-key-local-only"
CRM_VIEW = "bench-crm-view-local-only"
FIRST_CHAT = 810000


def cases():
    rows = [json.loads(line) for line in (DATASET / "references.jsonl").read_text().splitlines()]
    extra = Path("/extra/case.json")
    if extra.is_file():
        rows.append(json.loads(extra.read_text()))
    return {row["id"]: row for row in rows}
