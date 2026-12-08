"""Compare Qwen3 checkpoints with the same GigaAM-v4 raw speech stage."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from report import CASES, DIGIT_WORDS, fraction, num, peak_memory, ratio, read_jsonl, stage, summarize, tokenize
from run_matrix import DATASET


RESULTS = DATASET/"results"/"docker-gigaam-qwen"
BASELINE = DATASET/"results"/"docker-gigaam-v4"
PROFILES = (
    ("Qwen3‑0.6B Q8_0", RESULTS/"full-gigaam-v4-rnnt-raw-q0.6-8cpu-14g"),
    ("Qwen3‑4B Q4_K_M", RESULTS/"full-gigaam-v4-rnnt-raw-q4-8cpu-14g"),
    ("Qwen3‑8B Q4_K_M", BASELINE/"full-gigaam-v4-rnnt-raw-q8-8cpu-14g"),
)


def load(folder):
    meta = json.loads((folder/"run.json").read_text())
    rows = read_jsonl(folder/"cases.jsonl")
    if meta["error"] or len(rows) != len(CASES) or {r["id"] for r in rows} != set(CASES):
        raise ValueError(f"Expected a complete 100-case result in {folder}")
    summary = summarize(folder, meta, rows)
    by_id = {row["id"]: row for row in rows}
    details = {row["id"]: row for row in summary["details"]}
    positive = [row for row in rows if row["expected_crm"] == "saved"]
    if len(positive) != 90 or len(details) != 90:
        raise ValueError(f"Unexpected case mix in {folder}")

    counts = Counter()
    for row in positive:
        key = row["id"]
        grade = details[key]
        phone = row["requested_phone"]
        expected = CASES[key]["expected_fields"]["lead"]
        if grade["qwen_lead_ok"]:
            counts["correct_lead"] += 1
            words = tokenize((row["fields"] or {}).get("lead"))
            if any(word in DIGIT_WORDS for word in words) and row["outcome"] == "not_implemented":
                counts["correct_spoken_rejected"] += 1
        if phone == expected:
            counts["correct_phone_sent"] += 1
        if phone is None and row["outcome"] == "not_implemented":
            counts["rejected_before_request"] += 1
        if grade["stt_phone_ok"] and phone and row["outcome"] == "no_client_by_phone":
            if any(phone == expected[:i] + expected[i+1:] for i in range(len(expected))):
                counts["single_digit_missing_in_sent_phone"] += 1
    summary["lead_flow"] = dict(counts)
    return summary, by_id


def render():
    outputs = [(label, folder, *load(folder)) for label, folder in PROFILES]
    content = [
        "# GigaAM-v4 `raw` с тремя версиями Qwen3", "",
        "Каждая связка получила 100 голосовых заметок из `voice-test-100-v2` в Docker на CPU, через имитатор Telegram "
        "и тестовую CRM. В наборе 90 сценариев с ожидаемой записью и 10 с ожидаемым отказом. Порог 80% равен 72 правильным записям за пять минут.", "",
        "Профили используют по 4 vCPU для GigaAM и Qwen, 14 ГиБ суммарного лимита контейнеров, одну очередь для каждой стадии "
        "и до трёх одновременно обрабатываемых заметок. Сравнение включает два новых прогона и сохранённый результат Qwen3‑8B "
        "на том же наборе и оборудовании. Qwen3‑0.6B использует штатный GGUF Q8_0 из сценария развёртывания проекта.", "",
        "## От расшифровки до записи", "",
        "| Qwen | Телефон GigaAM | Верный «Лид» после нормализации | Верный номер отправлен в CRM | Верный номер словами отклонён | У нужного клиента ≤5 мин | Ожидаемые отказы | Ошибочные записи |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, _, item, _ in outputs:
        flow = item["lead_flow"]
        content.append(f"| {label} | {fraction(item['stt_phone_correct'], item['stt_phone_eval_n'])} | "
                       f"{flow.get('correct_lead', 0)}/90 | {flow.get('correct_phone_sent', 0)}/90 | "
                       f"{flow.get('correct_spoken_rejected', 0)}/90 | {item['within_300_s']}/90 | "
                       f"{item['negative_correct']}/10 | {item['wrong_client'] + item['unexpected_writes']} |")
    content += ["", "Проверка «Лид после нормализации» переводит названия отдельных цифр в цифры при оценке. "
                 "CRM-адаптер получает поле в том виде, в котором его сформировала Qwen. Число отклонённых номеров словами "
                 "может входить в число верных лидов по рубрике.", "",
                 "| Qwen | Ошибки полей среди ответов | Ошибки лида при верном STT и ответе Qwen | Отказ адаптера до запроса | Сбой ответа Qwen |",
                 "|---|---:|---:|---:|---:|"]
    for label, _, item, _ in outputs:
        field_errors = ratio(item["field_errors"].get("any", 0), item["field_eval_n"])
        lead_errors = fraction(item["qwen_bad_lead_with_correct_stt"], item["qwen_lead_eval_n"])
        pre_validation = item["lead_flow"].get("rejected_before_request", 0)
        content.append(f"| {label} | {field_errors} | {lead_errors} | {pre_validation}/90 | {item['outcomes'].get('qwen_error', 0)}/100 |")
    content += ["", "Проверяемые поля — тема, описание, следующий шаг и срок. Ошибки номера учитываются отдельно.", "",
                 "## Скорость и ресурсы", "",
                 "| Qwen | GigaAM, среднее / p95, с | Qwen, среднее / p95, с | Очередь Qwen, среднее / p95, с | До правильной записи, среднее / p95, с | Пик GigaAM / Qwen, ГиБ | Совместный пик, ГиБ |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
    for label, _, item, _ in outputs:
        peak = item["same_sample_peak_bytes"]
        total = num(peak / 1024**3, 2) if peak is not None else "—"
        content.append(f"| {label} | {stage(item,'stt_seconds')} | {stage(item,'qwen_seconds')} | "
                       f"{stage(item,'qwen_queue_s')} | {stage(item,'crm_correct_elapsed_s')} | {peak_memory(item)} | {total} |")
    content += ["", "Время каждой модели отражает завершившиеся вызовы и приведено отдельно от очереди. "
                 "Пики наблюдались через `docker stats` и включают активный файловый кеш.", "",
                 "## Причины отказов", ""]
    for label, _, item, _ in outputs:
        failures = ", ".join(f"`{reason}` — {count}" for reason, count in sorted(item["positive_failures"].items()))
        content.append(f"- {label} — {failures or 'все положительные сценарии завершились правильной записью'}.")
        lost = item["lead_flow"].get("single_digit_missing_in_sent_phone", 0)
        if lost:
            content.append(f"  В {lost} случаях полный номер был в расшифровке, но отправленный номер отличался отсутствием одной цифры.")

    exact_transcripts = sum(len({rows[key]["transcript"] for _, _, _, rows in outputs}) == 1 for key in CASES)
    content += ["", "## Вывод", "",
                 f"Тексты расшифровок дословно совпали во всех трёх сериях у {exact_transcripts} из 100 сценариев.", ""]
    leader = max(outputs, key=lambda x: x[2]["within_300_s"])
    content.append(f"Лучший результат по правильным записям за пять минут показала {leader[0]} — {leader[2]['within_300_s']}/90.")
    if leader[2]["within_300_s"] < 72:
        content.append("С текущей обработкой поля «Лид» ни одна из трёх связок не прошла порог 80%.")
    content += ["", "## Исходные данные", ""]
    for label, folder, _, _ in outputs:
        path = os.path.relpath(folder, RESULTS)
        content.append(f"- {label} — [исходы 100 записей]({path}/cases.jsonl), [конфигурация]({path}/run.json).")
    content += ["- [Сводные метрики](metrics.json).", "- [Версии кода, образы и веса](environment.txt)."]
    metrics = {"identical_transcripts": exact_transcripts,
               "runs": [{"label": label, **item} for label, _, item, _ in outputs]}
    (RESULTS/"metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2)+"\n")
    (RESULTS/"Сравнение Qwen3 с GigaAM raw.md").write_text("\n".join(content)+"\n")


if __name__ == "__main__":
    render()
