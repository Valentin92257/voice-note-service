"""Compare a new ONNX run against the measured Whisper turbo reference."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from report import (CASES, fraction, normalize_phone_words, num, peak_memory,
                    ratio, read_jsonl, stage, summarize, tokenize)
from run_matrix import DATASET


def load(folder):
    raw = read_jsonl(folder/"cases.jsonl")
    info = json.loads((folder/"run.json").read_text())
    if info["error"] or len(raw) != 100 or {row["id"] for row in raw} != set(CASES):
        raise ValueError(f"Expected a complete 100-case result in {folder}")
    result = summarize(folder, info, raw)
    if len(result["long"]) != 1 or result["long"][0]["id"] != "101":
        raise ValueError(f"Missing long probe in {folder}")
    return result, {row["id"]: row for row in raw}


def peak(result):
    observed = result["same_sample_peak_bytes"]
    return num(observed / 1024**3, 2) if observed is not None else "—"


def grades(result):
    return {row["id"]: row for row in result["details"]}


def outcome(row):
    if row["outcome"] == "saved":
        if not row["crm_ok"]:
            return "запись не у того клиента"
        if row["elapsed_s"] <= 300:
            return "в срок"
        return "после 5 минут"
    return row["outcome"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DATASET/"results"/"docker-gigaam-v4")
    args = parser.parse_args()
    results = args.results.resolve()
    baseline = DATASET/"results"/"docker-cpu"/"full-turbo-q8-8cpu-14g"
    current = results/"full-gigaam-v4-rnnt-q8-8cpu-14g"
    raw_folder = results/"full-gigaam-v4-rnnt-raw-q8-8cpu-14g"
    turbo, turbo_rows = load(baseline)
    giga, giga_rows = load(current)
    named = [("Whisper turbo", turbo), ("GigaAM-v4 RNNT `e2e`", giga)]
    folders = [("Whisper turbo", baseline), ("GigaAM-v4 RNNT `e2e`", current)]
    raw, raw_rows = None, None
    if (raw_folder/"run.json").is_file():
        raw, raw_rows = load(raw_folder)
        named.append(("GigaAM-v4 RNNT `raw`", raw))
        folders.append(("GigaAM-v4 RNNT `raw`", raw_folder))
    content = [
        "# GigaAM-v4 RNNT и Whisper turbo в сервисе голосовых заметок", "",
        "Каждая связка получила один и тот же набор `voice-test-100-v2` в Docker на CPU. "
        "Результат Whisper взят из предыдущего прогона на том же Mac. "
        "Неизменные компоненты стенда — имитатор Telegram Bot API, `Qwen3-8B-Q4_K_M`, CRM-адаптер и тестовая CRM.", "",
        "Обе модели получали по 4 vCPU. Лимиты памяти составляли 6 ГиБ для бота с распознаванием, "
        "7,75 ГиБ для Qwen и 256 МиБ для вспомогательных сервисов. В основном прогоне до трёх заметок находились в работе. "
        "Верное сохранение означает, что CRM вернула ожидаемый ID клиента. Цель ≥80% соответствует 72 из 90 положительных сценариев.", "",
        "У GigaAM использованы русский язык и ONNX Runtime CPU. Выход `e2e` выдаёт нормализованный текст с пунктуацией. "
        "Отдельный выход `raw` выдаёт текст без такой обработки. "
        "Для аудио длиннее 30 с работала сегментация официальной моделью VAD, батч до четырёх сегментов. "
        "Контур Whisper использовал PyTorch FP32. Разница скорости отражает используемые реализации целиком.", "",
        "## Качество и время", "",
        "| Распознавание | Норм. WER | Телефон в расшифровке | Ошибки полей Qwen | Верная запись | Верная запись ≤5 мин | Ожидаемые отказы | Ошибочные записи |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, item in named:
        wer = item["stt_wer"]
        content.append(f"| {label} | {ratio(wer['normalized_errors'], wer['normalized_words'])} | "
                       f"{fraction(item['stt_phone_correct'], item['stt_phone_eval_n'])} | "
                       f"{ratio(item['field_errors'].get('any',0), item['field_eval_n'])} | "
                       f"{item['positive_correct']}/90 | {item['within_300_s']}/90 | "
                       f"{item['negative_correct']}/10 | {item['wrong_client'] + item['unexpected_writes']} |")
    content += ["", "WER — доля ошибок по словам после нормализации записи телефонов. Ошибки полей Qwen "
                 "учитывают тему, описание, следующий шаг и срок среди полученных ответов. Точность телефона "
                 "в знаменателе относится к положительным сценариям с расшифровкой.", "",
                 "| Распознавание | STT, среднее / p95, с | Qwen, среднее / p95, с | До правильной CRM, среднее / p95, с | Пик STT / Qwen, ГиБ | Совместный пик, ГиБ |",
                 "|---|---:|---:|---:|---:|---:|"]
    for label, item in named:
        content.append(f"| {label} | {stage(item,'stt_seconds')} | {stage(item,'qwen_seconds')} | "
                       f"{stage(item,'crm_correct_elapsed_s')} | {peak_memory(item)} | {peak(item)} |")
    content += ["", "Время STT и Qwen измерено без очереди по завершившимся вызовам, сквозное время включает обе очереди. "
                 "Память — наблюдаемый пик `docker stats`, включая активный файловый кеш. Qwen-стадия получает разные расшифровки.", "",
                 "| Распознавание | До 30 с | 30–60 с | От 60 с |", "|---|---:|---:|---:|"]
    for label, item in named:
        scores = " | ".join(f"{row['within_300_s']}/{row['n']}" for row in item["positive_by_duration"].values())
        content.append(f"| {label} | {scores} |")
    content += ["", "В таблице по длительности показано число правильных записей в CRM за пять минут.", "",
                 "## Отдельная запись длительностью 4:42", "",
                 "| Распознавание | STT, с | Qwen, с | До исхода, с | Телефон в тексте | Результат |",
                 "|---|---:|---:|---:|---|---|"]
    phone = CASES["069"]["expected_fields"]["lead"]
    for label, item in named:
        row = item["long"][0]
        present = ("да" if phone in normalize_phone_words(tokenize(row["transcript"])) else "нет") if row["transcript"] else "—"
        content.append(f"| {label} | {num(row['stt_seconds'])} | {num(row['qwen_seconds'])} | "
                       f"{num(row['elapsed_s'])} | {present} | {outcome(row)} |")

    def yn(value):
        return {True:"да", False:"нет", None:"—"}[value]

    case_runs = [turbo_rows, giga_rows]
    if raw_rows is not None:
        case_runs.append(raw_rows)
    comparisons = []
    for key in sorted(turbo_rows):
        outcomes = [outcome(rows[key]) for rows in case_runs]
        if len(set(outcomes)) > 1:
            comparisons.append((key, outcomes))
    content += ["", "## Расхождения по сценариям", ""]
    if comparisons:
        columns = ["ID", "Whisper turbo", "GigaAM `e2e`"]
        if raw_rows is not None:
            columns.append("GigaAM `raw`")
        columns.extend(["Телефон у `e2e`", "Лид Qwen после `e2e`"])
        content += ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        status = grades(giga)
        for key, outcomes in comparisons:
            details = status.get(key, {})
            cells = [key, *outcomes, yn(details.get("stt_phone_ok")), yn(details.get("qwen_lead_ok"))]
            content.append("| " + " | ".join(cells) + " |")
    else:
        content.append("Исходы CRM совпали во всех 100 сценариях.")

    failure_details = [row for row in giga["details"] if not row["crm_ok"]]
    lost_in_stt = sum(row["stt_phone_ok"] is False for row in failure_details)
    if lost_in_stt:
        content += ["", f"В {lost_in_stt} из {len(failure_details)} несохранённых у ожидаемого клиента сценариев "
                     "полный эталонный номер отсутствовал уже в расшифровке GigaAM `e2e`."]

    if raw:
        raw_failures = [row for row in raw["details"] if not row["crm_ok"]]
        missing = sum(row["stt_phone_ok"] is False for row in raw_failures)
        if raw_failures:
            content += ["", f"У GigaAM `raw` полный номер отсутствовал в {missing} из {len(raw_failures)} "
                         "сценариев без правильной записи в CRM."]
        rejected = [row for row in raw_failures if row["outcome"] == "not_implemented" and row["qwen_lead_ok"]]
        if rejected:
            content += ["", f"В {len(rejected)} сценариях с `raw` телефон из поля «Лид» совпал с эталоном после "
                         "перевода произнесённых цифр в числовую запись. CRM-адаптер отклонил исходное поле «Лид». "
                         "Аналитическая нормализация использована для оценки и не подменяла входные данные CRM в прогоне."]
        deadlines = raw["field_errors"].get("deadline", 0)
        if deadlines:
            content += ["", f"У `raw` поле «Срок» не совпало с эталоном по правилам проверки в {deadlines} "
                         f"из {raw['field_eval_n']} ответов Qwen."]

    diagnostic_file = current/"phone-output-diagnostic.json"
    if diagnostic_file.is_file():
        diagnostic = json.loads(diagnostic_file.read_text())
        restored = sum(row.get("raw", False) for row in diagnostic)
        e2e_correct = sum(row.get("e2e", False) for row in diagnostic)
        content += ["", "### Проверка выходов `raw` и `e2e`", "",
                     f"Повторили только распознавание для {len(diagnostic)} положительных сценариев, где исходный `e2e` потерял телефон. "
                     f"Полный номер обнаружен в {restored} выходах `raw` и в {e2e_correct} повторных выходах `e2e`. "
                     "Qwen и CRM в этом диагностическом повторе не запускались.", "",
                     f"[Результаты по ID]({os.path.relpath(diagnostic_file, results)})"]

    content += ["", "## Вывод", ""]
    for label, item in named:
        sla = item["within_300_s"]
        status = "достигла цели" if sla >= 72 else "не достигла цели"
        content.append(f"- {label} — {sla}/90, связка {status}.")
    content += ["", "Решение о переходе стоит подтвердить на реальных записях. В синтетическом наборе "
                 "телефоны часто произносятся цифрами по одной, а обычные заметки короче отдельной пробы 4:42."]

    content += ["", "## Исходные данные", ""]
    for label, folder in folders:
        files = ", ".join(f"[{text}]({os.path.relpath(folder/name, results)})" for text, name in
                          (("замеры всех записей", "cases.jsonl"), ("длинная запись", "long.jsonl"), ("конфигурация", "run.json")))
        content.append(f"- {label} — {files}.")
    content.append("- [Машиночитаемые метрики](metrics.json).")
    if (results/"environment.txt").is_file():
        content.append("- [Версии кода, образы и контрольные суммы весов](environment.txt).")
    metrics = {"whisper_turbo": turbo, "gigaam_v4_rnnt": giga}
    if raw:
        metrics["gigaam_v4_rnnt_raw"] = raw
    (results/"metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2)+"\n")
    (results/"Сравнение GigaAM-v4 и Whisper turbo.md").write_text("\n".join(content)+"\n")
    print(Counter(new["outcome"] for new in giga_rows.values()))


if __name__ == "__main__":
    main()
