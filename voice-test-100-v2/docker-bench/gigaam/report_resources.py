"""Summarize measured resource profiles, including partial and refused runs."""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from report import num, peak_memory, read_jsonl, stage, summarize
from resources import CPU_SPLITS, PROFILES, RAM_SPLITS, RESULTS, SCREEN_IDS, passed
from run_matrix import DATASET


BASELINE = DATASET / "results" / "docker-gigaam-spoken-phone" / "full-gigaam-v4-rnnt-raw-q8-8cpu-14g"


def load(folder):
    metadata = json.loads((folder / "run.json").read_text())
    rows = read_jsonl(folder / "cases.jsonl")
    result = summarize(folder, metadata, rows)
    starts = [next(event["at"] for event in row["events"] if event["event"] == "submitted") for row in rows]
    if starts:
        ends = [start + row["elapsed_s"] for row, start in zip(rows, starts)]
        result["cases_per_minute"] = len(rows) * 60 / (max(ends) - min(starts))
    result["passed"] = passed(metadata, rows, result["expected_rows"])
    return result


def profile(item):
    run = item["run"]
    return (run["stt_cpu"] + run["qwen_cpu"], (run["stt_mib"] + run["qwen_mib"] + 256) // 1024)


def total_peak(item):
    value = item["same_sample_peak_bytes"]
    return num(value / 1024**3, 2) if value is not None else "—"


def status(item):
    run = item["run"]
    if run["error"]:
        killed = [name for name, state in run["container_states"].items() if state.get("OOMKilled")]
        return "OOM · " + ", ".join(killed) if killed else "сбой прогона"
    return "пройден" if item["passed"] else "ниже порога"


def render():
    baseline = load(BASELINE)
    screen, full = [], []
    for path in sorted(RESULTS.glob("*/run.json")):
        folder = path.parent
        (screen if folder.name.startswith("screen-") else full).append(load(folder))
    running = [folder.name for folder in RESULTS.iterdir()
               if folder.is_dir() and folder.name.startswith(("screen-", "full-"))
               and not (folder / "run.json").is_file()]
    text = [
        "# GigaAM-v4 raw + Qwen3‑8B при разных лимитах CPU и памяти", "",
        "Docker Desktop на Apple M3 Pro, Linux ARM64. CPU-контур использует GigaAM‑v4 `raw`, Qwen3‑8B Q4_K_M, "
        "имитатор Telegram, исправленный адаптер и тестовую CRM. Модели получают квоты CPU и RAM через cgroups. "
        "В каждой строке RAM включает 256 МиБ на обе заглушки. Они получают ещё до 0,5 vCPU каждая поверх квот моделей.", "",
        "Linux VM имела около 13,6 ГиБ доступной памяти. Значения 8/10/12/14 ГиБ относятся к сумме лимитов контейнеров. "
        "Пики измерены `docker stats` и включают активный файловый кеш. Полные прогоны допускают до трёх одновременно принятых сообщений.", "",
        "## Сравнение под одинаковой нагрузкой", "",
        "Две волны по шесть заметок. Всего восемь проверок сохранения и четыре проверки ожидаемого отказа. "
        "В каждой волне есть одна запись длиннее двух минут. Для сравнения времени и ресурсов взяты сценарии с известным штатным исходом. "
        "Критерий короткой серии — не менее 80% правильных сохранений за пять минут, полный прогон и отсутствие ошибочной записи.", "",
        f"ID сценариев `{', '.join(SCREEN_IDS)}`.", "",
        "| vCPU / ГиБ | vCPU GigaAM / Qwen | Лимит GigaAM / Qwen, ГиБ | Исходы | Правильно ≤5 мин | Верные отказы | GigaAM, с | Qwen, с | До правильной записи, с | Пик моделей, ГиБ | Результат |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for cpu, ram in PROFILES:
        item = next((r for r in screen if profile(r) == (cpu, ram)), None)
        if item is None:
            continue
        g_cpu, q_cpu = CPU_SPLITS[cpu]
        limits = " / ".join(num(mib / 1024, 2) for mib in RAM_SPLITS[ram])
        timely = f"{item['within_300_s']}/{item['positive']}" if item["positive"] else "—"
        refusals = f"{item['negative_correct']}/{item['negative']}" if item["negative"] else "—"
        text.append(f"| {cpu} / {ram} | {g_cpu} / {q_cpu} | {limits} | {item['n']}/12 | {timely} | {refusals} | "
                    f"{stage(item,'stt_seconds')} | {stage(item,'qwen_seconds')} | {stage(item,'crm_correct_elapsed_s')} | "
                    f"{total_peak(item)} | {status(item)} |")
    text += ["", "Время в таблицах дано как среднее / p95. Стадии модели приведены без очереди, время до CRM включает очереди.", "",
             "## Полные прогоны по 100 заметок", "",
             "Порог — 72 из 90 положительных сценариев. Базовые 8 vCPU / 14 ГиБ взяты из предыдущего прогона с тем же адаптером. "
             "Допуск к полному прогону проверялся в короткой серии. Вначале измерялся наименьший прошедший короткую серию профиль по памяти и CPU.", "",
             "| vCPU / ГиБ | Исходы | Правильно ≤5 мин | Верные отказы | Запись не туда | GigaAM, с | Qwen, с | Очередь Qwen, с | До правильной записи, с | Сценариев в минуту | Пик GigaAM / Qwen, ГиБ | Общий пик, ГиБ |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for item in [baseline, *sorted(full, key=profile)]:
        cpu, ram = profile(item)
        text.append(f"| {cpu} / {ram} | {item['n']}/100 | {item['within_300_s']}/{item['positive']} | "
                    f"{item['negative_correct']}/{item['negative']} | {item['wrong_client'] + item['unexpected_writes']} | "
                    f"{stage(item,'stt_seconds')} | {stage(item,'qwen_seconds')} | {stage(item,'qwen_queue_s')} | "
                    f"{stage(item,'crm_correct_elapsed_s')} | {num(item.get('cases_per_minute'),2)} | "
                    f"{peak_memory(item)} | {total_peak(item)} |")
    selection_file = RESULTS / "selection.json"
    selection = json.loads(selection_file.read_text()) if selection_file.is_file() else None
    if selection:
        text += ["", "## Минимальный проверенный лимит", ""]
        selected = selection["lowest_passing_full_profile"]
        if selected:
            item = next(r for r in full if list(profile(r)) == selected)
            text.append(f"**{selected[0]} vCPU и {selected[1]} ГиБ** — наименьший прошедший полный профиль из измеренных. "
                        f"Результат {item['within_300_s']}/90, общий пик моделей {total_peak(item)} ГиБ.")
        else:
            text.append("Среди меньших профилей полного подтверждения порога по времени не получено.")
        text += ["", "Для целевого сервера учитывайте время сетевых вызовов, запас на ОС и конкурирующие процессы. "
                     "Тест измеряет указанный поток и квоты на данном CPU."]
    elif running:
        text += ["", "В работе " + ", ".join(f"`{name}`" for name in sorted(running)) + "."]

    failures = [r for r in [*screen, *full] if r["run"]["error"]]
    if failures:
        text += ["", "## Сбои", ""]
        for item in failures:
            text.append(f"- `{item['name']}` — {item['run']['error']}. [Журнал]({item['name']}/containers.log)")
    base = os.path.relpath(BASELINE, RESULTS)
    if (RESULTS / "attempts-before-restart").is_dir():
        text += ["", "Первые попытки полного прогона прервались при остановке Docker Desktop. "
                     "Они не обработали записи. [Журнал исходной остановки](attempts-before-restart/full-4cpu-10g/runner.log)"]
    text += ["", "## Данные", "",
             f"- [Базовый полный прогон]({base}/cases.jsonl).",
             "- [Машиночитаемые метрики](metrics.json).",
             "- [Образы и контрольные суммы](environment.txt)."]
    for item in [*screen, *full]:
        name = item["name"]
        case_link = f", [исходы]({name}/cases.jsonl)" if (RESULTS / name / "cases.jsonl").is_file() else ""
        text.append(f"- `{name}` — [параметры]({name}/run.json){case_link}.")
    (RESULTS / "metrics.json").write_text(json.dumps({"baseline": baseline, "screen": screen, "full": full,
                                                      "selection": selection}, ensure_ascii=False, indent=2) + "\n")
    (RESULTS / "Нагрузка GigaAM и Qwen3.md").write_text("\n".join(text) + "\n")
    print(f"Completed {len(screen)} screen, {len(full)} full; active {running}")


if __name__ == "__main__":
    render()
