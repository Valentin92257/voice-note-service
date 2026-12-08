"""Summarize per-case Docker benchmark timings and errors into a Markdown report."""
from collections import Counter
import json
from math import ceil
from pathlib import Path
import re
from statistics import mean,median

BENCH=Path(__file__).resolve().parent
DATASET=BENCH.parent
RESULTS=DATASET/"results"/"docker-cpu"
CASES={row["id"]:row for line in (DATASET/"references.jsonl").read_text().splitlines() if (row:=json.loads(line))}
THEMES=[r'показ|посмотр|просмотр|осмотр',r'ипотек|плат[её]ж|расч[её]т',r'документ',r'скидк|торг|снижен\w* цен',
        r'брон',r'аренд|снять|съ[её]м',r'при[её]мк',r'договор',r'подбор|подобра|двухкомнат|поиск',
        r'обратн\w* связ|этаж|планировк']
FACTS=[
    (r'вечер',r'показ|посмотр|просмотр'),(r'ежемесяч|ежемес',r'плат[её]ж'),(r'документ',r'принест|взять|понадоб|нужн|список'),
    (r'скидк|торг',r'продав'),(r'брон',r'квартир|объект'),(r'метро',r'квартир|жиль'),
    (r'при[её]мк',r'перен|измен|нов\w* дат'),(r'проект|черновик',r'договор'),(r'двухкомнат|дв\w* комнат',r'квартир|вариант'),
    (r'планировк',r'этаж'),
]
ACTIONS=[
    (r'подтверд|согласова|уточн',r'показ|просмотр'),(r'отправ|высл|предостав',r'расч[её]т|плат[её]ж',r'дв[ае]|2'),
    (r'отправ|высл|предостав',r'документ'),(r'уточн|спрос|узна|обсуди',r'продав'),(r'уточн|узна|провер',r'брон'),
    (r'отправ|высл|предостав',r'три|3'),(r'согласов|уточн|перен',r'застройщик'),
    (r'отправ|высл|предостав',r'проект|черновик',r'договор'),(r'подобра|найт|поис|подбор',r'кухн',r'отдельн|изолир'),
    (r'уточн|провер|узна',r'этаж|выше'),
]
DIGIT_WORDS=dict(zip("ноль нуль один два три четыре пять шесть семь восемь девять".split(),"00123456789"))


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith("\n")]


def tokenize(text):
    return re.findall(r"[а-яa-z]+|\d+", (text or "").lower().replace("ё","е"))


def normalize_phone_words(tokens):
    result=[]
    index=0
    while index<len(tokens):
        end=index
        parts=[]
        while end<len(tokens):
            token=DIGIT_WORDS.get(tokens[end],tokens[end])
            if not token.isdecimal():
                break
            parts.append(token)
            end+=1
        if not parts:
            result.append(tokens[index])
            index+=1
            continue
        digits="".join(parts)
        result.extend(["7"+digits[1:]] if len(digits)==11 and digits[0] in "78" else tokens[index:end])
        index=end
    return result


def words_error(original, current):
    previous=list(range(len(current)+1))
    for i,token in enumerate(original,1):
        row=[i]
        for j,value in enumerate(current,1):
            row.append(min(row[-1]+1,previous[j]+1,previous[j-1]+(token!=value)))
        previous=row
    return previous[-1]


def field_grades(key, fields, target):
    i=(int(key)-1)%10
    result={
        k:all(re.search(regex,(fields.get(k) or ""),re.I) for regex in patterns)
        for k,patterns in {"topic":[THEMES[i]],"description":FACTS[i],"next_step":ACTIONS[i]}.items()
    }
    current=fields.get("deadline")
    expected=target["deadline"]
    if expected:
        day=expected[-2:]
        pattern=fr"\b{day}\s+(?:ноя|nov)|\b{day}[./-]11\b|\b(?:2026[-./])?11[-./]{day}\b"
        result["deadline"]=bool(re.search(pattern,current or "",re.I))
    else:
        result["deadline"]=not current
    return result


def timing(values):
    values=sorted(v for v in values if isinstance(v,(float,int)))
    if not values:
        return {"n":0,"mean":None,"p50":None,"p95":None,"max":None}
    return {"n":len(values),"mean":mean(values),"p50":median(values),"p95":values[ceil(.95*len(values))-1],"max":values[-1]}


def count_words(rows):
    values={"words":0,"errors":0,"normalized_words":0,"normalized_errors":0}
    for row in rows:
        original=tokenize(CASES[row["id"]]["transcript"])
        current=tokenize(row["transcript"])
        a,b=normalize_phone_words(original),normalize_phone_words(current)
        values["words"]+=len(original)
        values["errors"]+=words_error(original,current)
        values["normalized_words"]+=len(a)
        values["normalized_errors"]+=words_error(a,b)
    return values


def qwen_compute(row):
    prompt=row.get("qwen_prompt_tokens")
    generated=row.get("qwen_completion_tokens")
    prompt_rate=row.get("qwen_prompt_tokens_per_second")
    generated_rate=row.get("qwen_completion_tokens_per_second")
    if prompt is None or generated is None or not prompt_rate or not generated_rate:
        return None
    return prompt/prompt_rate+generated/generated_rate


def summarize(folder, run, rows):
    positive=[row for row in rows if row["expected_crm"]=="saved"]
    negative=[row for row in rows if row["expected_crm"]!="saved"]
    stt_pass=[]
    stt_evaluated=0
    bad_lead=[]
    valid_lead_evaluations=0
    absent_qwen=[]
    lead_ok_but_crm_failed=[]
    errors=Counter()
    details=[]
    for row in positive:
        ref=CASES[row["id"]]["expected_fields"]
        expected=ref["lead"]
        transcript=row["transcript"]
        stt_ok=None if transcript is None else expected in normalize_phone_words(tokenize(transcript))
        stt_evaluated+=transcript is not None
        fields=row["fields"]
        qwen_ok=False
        if fields is not None:
            leads=[w for w in normalize_phone_words(tokenize(fields.get("lead"))) if w.isdigit() and len(w)==11]
            qwen_ok=leads==[expected]
            grades=field_grades(row["id"],fields,ref)
            for key, passed in grades.items():
                if not passed:
                    errors[key]+=1
            if not all(grades.values()):
                errors["any"]+=1
        else:
            absent_qwen.append(row["id"])
        if qwen_ok and not row["crm_ok"]:
            lead_ok_but_crm_failed.append(row["id"])
        if stt_ok:
            stt_pass.append(row["id"])
            if fields is not None:
                valid_lead_evaluations+=1
                if not qwen_ok:
                    bad_lead.append(row["id"])
        details.append({"id":row["id"],"stt_phone_ok":stt_ok,"qwen_lead_ok":qwen_ok,
                        "field_grades":grades if fields is not None else None,"outcome":row["outcome"],"crm_ok":row["crm_ok"]})
    raw_memory=read_jsonl(folder/"docker-stats.jsonl")
    memory={}
    latest_memory={}
    total_peak=None
    for sample in raw_memory:
        raw=sample.get("MemUsage","").partition("/")[0].strip()
        match=re.fullmatch(r"([\d.]+)\s*(B|KiB|MiB|GiB)",raw)
        if match:
            n,unit=match.groups()
            current=float(n)*{"B":1,"KiB":1024,"MiB":1024**2,"GiB":1024**3}[unit]
            name=sample["Name"].removeprefix("voice-v2-cpu-").removesuffix("-1")
            memory[name]=max(current,memory.get(name,0))
            if name in {"bot","llama"}:
                latest_memory[name]=(sample["at"],current)
                timestamps=[v[0] for v in latest_memory.values()]
                if len(latest_memory)==2 and max(timestamps)-min(timestamps)<=1.5:
                    total_peak=max(total_peak or 0,sum(v[1] for v in latest_memory.values()))
    within=sum(row["crm_ok"] and row["elapsed_s"]<=300 for row in positive)
    lengths={}
    for low,high in ((0,30),(30,60),(60,300)):
        group=[row for row in positive if low<row["duration_s"]<=high]
        lengths[f"{low}–{high}"]={
            "n":len(group),
            "within_300_s":sum(row["crm_ok"] and row["elapsed_s"]<=300 for row in group),
            "stt":timing([row["stt_seconds"] for row in group if row["outcome"]!="stt_error"]),
            "qwen":timing([row["qwen_seconds"] for row in group if row["outcome"]!="qwen_error"]),
        }
    by_stage={key:timing([row.get(key) for row in rows if row["outcome"] not in failed])
        for key,failed in {
            "stt_seconds":{"stt_error"},
            "qwen_seconds":{"qwen_error"},
            "stt_queue_s":{"stt_error"},
            "qwen_queue_s":{"qwen_error"},
            "elapsed_s":{"timeout","stt_error","qwen_error"},
        }.items()}
    by_stage["qwen_compute_s"]=timing([qwen_compute(row) for row in rows])
    by_stage["crm_correct_elapsed_s"]=timing([row["elapsed_s"] for row in positive if row["crm_ok"]])
    timings={key:value for key,value in by_stage.items()}
    return {
        "name":folder.name,"run":run,"n":len(rows),"positive":len(positive),"negative":len(negative),
        "expected_rows":len(run.get("ids",[])) or 100,
        "positive_correct":sum(row["crm_ok"] for row in positive),"within_300_s":within,
        "negative_correct":sum(row["crm_ok"] for row in negative),
        "wrong_client":sum(row["outcome"]=="saved" and not row["crm_ok"] for row in positive),
        "unexpected_writes":sum(row["outcome"]=="saved" for row in negative),
        "outcomes":dict(Counter(row["outcome"] for row in rows)),
        "positive_failures":dict(Counter(
            "wrong_client" if row["outcome"]=="saved" else row["outcome"]
            for row in positive if not row["crm_ok"]
        )),
        "runtime_errors":[{"id":row["id"],"outcome":row["outcome"],"error":row["error"],
                           "elapsed_s":row["elapsed_s"],"stt_seconds":row["stt_seconds"],
                           "qwen_seconds":row["qwen_seconds"]}
                          for row in rows if row["outcome"] in {"stt_error","qwen_error","timeout"}],
        "stt_phone_correct":len(stt_pass),"stt_phone_eval_n":stt_evaluated,
        "qwen_bad_lead_with_correct_stt":len(bad_lead),
        "qwen_schema_absent":len(absent_qwen),"qwen_lead_eval_n":valid_lead_evaluations,
        "lead_ok_but_crm_failed":lead_ok_but_crm_failed,"field_errors":dict(errors),
        "field_eval_n":len(positive)-len(absent_qwen),
        "stt_wer":count_words([row for row in rows if row.get("transcript") is not None]),
        "times":timings, "positive_by_duration":lengths,"sampled_peak_by_service_bytes":memory,
        "memory_sample_count":len(raw_memory),"same_sample_peak_bytes":total_peak,
        "details":details,"long":read_jsonl(folder/"long.jsonl"),
    }


def num(number,digits=1):
    return f"{number:.{digits}f}".replace(".",",") if number is not None else "—"


def fraction(a,b):
    return f"{a}/{b}" if b else "—"


def ratio(a,b):
    return f"{num(100*a/b)}%" if b else "—"


def stage(out,key):
    t=out["times"][key]
    return f"{num(t['mean'])} / {num(t['p95'])}" if t["n"] else "—"


def peak_memory(summary):
    memory=summary["sampled_peak_by_service_bytes"]
    return " / ".join(num(memory[key]/1024**3,2) if key in memory else "—" for key in ("bot","llama"))


def distinct(plan):
    return f"`{plan['whisper']} + Qwen3-{plan['qwen']}B`"


def resource(plan):
    return str(plan["stt_cpu"]+plan["qwen_cpu"])+"/"+str((plan["stt_mib"]+plan["qwen_mib"]+256)//1024)


def render():
    outputs=[]
    for run_path in sorted(RESULTS.glob("*/run.json")):
        folder=run_path.parent
        outputs.append(summarize(folder,json.loads(run_path.read_text()),read_jsonl(folder/"cases.jsonl")))
    running=[]
    for folder in sorted(p for p in RESULTS.iterdir() if p.is_dir() and not (p/"run.json").exists()):
        running.append((folder.name,len(read_jsonl(folder/"cases.jsonl"))))
    host=(RESULTS/"host.txt").read_text().strip() if (RESULTS/"host.txt").exists() else "—"
    content=[
        "# Сквозное сравнение Whisper и Qwen3 на CPU в Docker","",
        f"Набор [`voice-test-100-v2`](../../README.md). Docker Desktop, Apple M3 Pro, Linux ARM64. Docker сообщает `{host}`.","",
        f"Результаты получены для {len(outputs)} серий. Контрольные и нагрузочные результаты относятся к локальному стенду.",
        "",
        "## Условия измерения","",
        "- Имитатор Bot API отдавал боту голосовые через обычные `getUpdates` и `getFile`, затем отправлял callback при появлении кнопки подтверждения. Aiogram, обработчики и CRM-адаптер взяты из репозитория. Mock CRM использовала фикстуры v2.",
        "- Обе модели работали на CPU. Whisper загружалась через mmap и выполняла по одному запросу за раз в FP32. Обе версии Qwen3 использовали веса GGUF Q4_K_M. У llama.cpp был один слот, контекст 4096, batch 128, ubatch 64 и тайм-аут обращения к Qwen 300 с. Сетевые задержки Telegram, рабочей CRM и ручное подтверждение требуют отдельных замеров.",
        "- В полных сериях использованы все 100 записей. До трёх сообщений одновременно находятся в работе. Одновременные сообщения приходят из разных чатов, привязанных к одному тестовому агенту. Для каждого нагрузочного профиля одни и те же десять коротких записей отправлялись двумя партиями по пять одновременно. Длинная проба — отдельное сообщение. Для неё запись 069 замедлена до примерно 282 секунд через FFmpeg.",
        "- Таймер сквозного замера начинается с отправки голосового в заглушку и заканчивается ответом mock CRM, появлением черновика без кнопки подтверждения или ошибкой. Для показателя ≤5 минут требуются запись и правильный клиент. Отказы и сбои входят в знаменатель положительных сценариев. Клиент стенда прекращает ждать исход через 600 с. Бот продолжает уже полученные задачи, поэтому необработанные сообщения могут увеличивать его очередь.",
        "- Время Whisper и Qwen считается с момента начала работы на соответствующей стадии. Средние и p95 по модели рассчитаны по вызовам, завершившимся без ошибки этой стадии. Время ожидания дано отдельно. Whisper включает декодирование OGG/Opus, Qwen — запрос к llama.cpp и проверку результата. В JSON есть также время вычислений Qwen по числу токенов и скорости из ответа llama.cpp. В таблицах **среднее / p95, с**. Для успешных записей сквозное время включает обе очереди.",
        "- Память ограничена через Docker cgroups. Число vCPU — сумма квот двух контейнеров моделей. У заглушки и CRM по 0,5 vCPU и 128 МиБ сверху. Указанный лимит RAM включает 256 МиБ для этих двух сервисов. Пики Whisper и Qwen могли прийтись на разное время. Пик моделей вместе — сумма показаний двух контейнеров моделей за один интервал. Показания `docker stats` включают активный файловый кеш, который зависит от лимита. Пиковое потребление и минимальная рабочая квота измеряются отдельно.",
        "- WER считается по словам после удаления регистра, пунктуации и различий «е/ё». Нормализованный WER дополнительно приводит запись полного номера к одному формату. «Телефон Whisper» означает, что полученная расшифровка содержит эталонный номер. При тайм-ауте без расшифровки сценарий учитывается в сквозной статистике и исключается из оценки точности Whisper. Выбор номера из нескольких оценивается на этапе Qwen. Ошибка полей — несовпадение темы, описания, следующего шага или срока по автоматическим правилам предыдущего отчёта. Ошибки Qwen на расшифровках могут наследовать ошибки Whisper.",
        "- Аудио синтетическое. Скорость на другом CPU, особенно на x86 VM с разделяемыми vCPU, и точность на записях участников пилота требуют замера на сервере. Замер отражает одну реализацию очереди и один прогон каждой конфигурации.",
        "- Часть тяжёлых серий прерывалась сном ноутбука. Интервалы обработки взяты из монотонного таймера Linux в Docker VM. Неожиданное отличие скорости `large-v3 + Qwen3-8B` между 6 и 8 vCPU требует повторного замера в одинаковых условиях.",
        "",
        "## Полные прогоны","",
        "| Связка | Всего | WER / норм. WER | Телефон Whisper | Ошибка полей Qwen | Записано правильно | ≤5 мин правильно | Ожидаемые отказы | Ошибочная запись |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    full=[o for o in outputs if o["name"].startswith("full-")]
    bursts=[o for o in outputs if o["name"].startswith("burst-")]
    for o in full:
        w=o["stt_wer"]
        wer=f"{ratio(w['errors'],w['words'])} / {ratio(w['normalized_errors'],w['normalized_words'])}"
        content.append(f"| {distinct(o['run'])} | {o['n']}/100 | {wer} | {fraction(o['stt_phone_correct'],o['stt_phone_eval_n'])} | {ratio(o['field_errors'].get('any',0),o['field_eval_n'])} | {fraction(o['positive_correct'],o['positive'])} | {fraction(o['within_300_s'],o['positive'])} | {fraction(o['negative_correct'],o['negative'])} | {o['wrong_client']+o['unexpected_writes']} |")
    content+=["",
              "| Связка | Whisper | Очередь Whisper | Qwen | Очередь Qwen | От отправки до правильной записи | Ошибка лида Qwen при полном номере STT | Пик RAM Whisper / Qwen, ГиБ | Пик моделей вместе, ГиБ |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for o in full:
        peak=o["same_sample_peak_bytes"]
        total_gib=num(peak/1024**3,2) if peak is not None else "—"
        content.append(f"| {distinct(o['run'])} | {stage(o,'stt_seconds')} | {stage(o,'stt_queue_s')} | {stage(o,'qwen_seconds')} | {stage(o,'qwen_queue_s')} | {stage(o,'crm_correct_elapsed_s')} | {fraction(o['qwen_bad_lead_with_correct_stt'],o['qwen_lead_eval_n'])} | {peak_memory(o)} | {total_gib} |")
    content+=["","### Ошибки по полям и сбои обработки","",
              "| Связка | Тема | Описание | Следующий шаг | Срок | Ответов Qwen по положительным случаям | Верный номер Qwen, но CRM не записала | Сбои Whisper / Qwen / общий тайм-аут |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for o in full:
        field_count=[o["field_errors"].get(key,0) for key in ("topic","description","next_step","deadline")]
        outcome=[o["outcomes"].get(key,0) for key in ("stt_error","qwen_error","timeout")]
        content.append(f"| {distinct(o['run'])} | "+" | ".join(map(str,field_count))+
                       f" | {fraction(o['field_eval_n'],o['positive'])} | {len(o['lead_ok_but_crm_failed'])} | "+' / '.join(map(str,outcome))+" |")
    failures=[o for o in full if o["positive_failures"]]
    if failures:
        content+=["","Причины, по которым положительные сценарии не завершились записью у нужного клиента. `no_note` — бот не показал кнопку подтверждения, `not_implemented` — адаптер отклонил поле «Лид», `no_client_by_phone` — CRM не нашла переданный номер, `wrong_client` — запись ушла другому клиенту.",""]
        for o in failures:
            reasons=", ".join(f"`{code}` — {count}" for code,count in sorted(o["positive_failures"].items()))
            content.append(f"- {distinct(o['run'])} — {reasons}.")
    tested=[o for o in full if o["n"]==100 and o["positive"]==90]
    if tested:
        maximum=num(max(case["duration_seconds"] for case in CASES.values()))
        content+=["","### Выполнение цели по времени","",
                  f"Цель ≥80% соответствует 72 из 90 положительных сценариев. Самое длинное исходное аудио в наборе длится {maximum} с. Проба записи около пяти минут вынесена в отдельную таблицу.",""]
        for o in sorted(tested,key=lambda o:o["within_300_s"],reverse=True):
            count=o["within_300_s"]
            share=ratio(count,o["positive"])
            status="цель выполнена" if count>=72 else "результат ниже цели"
            cpu,ram=resource(o["run"]).split("/")
            content.append(f"- {distinct(o['run'])} ({cpu} vCPU, {ram} ГиБ) — {count}/90 ({share}), {status}.")
        content+=["","| Связка | До 30 с, правильно ≤5 мин | 30–60 с, правильно ≤5 мин | 60–300 с, правильно ≤5 мин |",
                  "|---|---:|---:|---:|"]
        for o in tested:
            lengths=o["positive_by_duration"].values()
            counts=" | ".join(fraction(group["within_300_s"],group["n"]) for group in lengths)
            content.append(f"| {distinct(o['run'])} | {counts} |")
    if len(tested)>1:
        by_run={o["name"]:{row["id"]:row for row in read_jsonl(RESULTS/o["name"]/"cases.jsonl")}
                for o in tested}
        common_stt=set.intersection(*({key for key,row in records.items() if row["transcript"] is not None}
                                     for records in by_run.values()))
        common_qwen=set.intersection(*({key for key,row in records.items()
                                       if row["fields"] is not None and row["expected_crm"]=="saved"}
                                      for records in by_run.values()))
        content+=["","### Сравнение на общих сценариях","",
                  f"Для Whisper взяты {len(common_stt)} записей с расшифровкой во всех полных сериях. Для Qwen взяты {len(common_qwen)} положительных сценариев с ответом во всех полных сериях. Это уменьшает влияние тайм-аутов на сравнение.","",
                  "| Связка | Норм. WER | Среднее Whisper, с | Ошибка полей Qwen | Среднее Qwen, с |",
                  "|---|---:|---:|---:|---:|"]
        for o in tested:
            records=by_run[o["name"]]
            words=count_words([records[key] for key in sorted(common_stt)])
            whisper=timing([records[key]["stt_seconds"] for key in common_stt])["mean"]
            qwen=timing([records[key]["qwen_seconds"] for key in common_qwen])["mean"]
            errors=sum(not all(field_grades(key,records[key]["fields"],CASES[key]["expected_fields"]).values())
                       for key in common_qwen)
            wer=ratio(words["normalized_errors"],words["normalized_words"])
            content.append(f"| {distinct(o['run'])} | {wer} | {num(whisper)} | {ratio(errors,len(common_qwen))} | {num(qwen)} |")
    content+=["","## Конфигурации под нагрузкой","",
              "| Связка | vCPU / ГиБ | Шаги | Whisper | Qwen | До правильной CRM | Правильно ≤5 мин | Пик Whisper / Qwen, ГиБ | Пик моделей вместе, ГиБ |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for o in bursts:
        status=f"{o['n']}/{o['expected_rows']}"
        if o["run"]["error"]:
            if any(s.get("OOMKilled") for s in o["run"]["container_states"].values()):
                status+=" · OOM"
            else:
                status+=" · сбой"
        total=o["same_sample_peak_bytes"]
        total_gib=num(total/1024**3,2) if total is not None else "—"
        content.append(f"| {distinct(o['run'])} | {resource(o['run'])} | {status} | {stage(o,'stt_seconds')} | {stage(o,'qwen_seconds')} | {stage(o,'crm_correct_elapsed_s')} | {fraction(o['within_300_s'],o['positive'])} | {peak_memory(o)} | {total_gib} |")
    if bursts:
        content+=["","| Связка | vCPU / ГиБ | Норм. WER Whisper | Телефон Whisper | Ошибка лида Qwen при полном номере STT | Ошибка полей Qwen |",
                  "|---|---:|---:|---:|---:|---:|"]
        for o in bursts:
            w=o["stt_wer"]
            wer=ratio(w["normalized_errors"],w["normalized_words"])
            phone=fraction(o["stt_phone_correct"],o["stt_phone_eval_n"])
            lead=fraction(o["qwen_bad_lead_with_correct_stt"],o["qwen_lead_eval_n"])
            fields=ratio(o["field_errors"].get("any",0),o["field_eval_n"])
            content.append(f"| {distinct(o['run'])} | {resource(o['run'])} | {wer} | {phone} | {lead} | {fields} |")
    content+=["","### Длинная запись около пяти минут","",
              "| Связка | vCPU / ГиБ | Аудио, с | Whisper, с | Qwen, с | До исхода, с | Правильный клиент |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for o in outputs:
        for row in o["long"]:
            s=row["outcome"] if not row["crm_ok"] else "Да"
            content.append(f"| {distinct(o['run'])} | {resource(o['run'])} | {num(row['duration_s'])} | {num(row['stt_seconds'])} | {num(row['qwen_seconds'])} | {num(row['elapsed_s'])} | {s} |")
    for o in outputs:
        for row in o["long"]:
            if row["outcome"]=="no_note":
                lead=(row.get("fields") or {}).get("lead")
                phone=CASES["069"]["expected_fields"]["lead"]
                recognized=phone in normalize_phone_words(tokenize(row.get("transcript")))
                if recognized and not lead:
                    content+=["",f"В пробе {distinct(o['run'])} Whisper распознал номер, Qwen оставила поле «Лид» пустым. Бот не предложил подтвердить запись."]
    if len(tested)==6:
        best=max(tested,key=lambda o:o["within_300_s"])
        peak=best["same_sample_peak_bytes"]
        memory=f" Пик двух контейнеров моделей вместе составил {num(peak/1024**3,2)} ГиБ." if peak else ""
        exact=best["within_300_s"]
        content+=["","## Вывод для пилота","",
                  f"{distinct(best['run'])} дала лучший результат по своевременному сохранению — {exact}/90.{memory} Для заявки на CPU-сервер подходят **8 vCPU и 16 ГиБ RAM** с запасом на ОС и фоновые процессы.","",
                  "`Small + Qwen3-8B` прошла короткую серию при 6 vCPU и 12 ГиБ. Эта конфигурация пригодна как ориентир для малого потока коротких записей. Полные 100 сценариев с этой связкой измерены при 8 vCPU и 14 ГиБ.","",
                  "GPU для достижения цели на данном наборе и при измеренной нагрузке не требовался. Оценку для пилота на целевом CPU стоит подтвердить сквозным замером на реальных голосовых записях с учётом его очереди, сети и ручного подтверждения."]
    request_errors=[(o,item) for o in outputs for item in o["runtime_errors"]]
    if request_errors:
        content+=["","## Ошибки обработки отдельных записей",""]
        for o,item in request_errors:
            code=item["error"] or item["outcome"]
            content.append(f"- `{o['name']}`, сценарий {item['id']} — `{code}` через {num(item['elapsed_s'])} с от отправки.")
    failed=[o for o in outputs if o["run"]["error"]]
    if failed:
        content+=["","## Сбои стенда",""]
        for o in failed:
            content.append(f"- `{o['name']}` — {o['run']['error']}. [Лог контейнеров]({o['name']}/containers.log)")
    if running:
        content+=["","## Серии в работе",""]
        content.extend(f"- `{name}` — записано {n} исходов." for name,n in running)
    content+=["","## Данные по сериям","",
              "- [Сводка, средние значения, перцентили и ошибки по полям](metrics.json)",
              "- [Порядок тестов](progress.log)",
              "- [Версия Docker и идентификаторы образов](environment.txt)"]
    for o in outputs:
        name=o["name"]
        content.append(f"- `{name}` — [конфигурация]({name}/run.json)"+(f", [записи]({name}/cases.jsonl)" if o["n"] else ""))
    (RESULTS/"metrics.json").write_text(json.dumps({"host":host,"runs":outputs},ensure_ascii=False,indent=2)+"\n")
    (RESULTS/"Отчёт.md").write_text("\n".join(content)+"\n")
    print("Completed",len(outputs),"running",running)


if __name__=="__main__":
    render()
