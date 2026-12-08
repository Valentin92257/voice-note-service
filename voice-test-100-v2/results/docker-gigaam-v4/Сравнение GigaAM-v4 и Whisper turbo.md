# GigaAM-v4 RNNT и Whisper turbo в сервисе голосовых заметок

Каждая связка получила один и тот же набор `voice-test-100-v2` в Docker на CPU. Результат Whisper взят из предыдущего прогона на том же Mac. Неизменные компоненты стенда — имитатор Telegram Bot API, `Qwen3-8B-Q4_K_M`, CRM-адаптер и тестовая CRM.

Обе модели получали по 4 vCPU. Лимиты памяти составляли 6 ГиБ для бота с распознаванием, 7,75 ГиБ для Qwen и 256 МиБ для вспомогательных сервисов. В основном прогоне до трёх заметок находились в работе. Верное сохранение означает, что CRM вернула ожидаемый ID клиента. Цель ≥80% соответствует 72 из 90 положительных сценариев.

У GigaAM использованы русский язык и ONNX Runtime CPU. Выход `e2e` выдаёт нормализованный текст с пунктуацией. Отдельный выход `raw` выдаёт текст без такой обработки. Для аудио длиннее 30 с работала сегментация официальной моделью VAD, батч до четырёх сегментов. Контур Whisper использовал PyTorch FP32. Разница скорости отражает используемые реализации целиком.

## Качество и время

| Распознавание | Норм. WER | Телефон в расшифровке | Ошибки полей Qwen | Верная запись | Верная запись ≤5 мин | Ожидаемые отказы | Ошибочные записи |
|---|---:|---:|---:|---:|---:|---:|---:|
| Whisper turbo | 5,4% | 90/90 | 3,3% | 90/90 | 90/90 | 10/10 | 0 |
| GigaAM-v4 RNNT `e2e` | 8,9% | 49/90 | 4,4% | 49/90 | 49/90 | 7/10 | 0 |
| GigaAM-v4 RNNT `raw` | 11,0% | 84/90 | 72,2% | 13/90 | 13/90 | 4/10 | 0 |

WER — доля ошибок по словам после нормализации записи телефонов. Ошибки полей Qwen учитывают тему, описание, следующий шаг и срок среди полученных ответов. Точность телефона в знаменателе относится к положительным сценариям с расшифровкой.

| Распознавание | STT, среднее / p95, с | Qwen, среднее / p95, с | До правильной CRM, среднее / p95, с | Пик STT / Qwen, ГиБ | Совместный пик, ГиБ |
|---|---:|---:|---:|---:|---:|
| Whisper turbo | 27,8 / 80,9 | 17,7 / 38,7 | 79,3 / 197,5 | 4,33 / 5,76 | 9,92 |
| GigaAM-v4 RNNT `e2e` | 1,4 / 2,3 | 10,4 / 20,2 | 34,1 / 86,3 | 2,54 / 5,42 | 7,95 |
| GigaAM-v4 RNNT `raw` | 1,6 / 2,4 | 10,7 / 19,9 | 28,3 / 33,9 | 2,27 / 5,60 | 7,87 |

Время STT и Qwen измерено без очереди по завершившимся вызовам, сквозное время включает обе очереди. Память — наблюдаемый пик `docker stats`, включая активный файловый кеш. Qwen-стадия получает разные расшифровки.

| Распознавание | До 30 с | 30–60 с | От 60 с |
|---|---:|---:|---:|
| Whisper turbo | 79/79 | 6/6 | 5/5 |
| GigaAM-v4 RNNT `e2e` | 45/79 | 0/6 | 4/5 |
| GigaAM-v4 RNNT `raw` | 9/79 | 4/6 | 0/5 |

В таблице по длительности показано число правильных записей в CRM за пять минут.

## Отдельная запись длительностью 4:42

| Распознавание | STT, с | Qwen, с | До исхода, с | Телефон в тексте | Результат |
|---|---:|---:|---:|---|---|
| Whisper turbo | — | — | 600,0 | — | timeout |
| GigaAM-v4 RNNT `e2e` | 12,1 | 26,6 | 38,7 | нет | no_client_by_phone |
| GigaAM-v4 RNNT `raw` | 12,3 | 27,9 | 40,2 | нет | not_implemented |

## Расхождения по сценариям

| ID | Whisper turbo | GigaAM `e2e` | GigaAM `raw` | Телефон у `e2e` | Лид Qwen после `e2e` |
|---|---|---|---|---|---|
| 001 | в срок | в срок | not_implemented | да | да |
| 003 | в срок | в срок | not_implemented | да | да |
| 004 | в срок | в срок | not_implemented | да | да |
| 005 | в срок | в срок | not_implemented | да | да |
| 006 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 007 | в срок | в срок | not_implemented | да | да |
| 008 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 009 | в срок | в срок | not_implemented | да | да |
| 010 | в срок | no_client_by_phone | в срок | нет | нет |
| 011 | в срок | в срок | not_implemented | да | да |
| 012 | в срок | в срок | not_implemented | да | да |
| 013 | в срок | в срок | not_implemented | да | да |
| 014 | в срок | no_client_by_phone | в срок | нет | нет |
| 015 | в срок | в срок | not_implemented | да | да |
| 016 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 017 | в срок | в срок | not_implemented | да | да |
| 018 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 019 | в срок | в срок | not_implemented | да | да |
| 020 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 021 | в срок | в срок | not_implemented | да | да |
| 022 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 023 | в срок | в срок | not_implemented | да | да |
| 024 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 025 | в срок | в срок | not_implemented | да | да |
| 026 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 027 | в срок | в срок | not_implemented | да | да |
| 028 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 029 | в срок | в срок | not_implemented | да | да |
| 030 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 031 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 032 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 033 | в срок | в срок | not_implemented | да | да |
| 034 | в срок | no_client_by_phone | в срок | нет | нет |
| 035 | в срок | в срок | not_implemented | да | да |
| 036 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 037 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 038 | в срок | no_client_by_phone | no_client_by_phone | нет | нет |
| 039 | в срок | в срок | not_implemented | да | да |
| 040 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 041 | в срок | в срок | not_implemented | да | да |
| 042 | в срок | no_client_by_phone | в срок | нет | нет |
| 043 | в срок | в срок | not_implemented | да | да |
| 044 | в срок | в срок | not_implemented | да | да |
| 045 | в срок | в срок | not_implemented | да | да |
| 046 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 047 | в срок | в срок | not_implemented | да | да |
| 048 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 049 | в срок | в срок | not_implemented | да | да |
| 050 | в срок | no_client_by_phone | в срок | нет | нет |
| 051 | в срок | в срок | not_implemented | да | да |
| 052 | в срок | в срок | not_implemented | да | да |
| 053 | в срок | в срок | not_implemented | да | да |
| 054 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 055 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 056 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 057 | в срок | в срок | not_implemented | да | да |
| 058 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 059 | в срок | в срок | not_implemented | да | да |
| 060 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 061 | в срок | в срок | not_implemented | да | да |
| 062 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 063 | в срок | в срок | not_implemented | да | да |
| 064 | в срок | в срок | not_implemented | да | да |
| 065 | в срок | в срок | not_implemented | да | да |
| 066 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 067 | в срок | в срок | not_implemented | да | да |
| 068 | в срок | в срок | not_implemented | да | да |
| 069 | в срок | в срок | not_implemented | да | да |
| 070 | в срок | в срок | not_implemented | да | да |
| 071 | в срок | в срок | not_implemented | да | да |
| 072 | в срок | в срок | not_implemented | да | да |
| 073 | в срок | в срок | not_implemented | да | да |
| 075 | в срок | в срок | not_implemented | да | да |
| 076 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 077 | в срок | в срок | not_implemented | да | да |
| 078 | в срок | no_client_by_phone | not_implemented | нет | нет |
| 079 | в срок | в срок | not_implemented | да | да |
| 080 | в срок | в срок | not_implemented | да | да |
| 081 | в срок | no_client_by_phone | no_client_by_phone | нет | нет |
| 082 | в срок | no_client_by_phone | в срок | нет | нет |
| 083 | в срок | no_client_by_phone | no_client_by_phone | нет | нет |
| 085 | в срок | no_client_by_phone | в срок | нет | нет |
| 086 | в срок | no_client_by_phone | no_client_by_phone | нет | нет |
| 087 | в срок | no_client_by_phone | в срок | нет | нет |
| 088 | в срок | no_client_by_phone | no_client_by_phone | нет | нет |
| 089 | в срок | no_client_by_phone | в срок | нет | нет |
| 090 | в срок | no_client_by_phone | в срок | нет | нет |
| 094 | no_client_by_phone | no_client_by_phone | not_implemented | — | — |
| 095 | no_client_by_phone | no_client_by_phone | not_implemented | — | — |
| 096 | no_client_by_phone | no_client_by_phone | not_implemented | — | — |
| 097 | no_client_by_phone | no_client_by_phone | not_implemented | — | — |
| 098 | redundant_client_by_phone | no_client_by_phone | not_implemented | — | — |
| 099 | redundant_client_by_phone | no_client_by_phone | not_implemented | — | — |
| 100 | redundant_client_by_phone | not_implemented | redundant_client_by_phone | — | — |

В 41 из 41 несохранённых у ожидаемого клиента сценариев полный эталонный номер отсутствовал уже в расшифровке GigaAM `e2e`.

У GigaAM `raw` полный номер отсутствовал в 6 из 77 сценариев без правильной записи в CRM.

В 67 сценариях с `raw` телефон из поля «Лид» совпал с эталоном после перевода произнесённых цифр в числовую запись. CRM-адаптер отклонил исходное поле «Лид». Аналитическая нормализация использована для оценки и не подменяла входные данные CRM в прогоне.

У `raw` поле «Срок» не совпало с эталоном по правилам проверки в 64 из 90 ответов Qwen.

### Проверка выходов `raw` и `e2e`

Повторили только распознавание для 41 положительных сценариев, где исходный `e2e` потерял телефон. Полный номер обнаружен в 35 выходах `raw` и в 0 повторных выходах `e2e`. Qwen и CRM в этом диагностическом повторе не запускались.

[Результаты по ID](full-gigaam-v4-rnnt-q8-8cpu-14g/phone-output-diagnostic.json)

## Вывод

- Whisper turbo — 90/90, связка достигла цели.
- GigaAM-v4 RNNT `e2e` — 49/90, связка не достигла цели.
- GigaAM-v4 RNNT `raw` — 13/90, связка не достигла цели.

Решение о переходе стоит подтвердить на реальных записях. В синтетическом наборе телефоны часто произносятся цифрами по одной, а обычные заметки короче отдельной пробы 4:42.

## Исходные данные

- Whisper turbo — [замеры всех записей](../docker-cpu/full-turbo-q8-8cpu-14g/cases.jsonl), [длинная запись](../docker-cpu/full-turbo-q8-8cpu-14g/long.jsonl), [конфигурация](../docker-cpu/full-turbo-q8-8cpu-14g/run.json).
- GigaAM-v4 RNNT `e2e` — [замеры всех записей](full-gigaam-v4-rnnt-q8-8cpu-14g/cases.jsonl), [длинная запись](full-gigaam-v4-rnnt-q8-8cpu-14g/long.jsonl), [конфигурация](full-gigaam-v4-rnnt-q8-8cpu-14g/run.json).
- GigaAM-v4 RNNT `raw` — [замеры всех записей](full-gigaam-v4-rnnt-raw-q8-8cpu-14g/cases.jsonl), [длинная запись](full-gigaam-v4-rnnt-raw-q8-8cpu-14g/long.jsonl), [конфигурация](full-gigaam-v4-rnnt-raw-q8-8cpu-14g/run.json).
- [Машиночитаемые метрики](metrics.json).
- [Версии кода, образы и контрольные суммы весов](environment.txt).
