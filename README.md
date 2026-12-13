# Phonora

Phonora исследует локальный синтез речи из русского текста и вручную заданной МФА с управлением просодией. Текущий этап E0 включает экспериментальные команды, исходные WAV, численные измерения и материалы для слепого прослушивания. Условия перехода к E1 описаны в [RESEARCH.md](docs/RESEARCH.md), результаты приведены в [BENCHMARKS.md](docs/BENCHMARKS.md).

## Документация

[Концепция](docs/VISION.md) · [Требования MVP](docs/MVP.md) · [Архитектура](docs/ARCHITECTURE.md) · [Спецификация в PDF](docs/Phonora_Specification_v2.pdf)

[Отчёт E0.3](docs/E0.3-RESEARCH.md) описывает фонетическое управление и ближайшие A/B-эксперименты.

## Слепое прослушивание

Второй раунд E0 сравнивает модели на коротком общем корпусе. Реплики, условия сравнения, запуск локальной страницы и результаты прогонов описаны в [LISTENING-ROUND.md](docs/LISTENING-ROUND.md).

В [полной подборке](http://127.0.0.1:8766/) 43 варианта на семи входах. Для запуска с уже собранным набором достаточно одной команды из корня проекта. На новом компьютере сначала [соберите набор из исходных WAV](docs/LISTENING-ROUND.md#как-слушать). Для прослушивания не требуются веса моделей и CUDA.

```powershell
.venv/Scripts/python -m research.blind serve --pack .e0/listening-round-complete --port 8766
```

## Установка на Windows

Проверяемая конфигурация использует Python 3.11.9, uv 0.8.24, Git, PyTorch 2.8.0 с CUDA 12.6 и драйвер NVIDIA. На тестовой GTX 1660 SUPER использовался `float32`. Команды выполняются из корня проекта в PowerShell.

```powershell
$env:PYTHONUTF8 = '1'
$env:UV_CACHE_DIR = Join-Path $PWD.Path '.e0\uv-cache'
$env:HF_HOME = Join-Path $PWD.Path '.e0\hf'
$env:HF_HUB_DISABLE_XET = '1'
uv venv --python 3.11.9 .venv
uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu126 torch==2.8.0 torchaudio==2.8.0
uv pip install --python .venv/Scripts/python.exe -r research/requirements.txt
.venv/Scripts/python -m research.assets toucan
```

Веса загружаются в `.e0`, команда проверяет SHA-256. Списки версий основных зависимостей лежат в `research/requirements*.txt`. Полный список пакетов каждого замера сохраняется в `run.json`. Версии моделей и лицензии указаны в [MODELS.md](docs/MODELS.md).

Для второго кандидата установите дополнительные зависимости. `--with-text` загружает авторские данные eSpeak и зафиксированный набор RUAccent. Для ручной МФА достаточно `research.assets kokoro`.

```powershell
uv pip install --python .venv/Scripts/python.exe -r research/requirements.txt -r research/requirements-kokoro.txt
.venv/Scripts/python -m research.assets kokoro --with-text
```

## Запуск экспериментов

После загрузки ресурсов можно включить офлайн-режим. В каждом примере `--output` указывает на новый каталог. `--device cpu` выбирает CPU явно. Режим `--group smoke` прогоняет одну русскую текстовую фразу и один ручной пример.

```powershell
$env:HF_HUB_OFFLINE = '1'
.venv/Scripts/python -m research.e0 single --engine toucan --device cuda:0 --mode ipa --input '[ˈmamə ˈmɨlə ˈramʊ]' --output research/results/manual
.venv/Scripts/python -m research.e0 single --engine toucan --device cuda:0 --mode ipa --input '[ˈmamə ˈmɨlə ˈramʊ]' --control duration --factor 1.2 --span 5:9 --output research/results/local
.venv/Scripts/python -m research.e0 suite --engine toucan --device cuda:0 --group all --output research/results/repeat-toucan
.venv/Scripts/python -m research.e0 suite --engine kokoro --device cuda:0 --group all --output research/results/repeat-kokoro
```

Для произвольного русского текста укажите `--mode text --input 'Как ваши дела?'`. `--input-file` принимает UTF-8. Скобки `/…/` и `[…]` обозначают широкую и узкую транскрипции. Индексы `--span` отсчитываются с нуля по разобранным элементам, включая разделители, с исключённой правой границей. `5:9` в примере соответствует слову «мыла». Допустимые режимы и подтверждённые эффекты указаны в [PARAMETERS.md](docs/PARAMETERS.md).

Каждый результат получает WAV float32 и JSON, неудачный пример получает JSON со стадией и причиной. `run.json` содержит условия запуска, версии, время загрузки и сводку. Корпус имеет версию в [research/corpus.json](research/corpus.json). Фонетические элементы проверяются до синтеза, поэтому часть корпусных проб заканчивается ожидаемым отказом.

```powershell
.venv/Scripts/python -m research.listening --toucan research/results/toucan-cuda --kokoro research/results/kokoro-cuda --output research/results/repeat-ab
.venv/Scripts/python -m unittest discover -s tests -v
$env:PHONORA_E0_DEVICE = 'cuda:0'
.venv/Scripts/python -m unittest discover -s tests -v
```

`PHONORA_E0_DEVICE` включает интеграционный тест с уже загруженными весами Toucan. Для слепого прослушивания используйте папку `listener` с WAV, шкалой и формой. Соответствие исходникам хранится в соседнем `key.json`.
