# Модели и совместимость · E0

Проверка источников от 11 декабря 2026 года. Таблицы ниже описывают опубликованные веса и свойства зафиксированных ревизий. Результаты запусков Phonora и прослушивания относятся к [BENCHMARKS.md](BENCHMARKS.md).

## Второй раунд E0 · 13 декабря 2026 года

Первый проход по документации сохранён ниже и в [сравнении технологий](MODEL-COMPARISON.md). Для решения о следующем эксперименте используйте [фактические прогоны и условия прослушивания](LISTENING-ROUND.md). Качество русской речи, L3 и L4 остаются без слушательской оценки.

| Поставка | Вход и роль | Лицензия и источник |
|---|---|---|
| VoXtream3 0.3.0, веса `80b7ba4` | Русский текст, ручной обход G2P. Для двух проб L1 и L2 проверены на уровне входных рядов модели. Ударение привязано к гласному. Составные элементы и дополнительные диакритики адаптер отклоняет. | [Код MIT](https://github.com/herimor/voxtream), [веса CC BY-NC 4.0](https://huggingface.co/herimor/voxtream3) |
| Qwen3-TTS 0.6B Base, `5d83992` | Контроль естественности русского текста, кодек на CPU. Прямой вход МФА в стенде отсутствует. | [Apache-2.0](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) |
| ESpeech-TTS-1 RL-V2, `f582b6e` | Текст с RUAccent, контроль естественности. Прямой вход МФА в стенде отсутствует. | [Веса Apache-2.0](https://huggingface.co/ESpeech/ESpeech-TTS-1_RL-V2), [F5-TTS MIT](https://github.com/SWivid/F5-TTS) |
| MOSS-TTS Local v1.5, GGUF `9bfc4d5` | Текст, экспериментальный ввод /…/. Токенизация строки сама по себе подтверждает только часть L2. | [Модель](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5), [конверсия](https://huggingface.co/ilintar/moss-tts-local-gguf) и [openmoss 0.3.0](https://github.com/pwilkin/openmoss) под Apache-2.0 |
| VoxCPM2, GGUF `169f64d` | Контроль естественности текста. Сторонний рантайм VoxGen для Vulkan. | [Веса](https://huggingface.co/openbmb/VoxCPM2) и [конверсия](https://huggingface.co/DennisHuang648/VoxCPM2-GGUF) под Apache-2.0. В [Cargo.toml](https://github.com/NullMagic2/VoxGen/blob/release_0.7.67/Cargo.toml) указаны MIT или Apache-2.0 и версия 0.7.55. [Релиз](https://github.com/NullMagic2/VoxGen/releases/tag/release_0.7.67) и запущенный сервер указывают 0.7.67. SHA-256 исполняемого файла сохранён в run.json. |

## IMS Toucan · основной кандидат для экспериментов с просодией

| Компонент | Зафиксированная версия | Источник |
|---|---|---|
| Код IMS Toucan | `DigitalPhonetics/IMS-Toucan`, ветка `MassiveScaleToucan`, коммит `3cc2094d9c7123336eda7e299ac0bc90319ca9ff`, Apache-2.0 | [Коммит](https://github.com/DigitalPhonetics/IMS-Toucan/commit/3cc2094d9c7123336eda7e299ac0bc90319ca9ff), [лицензия](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/LICENSE) |
| Веса ToucanTTS и HiFiGAN | `Flux9665/ToucanTTS`, ревизия `e0afe0ef703d2178dd7dc74ec298693ddb10e720`, Apache-2.0 по карточке модели | [Карточка](https://huggingface.co/Flux9665/ToucanTTS), [дерево ревизии](https://huggingface.co/Flux9665/ToucanTTS/tree/e0afe0ef703d2178dd7dc74ec298693ddb10e720) |

Для синтеза со `default_emb` из акустического чекпойнта нужны `ToucanTTS.pt` и `Vocoder.pt`. Акустическая модель и вокодер доступны по отдельности. Штатный `ToucanTTSInterface` при инициализации дополнительно загружает SpeechBrain ECAPA для извлечения голоса из референса. Инференс через `Modules.ToucanTTS.InferenceToucanTTS.ToucanTTS` и `Modules.Vocoder.HiFiGAN_Generator.HiFiGAN` позволяет использовать `default_emb` без загрузки ECAPA. [Инициализация интерфейса](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/InferenceInterfaces/ToucanTTSInterface.py#L26-L84)

### Ввод МФА

`ToucanTTSInterface.forward(input_is_phones=True)` передаёт последовательность в `ArticulatoryCombinedTextFrontend.string_to_tensor`. Код строит векторы артикуляционных признаков, а часть модификаторов меняет признаки соседнего звука. В режиме текста `rus` выбирает русский фонемизатор eSpeak NG. Разметка ручной последовательности должна учитывать служебную тишину `~` и конец `#`. Прямой вход оставляет добавление этих признаков вызывающему коду, а текстовый путь добавляет их в конфигурации по умолчанию. [Фонемизатор](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/Preprocessing/TextFrontend.py#L103-L106), [прямой вход](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/Preprocessing/TextFrontend.py#L654-L783), [служебные признаки](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/Preprocessing/TextFrontend.py#L1015-L1027)

В штатном прямом входе `ɚ` и `ᵻ` заменяются на `ə` и `ɨ` даже при `handle_missing=False`. По умолчанию неизвестный символ печатается в консоль и может пропасть из последовательности. Прямой путь распознаёт `ˈ`, `ː`, `ʰ`, `◌̃` и представляет палатализацию через внутреннее обозначение `◌̧`. Для пользовательского `ʲ` требуется явное сопоставление признака в адаптере. В текстовом пути сам upstream заменяет `ʲ` на отдельное `j`. Код не объединяет `t͡s` в один элемент. Таблица артикуляционных признаков включает отдельные щёлкающие согласные `ʘ`, `ǃ`, `ǂ`, `ǁ`, пригодность их озвучивания следует проверять на аудио. [Прямой вход и обработка модификаторов](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/Preprocessing/TextFrontend.py#L654-L783), [нормализация из текста](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/Preprocessing/TextFrontend.py#L915-L942), [таблица признаков](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/Preprocessing/articulatory_features.py)

### Акустическое управление

| Параметр | Что делает код | Источник |
|---|---|---|
| Длительность и паузы | `duration_scaling_factor` меняет длительности всей последовательности, `pause_duration_scaling_factor` дополнительно масштабирует тишину. `durations` задаёт целые кадры по элементам. Номинальный кадр согласуется с шагом обучения `256 / 16000` и апсемплингом вокодера `384 / 24000`, то есть 16 мс. Длительности округляются, а граница слов принудительно получает ноль. | [Акустическая модель](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/Modules/ToucanTTS/InferenceToucanTTS.py#L249-L271), [шаг признаков](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/Modules/ToucanTTS/PitchCalculator.py#L19-L29), [вокодер](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/Modules/Vocoder/HiFiGAN_Generator.py#L15-L24) |
| F0 | `pitch_variance_scale` изменяет разброс вокруг среднего ненулевых значений. `pitch` задаёт значения по элементам в пространстве модели. Подготовка данных усредняет F0 по длительности элементов и делит на среднее ненулевых значений. Физический F0 в Гц проверяется отдельно по WAV. | [Инференс и масштабирование](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/Modules/ToucanTTS/InferenceToucanTTS.py#L219-L246), [подготовка F0](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/Modules/ToucanTTS/PitchCalculator.py#L43-L60), [подготовка обучающей выборки](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/Modules/ToucanTTS/TTSDataset.py#L115-L149) |
| Энергия | `energy_variance_scale` изменяет разброс нормированной спектральной энергии, `energy` задаёт её значения по элементам. `loudness_in_db` штатного интерфейса нормализует громкость после вокодера. Для оценки нативной энергии следует брать исходный выход вокодера. | [Энергия при обучении](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/Modules/ToucanTTS/EnergyCalculator.py#L37-L73), [нормализация волны](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/InferenceInterfaces/ToucanTTSInterface.py#L165-L190) |

Предсказание энергии зависит от кривой F0, а предсказание длительностей зависит от обеих кривых. Для оценки одного параметра можно подавать базовые значения остальных. Акустический код принудительно обрабатывает значения на границах даже при явных переопределениях, поэтому при сравнении следует записывать фактически применённые тензоры. Вызов `phone2mel(..., return_duration_pitch_energy=True)` возвращает все три тензора. `return_everything=True` у штатного `ToucanTTSInterface` возвращает звук, акустические признаки, длительности и F0. [Связь параметров](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/Modules/ToucanTTS/InferenceToucanTTS.py#L221-L265), [низкоуровневый результат](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/Modules/ToucanTTS/InferenceToucanTTS.py#L327-L355), [возврат интерфейса](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/InferenceInterfaces/ToucanTTSInterface.py#L239-L243)

## Kokoro RU v2 · русскоязычный кандидат для сравнения

| Компонент | Зафиксированная версия | Источник |
|---|---|---|
| Русская адаптация | `zaakirio/kokoro-ru`, ревизия `d649c57b239b18c4c384378127cbf01dba039bc1`. `kokoro-ru-v2-base.pth` обслуживает Sveta и Masha, отдельный `kokoro-ru-v2-dima.pth` обслуживает Dima. | [Карточка](https://huggingface.co/zaakirio/kokoro-ru/blob/d649c57b239b18c4c384378127cbf01dba039bc1/README.md), [дерево ревизии](https://huggingface.co/zaakirio/kokoro-ru/tree/d649c57b239b18c4c384378127cbf01dba039bc1) |
| PyTorch-инференс | `kokoro==0.9.4`, коммит `1c7bdd971d2e32981f0f2b92d1fe5b0051e21457`, Apache-2.0. Для русских весов передаются локальные пути к `config.json` и `.pth`, стиль Sveta берётся из `voices/sveta.pt`. | [PyPI](https://pypi.org/project/kokoro/0.9.4/), [лицензия](https://github.com/hexgrad/kokoro/blob/1c7bdd971d2e32981f0f2b92d1fe5b0051e21457/LICENSE), [загрузчик](https://github.com/hexgrad/kokoro/blob/1c7bdd971d2e32981f0f2b92d1fe5b0051e21457/kokoro/model.py#L31-L75) |
| ONNX-инференс | `onnx/model.onnx` FP32 или `onnx/model_quantized.onnx` q8, `config.json` и `voices/sveta.bin`. Входы `input_ids`, `style`, `speed` и выход волны 24 кГц. | [ONNX-файлы](https://huggingface.co/zaakirio/kokoro-ru/tree/d649c57b239b18c4c384378127cbf01dba039bc1/onnx), [пример автора](https://huggingface.co/zaakirio/kokoro-ru/blob/d649c57b239b18c4c384378127cbf01dba039bc1/README.md#onnx--nodejs) |

Автор адаптации указывает OpenRAIL для весов и Apache-2.0 для своего кода. Голоса поставляются из корпуса Dialogs с согласием актёров, согласно карточкам модели и корпуса. В дереве выбранной ревизии нет отдельного текста лицензии весов. Автор более ранней ревизии указывает, что ограничения наследуются от корпуса, у которого опубликован собственный текст OpenRAIL. Сведения о происхождении и условиях следует сохранять при использовании и распространении. [Карточка весов](https://huggingface.co/zaakirio/kokoro-ru/blob/d649c57b239b18c4c384378127cbf01dba039bc1/README.md), [пояснение автора о лицензировании](https://huggingface.co/zaakirio/kokoro-ru/blob/6c8a3821eccbaa04250ce840cfbc209d4964bcb6/README.md), [лицензия корпуса Dialogs](https://huggingface.co/datasets/langswap/dialogs-ru-emotional-conversations/blob/main/LICENSE.md)

Для русского текста автор предоставляет `ru_g2p.py` с `RUAccent`, Misaki и отдельными `espeak-data` со словарём, учитывающим знак ударения. При ручном вводе `KModel.forward` принимает строку символов непосредственно, ONNX принимает соответствующие ID с двумя служебными нулями. У `config.json` и `kokoro-config.json` совпали 114 словарных записей и параметры архитектуры. Код `KModel.forward` отфильтровывает неизвестные символы, поэтому проверка входа нужна до вызова. Максимум составляет 510 входных символов при одном вызове, поскольку конфигурация задаёт контекст 512 и модель добавляет два служебных ID. Вектор стиля в примере автора выбирается по длине строки. По этой причине сравнение ручных транскрипций разной длины может одновременно менять фонетику и вектор стиля. [Словарь](https://huggingface.co/zaakirio/kokoro-ru/blob/d649c57b239b18c4c384378127cbf01dba039bc1/config.json), [конфигурация G2P](https://huggingface.co/zaakirio/kokoro-ru/blob/d649c57b239b18c4c384378127cbf01dba039bc1/kokoro-config.json), [русский G2P](https://huggingface.co/zaakirio/kokoro-ru/blob/d649c57b239b18c4c384378127cbf01dba039bc1/ru_g2p.py), [прямой вход KModel](https://github.com/hexgrad/kokoro/blob/1c7bdd971d2e32981f0f2b92d1fe5b0051e21457/kokoro/model.py#L121-L137), [выбор стиля](https://huggingface.co/zaakirio/kokoro-ru/blob/d649c57b239b18c4c384378127cbf01dba039bc1/README.md#usage)

`speed` меняет предсказанные длительности до построения выравнивания. `return_output=True` выдаёт `pred_dur` в PyTorch. Штатный вход для локальных длительностей, F0 и энергии отсутствует. `F0_pred` и `N_pred` вычисляются в предикторе и передаются в декодер. Прототип проверил глобальную модификацию этих сигналов через вход декодера. Для проверки влияния `seed` важен шум декодера, который сам автор отмечает при сопоставлении ONNX и PyTorch. [Код предиктора и синтеза](https://github.com/hexgrad/kokoro/blob/1c7bdd971d2e32981f0f2b92d1fe5b0051e21457/kokoro/model.py#L81-L137), [описание F0 и энергии StyleTTS 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC11759097/), [заметки автора об ONNX](https://huggingface.co/zaakirio/kokoro-ru/blob/d649c57b239b18c4c384378127cbf01dba039bc1/README.md#onnx--nodejs), [измерения](PARAMETERS.md)

Русскоязычный G2P в опыте использует RUAccent 1.6.0 и локальные словари и ONNX-модели с ревизии `b78ae5ea1e62beaf138bed1865cd8c3b0b5ca855`, заявленная лицензия MIT. Эти ресурсы нужны для текста. Ручная МФА проходит напрямую в словарь Kokoro RU. [Код RUAccent](https://github.com/Den4ikAI/ruaccent/tree/v1.6.0), [карточка ресурсов](https://huggingface.co/ruaccent/accentuator/blob/b78ae5ea1e62beaf138bed1865cd8c3b0b5ca855/README.md)

## Доступность файлов

Публичные ссылки на перечисленные файлы вернули HTTP 200 на запрос `HEAD` без аккаунта. Размеры получены из заголовков, SHA-256 — из метаданных LFS. Полную проверку содержимого выполняют по хешу после скачивания. [Метаданные Toucan](https://huggingface.co/api/models/Flux9665/ToucanTTS/tree/e0afe0ef703d2178dd7dc74ec298693ddb10e720), [веса Kokoro RU](https://huggingface.co/api/models/zaakirio/kokoro-ru/tree/d649c57b239b18c4c384378127cbf01dba039bc1), [голоса](https://huggingface.co/api/models/zaakirio/kokoro-ru/tree/d649c57b239b18c4c384378127cbf01dba039bc1/voices), [ONNX](https://huggingface.co/api/models/zaakirio/kokoro-ru/tree/d649c57b239b18c4c384378127cbf01dba039bc1/onnx)

| Файл | Байты | SHA-256 |
|---|---:|---|
| [ToucanTTS.pt](https://huggingface.co/Flux9665/ToucanTTS/resolve/e0afe0ef703d2178dd7dc74ec298693ddb10e720/ToucanTTS.pt) | 200 782 528 | `b36d5d79669ef2b36b1edbf6196132ba95c9e6b03c799d679191e259fe561a59` |
| [Vocoder.pt](https://huggingface.co/Flux9665/ToucanTTS/resolve/e0afe0ef703d2178dd7dc74ec298693ddb10e720/Vocoder.pt) | 124 772 377 | `3f4fa1ea04b2f723cdf4b7fed3ccc73b07fd8dd84723f1e8bc7dee80094ffdbf` |
| [kokoro-ru-v2-base.pth](https://huggingface.co/zaakirio/kokoro-ru/resolve/d649c57b239b18c4c384378127cbf01dba039bc1/kokoro-ru-v2-base.pth) | 327 220 619 | `3bbee5bc05cfa182afc365b9116eaed8355f939c3c0af8aa0e43fdc45343ca15` |
| [voices/sveta.pt](https://huggingface.co/zaakirio/kokoro-ru/resolve/d649c57b239b18c4c384378127cbf01dba039bc1/voices/sveta.pt) | 523 831 | `248c00e98f7ce20c31ff5537b52ea3d3b204a58845d86da73960f30f112f60a7` |
| [voices/sveta.bin](https://huggingface.co/zaakirio/kokoro-ru/resolve/d649c57b239b18c4c384378127cbf01dba039bc1/voices/sveta.bin) | 522 240 | `10df737d434a84a04e9de193ff5e9be8a4bbe4944706a236bb64dab317620508` |
| [onnx/model.onnx](https://huggingface.co/zaakirio/kokoro-ru/resolve/d649c57b239b18c4c384378127cbf01dba039bc1/onnx/model.onnx) | 325 634 452 | `2b784920660089011888fe88f2f48339c01334ad627c91cc0f88d947bc64fcf3` |
| [onnx/model_quantized.onnx](https://huggingface.co/zaakirio/kokoro-ru/resolve/d649c57b239b18c4c384378127cbf01dba039bc1/onnx/model_quantized.onnx) | 138 285 043 | `03ab70fbd197ea249cca965cdda0cf76575c2cee45a30f673e67f42c830c69de` |

## Windows и 6 ГБ VRAM

- NVIDIA указывает 6 ГБ GDDR6 и архитектуру Turing без Tensor Cores для GTX 1660 Super. У Turing `sm_75` нет нативных операций BF16. FP32 — исходный режим для проверки, а FP16 следует оценивать отдельным прогоном. Пик выделенной и зарезервированной VRAM, а также RTF нужен для конкретной сборки и длины реплики. [Спецификации NVIDIA](https://www.nvidia.com/en-us/geforce/graphics-cards/compare/#compare-16-series), [архитектуры CUDA](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#gpu-architecture), [таблица операций](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)
- IMS Toucan описывает CPU-инференс и установку на Windows с рекомендуемым Python 3.10, а его `requirements.txt` указывает PyTorch и torchaudio 2.4.x. PyTorch публикует Windows-колёса 2.4.1 для CPU и CUDA 11.8, 12.1, 12.4. Для русского G2P upstream указывает установщик eSpeak NG и `PHONEMIZER_ESPEAK_LIBRARY`. У Toucan не найден опубликованный замер пика VRAM на GTX 1660 Super. [Инструкции Toucan](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/README.md#L191-L232), [зависимости](https://github.com/DigitalPhonetics/IMS-Toucan/blob/3cc2094d9c7123336eda7e299ac0bc90319ca9ff/requirements.txt), [PyTorch 2.4.1](https://pytorch.org/get-started/previous-versions/#v241), [Phonemizer на Windows](https://bootphon.github.io/phonemizer/install.html#on-windows)
- Автор Kokoro RU приводит RTF 0,102 и пик RAM 2,39 ГБ на CPU ноутбука. В карточке не описан воспроизводимый замер на целевом ПК. Размер загружаемых весов помогает оценить диск, а пик памяти зависит также от среды инференса и длины последовательности. [Карточка Kokoro RU](https://huggingface.co/zaakirio/kokoro-ru/blob/d649c57b239b18c4c384378127cbf01dba039bc1/README.md)

## Уровни поддержки МФА

Матрица относится к целевым элементам корпуса Phonora 1.0.0. L1 означает структурный разбор IPA приложением, L2 — передачу элемента в модель, L3 — корректное произношение в изоляции, L4 — естественное произношение в контексте. Широкая и узкая записи разобраны. Каноническая нормализация, группировка диакритик и обе связки аффрикат проверены. CSV содержит 37 элементов с указанием конкретных успешных JSON. [Полная матрица](../research/results/ipa-matrix.csv) · [корпус](../research/corpus.json) · [тесты](../tests/test_e0.py)

| Элемент | L1 | L2 Toucan | L2 Kokoro RU | L3 обе модели | L4 обе модели |
|---|---|---|---|---|---|
| `a` | Да | Да | Да | Не проверено | Не проверено |
| `ə` | Да | Да | Да | Не проверено | Не проверено |
| `ɐ` | Да | Да | Да | Не применимо в роли редуцированного аллофона | Не проверено |
| `ɨ` | Да | Да | Да | Не проверено | Не проверено |
| `ʊ` | Да | Да | Да | Не проверено | Не проверено |
| `y` | Да | Да | Да | Не проверено | Не проверено |
| `ʁ` | Да | Да | Да | Не проверено | Не проверено |
| `θ` | Да | Да | Да | Не проверено | Не проверено |
| `ã`, включая ввод `ã` | Да | Да | Да | Не проверено | Не проверено |
| `ɛ̃` | Да | Да | Да | Не проверено | Не проверено |
| `aː` | Да | Да | Да | Не проверено | Не проверено |
| `m` | Да | Да | Да | Не проверено | Не проверено |
| `mʲ` | Да | Да, признак палатализации | Да, два ID | Не проверено | Не проверено |
| `p` | Да | Да | Да | Не проверено | Не проверено |
| `pʰ` | Да | Да | Да | Не применимо к переходу к гласному | Не проверено |
| `t͡s` | Да | Нет, связка | Да, явное `t͡s` → `ʦ` | Не проверено | Не проверено |
| `t͜s` | Да | Нет, связка | Да, явное `t͜s` → `ʦ` | Не проверено | Не проверено |
| `t̪` | Да | Да, признак зубной артикуляции | Нет, диакритика | Не проверено | Не проверено |
| `ɬ` | Да | Нет | Нет | Не проверено | Не проверено |
| `ǃ` | Да | Да | Нет | Не проверено | Не проверено |
| `ˈ` | Да | Да, признак следующего элемента | Да, ID | Не применимо к отдельному знаку | Не проверено |
| `ˌ` | Да | Нет | Да, ID | Не применимо к отдельному знаку | Не проверено |

L2 подтверждён проходом инференса для перечисленных элементов. Фонетические признаки Toucan и фактические ID Kokoro RU передаются адаптерами. Для неподдерживаемых сочетаний сохранены JSON с причинами. [Адаптеры](../research/engines.py) · [результаты Toucan](../research/results/toucan-cuda/run.json) · [результаты Kokoro RU](../research/results/kokoro-cuda/run.json)

## Кандидаты, рассмотренные по документации

| Кандидат | Данные источника и роль для E0 |
|---|---|
| Qwen3-TTS | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` поддерживает русский текст и голос по аудиореференсу, веса Apache-2.0. Управление стилем через инструкции документировано у ряда 1.7B, а стандартный API принимает текст. Документированных входов для прямой МФА и числовых контуров на фонему не найдено. Пример 0.6B использует CUDA, BF16 и FlashAttention 2. [Матрица Qwen](https://github.com/QwenLM/Qwen3-TTS#released-models-description-and-download), [карточка 0.6B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base), [код API](https://github.com/QwenLM/Qwen3-TTS/blob/main/qwen_tts/inference/qwen3_tts_model.py) |
| VoxCPM2 | Поддерживает русский текст и стилевые инструкции, веса Apache-2.0. Авторы указывают около 8 ГБ VRAM для VoxCPM2. Более компактные VoxCPM 1.5 и 0.5B заявлены для китайского и английского. В опубликованном API используются текст и референсное аудио. [Карточка модели](https://huggingface.co/openbmb/VoxCPM2), [матрица семейства](https://github.com/OpenBMB/VoxCPM) |
| StyleTTS 2 | В официальных примерах публикуются англоязычные LJSpeech и LibriTTS с условиями раскрытия синтетического происхождения или разрешения на голос. Архитектуру можно изучать для доступа к длительности, F0 и энергии. Публичный русский чекпойнт авторов на странице проекта не указан. [Инференс и условия](https://github.com/yl4579/StyleTTS2#inference), [статья](https://papers.neurips.cc/paper_files/paper/2023/file/3eaad2a0b62b5ed7a2e66c2188bb1449-Paper-Conference.pdf) |
| F5-TTS | Код MIT, официальные веса CC-BY-NC-4.0. Документированный сценарий использует текст и аудиореференс. По официальным примерам прямой МФА-ввод и независимые кривые F0 и энергии не подтверждены. [Репозиторий](https://github.com/SWivid/F5-TTS), [официальные веса](https://huggingface.co/SWivid/F5-TTS) |
| XTTS-v2 | Официальные веса под Coqui Public Model License, среди 17 языков есть русский. Показанный API принимает текст, язык и референс голоса. Прямой ввод МФА и покомпонентные акустические контуры в примерах не предусмотрены. [Карточка и API](https://huggingface.co/coqui/XTTS-v2) |
| Оригинальный Kokoro-82M v1.0 | Семейство, на котором основана адаптация, Apache-2.0, русские голоса в перечне v1.0 отсутствуют. [Карточка модели](https://huggingface.co/hexgrad/Kokoro-82M), [список голосов](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md) |
| VocalTractLab 2.4 | Физический артикуляционный синтез. Есть Windows-сборка и API синтеза из жестовой партитуры. Полезен для отдельного исследования артикуляционного управления. [Поставка 2.4](https://www.vocaltractlab.de/index.php?page=vocaltractlab-download), [C/C++ API](https://github.com/TUD-STKS/VocalTractLabBackend-dev) |
| TensorTract3 | Авторы демонстрируют ресинтез речи из артикуляционных траекторий для английского и немецкого. На официальной странице и в организации опубликованы демонстрационные материалы. Чекпойнт с запуском из МФА не найден. [Демонстрации авторов](https://tensortract3.github.io/), [организация на GitHub](https://github.com/TensorTract3) |

## Результаты Phonora

Обе модели прошли инференс FP32 на GTX 1660 SUPER 6 ГБ. Основной кандидат для проверки качества — Kokoro RU v2 с глобальным управлением длительностью и входами декодера. Toucan сохраняет исследовательскую ценность для локальных кривых. Обоснование и исходные замеры приведены в [BENCHMARKS.md](BENCHMARKS.md).
