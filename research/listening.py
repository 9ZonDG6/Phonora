"""Export randomized PCM16 listening copies, scoresheet and a separate key."""

import argparse
import csv
import json
from pathlib import Path
import random
import secrets

import numpy as np
from scipy.io import wavfile


RUBRIC = """# Слепое прослушивание Phonora E0

Установите комфортную громкость и сохраните её для всей серии. Слушайте файлы A и B в порядке строк. Можно повторять фрагменты. Используйте `scores.csv` для отметок.

Оцените A и B по отдельности от 1 до 5 по естественности, точности произношения, интонации и паузам, отсутствию артефактов и стабильности голоса. Оценка 5 соответствует наилучшему результату. Если признак не применим или его трудно оценить, оставьте поле пустым и поясните. Запишите, что именно услышали, например перенос ударения, смазанную согласную, обрыв, отличие тембра или изменение соседнего звука. В паре допускаются одинаковые оценки и отсутствие предпочтения.

Прислушайтесь к указанным звукам в изоляции и в контексте. В заметке укажите услышанный звук и уверенность. Для фраз с изменённой просодией опишите, какая характеристика изменилась и сохранился ли голос. Запишите устройство прослушивания, опыт работы с МФА и языки, которые можете уверенно оценить.

Заполните оценки до просмотра ключа. Если пакет передаётся слушателю, передайте эту папку целиком. Ключ лежит на уровень выше.

Копии WAV имеют формат PCM16. Темп и частота дискретизации сохранены. В межмодельных парах уровень согласован по RMS всей записи. В парах с изменением параметра сохранены относительные уровни. Коэффициенты указаны в ключе.
"""


def pair_candidates(toucan, kokoro, corpus):
    shared = {"ru-neutral", "ru-question", "ru-exclamation", "ru-homographs", "ru-ipa-narrow"}
    for case in corpus["cases"]:
        name = case["id"]
        if name in shared or "ipa_role" in case:
            yield (toucan / name, kokoro / name, case["expected"])

    case = "ru-ipa-narrow"
    for model in (toucan, kokoro):
        for kind in ("duration", "pitch", "energy"):
            yield (model / f"{case}--baseline", model / f"{case}--{kind}-1.2", "Мама мыла раму.")
        yield (model / "ru-ipa-stress-first", model / "ru-ipa-stress-second", "Два варианта произношения слова «мука».")
    for kind in ("duration", "pitch", "energy"):
        yield (toucan / f"{case}--local-baseline", toucan / f"{case}--local-{kind}", "Мама мыла раму.")


def create(toucan, kokoro, output, seed):
    corpus = json.loads(Path(__file__).with_name("corpus.json").read_text(encoding="utf-8"))
    pairs, skipped = [], []
    for a, b, text in pair_candidates(toucan, kokoro, corpus):
        paths = [Path(f"{path}.wav") for path in (a, b)]
        if all(path.is_file() for path in paths):
            pairs.append((paths, text))
        else:
            skipped.append([str(path) for path in paths])
    if not pairs:
        raise ValueError("В двух прогонах нет доступных пар WAV")

    rng = random.Random(seed)
    rng.shuffle(pairs)
    directory = output / "listener"
    directory.mkdir(parents=True, exist_ok=False)
    key = {"schema_version": 1, "seed": seed, "pairs": {}, "skipped_missing_audio": skipped}
    rows = []
    for index, (paths, description) in enumerate(pairs, 1):
        rng.shuffle(paths)
        raw = [wavfile.read(path) for path in paths]
        cross_model = paths[0].parent != paths[1].parent
        gains = [1.0, 1.0]
        if cross_model:
            levels = [float(np.sqrt(np.mean(wave.astype(np.float64)**2))) for _, wave in raw]
            if all(levels):
                gains = [10**(-23 / 20) / level for level in levels]
        peak = max(float(np.max(np.abs(wave))) * gain for (_, wave), gain in zip(raw, gains))
        headroom = 0.999 / peak if peak > 1.0 else 1.0
        pair = f"P{index:02}"
        key["pairs"][pair] = {"cross_model_rms_match": cross_model, "common_headroom": headroom, "sources": {}}
        for letter, path, (rate, wave), gain in zip("AB", paths, raw, gains):
            name = f"{pair}-{letter}.wav"
            gain *= headroom
            wavfile.write(directory / name, rate, np.rint(wave * gain * 32767).astype(np.int16))
            key["pairs"][pair]["sources"][letter] = {"wav": str(path), "gain": gain}
            rows.append([pair, letter, name, description, "", "", "", "", "", ""])
    (output / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (directory / "README.md").write_text(RUBRIC, encoding="utf-8")
    with (directory / "scores.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(["Пара", "Вариант", "Файл", "Ожидаемое произношение",
                         "Естественность", "Произношение", "Интонация и паузы", "Отсутствие артефактов",
                         "Стабильность голоса", "Наблюдения и предпочтение"])
        writer.writerows(rows)
    print(f"Сохранено пар: {len(pairs)}. Пропущено без WAV: {len(skipped)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Подготовка слепых пар для прослушивания.")
    parser.add_argument("--toucan", type=Path, required=True)
    parser.add_argument("--kokoro", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    create(args.toucan, args.kokoro, args.output, args.seed if args.seed is not None else secrets.randbits(64))
