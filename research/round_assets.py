"""Fetch pinned round-two checkpoints, resuming large files by HTTP range."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

from huggingface_hub import hf_hub_download
import requests

from research.assets import DEFAULT_ASSETS, sha256

ASSETS = DEFAULT_ASSETS / "listening-weights"
REVISIONS = {
    "qwen": ("Qwen/Qwen3-TTS-12Hz-0.6B-Base", "5d83992436eae1d760afd27aff78a71d676296fc"),
    "voxtream": ("herimor/voxtream3", "80b7ba4b2f63a97942408ba07ededdefe1b30f6b"),
    "espeech": ("ESpeech/ESpeech-TTS-1_RL-V2", "f582b6e5897fe8a5835059405a8439d13bdf7684"),
    "vocos": ("charactr/vocos-mel-24khz", "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21"),
}
PART_BYTES = 16 * 1024 * 1024


def get_range(url, path, start, stop):
    if path.exists() and path.stat().st_size == stop - start + 1:
        return
    temp = path.with_suffix(".part")
    for attempt in range(3):
        try:
            with requests.get(url, params={"download": "true", "range_start": start, "attempt": attempt},
                              headers={"Range": f"bytes={start}-{stop}"}, stream=True, timeout=(15, 50)) as response:
                response.raise_for_status()
                if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{stop}/"):
                    raise ValueError(f"Сервер не подтвердил диапазон {start}-{stop}")
                with temp.open("wb") as out:
                    for data in response.iter_content(chunk_size=1024 * 1024):
                        out.write(data)
            if temp.stat().st_size != stop - start + 1:
                raise ValueError("Неполный диапазон")
            temp.replace(path)
            return
        except (requests.RequestException, OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def fetch(repo, revision, path, workers):
    response = requests.get(f"https://huggingface.co/api/models/{repo}/tree/{revision}",
                            params={"recursive": "true"}, timeout=30)
    response.raise_for_status()
    directory = ASSETS / repo.replace("/", "--") / revision
    directory.mkdir(parents=True, exist_ok=True)
    table = {file["path"]: file for file in response.json() if file["type"] == "file"}
    selected = path or {
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base": [p for p in table if p.endswith((".json", ".safetensors", ".model", ".txt"))],
        "herimor/voxtream3": ["model.safetensors", "config.json", "phoneme_vocab.json"],
        "ESpeech/ESpeech-TTS-1_RL-V2": ["espeech_tts_rlv2.pt", "vocab.txt"],
        "charactr/vocos-mel-24khz": ["config.yaml", "pytorch_model.bin"],
    }[repo]
    for name in selected:
        item = table[name]
        destination = directory / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if item["size"] <= PART_BYTES:
            hf_hub_download(repo, name, revision=revision, local_dir=directory)
            continue
        digest = item["lfs"]["oid"]
        if destination.is_file() and sha256(destination) == digest:
            continue
        parts_dir = destination.with_name(destination.name + ".ranges")
        parts_dir.mkdir(exist_ok=True)
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        ranges = [(parts_dir / str(start), start, min(start + PART_BYTES, item["size"]) - 1)
                  for start in range(0, item["size"], PART_BYTES)]
        temporary = destination.with_suffix(".assembling")
        already_assembled = temporary.is_file() and temporary.stat().st_size == item["size"]
        if not (already_assembled and sha256(temporary) == digest):
            print(f"{repo}/{name} — {len(ranges)} диапазонов", flush=True)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for index, _ in enumerate(pool.map(lambda part: get_range(url, *part), ranges), 1):
                    if index % 20 == 0:
                        print(f"{name} — {index}/{len(ranges)}", flush=True)
            checksum = hashlib.sha256()
            with temporary.open("wb") as output:
                for part, _, _ in ranges:
                    data = part.read_bytes()
                    output.write(data)
                    checksum.update(data)
            if checksum.hexdigest() != digest:
                raise ValueError(f"SHA-256 не совпадает: {name}")
        temporary.replace(destination)
        for part, _, _ in ranges:
            part.unlink(missing_ok=True)
        parts_dir.rmdir()
    (directory / "files.json").write_text(json.dumps({name: table[name] for name in selected}, indent=2), encoding="utf-8")
    print(directory, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Загрузка весов второго раунда E0")
    parser.add_argument("engine", choices=[*REVISIONS, "custom"])
    parser.add_argument("--repo")
    parser.add_argument("--revision")
    parser.add_argument("--path", action="append")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    repo, rev = REVISIONS.get(args.engine, (args.repo, args.revision))
    if not repo or not rev or args.engine == "custom" and not args.path:
        parser.error("Для custom укажите репозиторий, ревизию и имена файлов")
    fetch(repo, rev, args.path, args.workers)
