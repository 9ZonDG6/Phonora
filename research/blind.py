"""Build and serve the local E0 listening pack."""

import argparse
from functools import partial
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from secrets import SystemRandom
from threading import Lock
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ROUND = RESULTS / "listening-round"
CORPUS = ROOT / "listening-corpus.json"
DIMENSIONS = ("naturalness", "pronunciation", "intonation", "cleanliness", "voice")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def build(output, sources):
    import numpy as np
    from scipy.io import wavfile
    import soundfile as sf

    cases = read(CORPUS)["cases"]
    if len({s.name for s in sources}) != len(sources):
        raise ValueError("Повторный источник в одном сравнении")
    if any((output / name).exists() for name in ("scores.json", "key.json")):
        raise FileExistsError("Для новой жеребьёвки нужен отдельный каталог без оценок и ключа")
    public = output / "public"
    public.mkdir(parents=True, exist_ok=False)
    index = []
    key = {}
    failures = []
    rng = SystemRandom()
    for case in cases:
        clips = []
        for directory in sources:
            previous = directory.name in {"toucan-cuda", "kokoro-cuda"}
            stem = case.get("reuse_segment_from", case["id"]) if previous else case["id"]
            metadata = directory / f"{stem}.json"
            if not metadata.is_file():
                failures.append([case["id"], directory.name, "нет прогона для входа"])
                continue
            data = read(metadata)
            if data["status"] != "ok":
                failures.append([case["id"], directory.name, data.get("error", data["status"])])
                continue
            source = directory / data["wav"]
            with source.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if checksum != data["wav_sha256"]:
                raise ValueError(f"Контрольная сумма WAV не совпадает с JSON: {source}")
            audio, rate = sf.read(source, dtype="float32")
            span = None
            if previous and "reuse_segment_from" in case:
                start = 0
                for segment in data["segments"]:
                    stop = start + segment["samples"]
                    if segment["source"] == case["input"]:
                        span = [start, stop]
                        break
                    start = stop
                if span is None:
                    raise ValueError(f"Не найдено точное предложение в {metadata}")
                audio = audio[slice(*span)]
            elif (data["case"]["input"], data["case"]["mode"]) != (case["input"], case["mode"]):
                raise ValueError(f"Вход не совпадает с корпусом: {metadata}")
            if audio.dtype.kind != "f" or not audio.size or not np.isfinite(audio).all():
                raise ValueError(f"Ожидался непустой float WAV с конечными значениями: {source}")
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
            rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
            if rms == 0:
                raise ValueError(f"Пустой сигнал: {source}")
            clips.append((directory.name, source, span, rate, audio, 10 ** (-23 / 20) / rms, checksum))
        if len(clips) < 2:
            continue
        rng.shuffle(clips)
        peak = max(float(np.max(np.abs(wave))) * gain for _, _, _, _, wave, gain, _ in clips)
        headroom = min(1.0, 0.999 / peak)
        variants = []
        for n, (model, path, span, rate, audio, gain, checksum) in enumerate(clips, 1):
            label = chr(64 + n)
            clip = f"{case['id']}-{label}"
            gain *= headroom
            wavfile.write(public / f"{clip}.wav", rate, np.rint(audio * gain * 32767).astype(np.int16))
            key[clip] = {"engine": model, "wav": path.as_posix(), "wav_sha256": checksum,
                         "sample_slice": span, "gain": gain}
            variants.append({"label": label, "id": clip})
        index.append({"title": case["title"], "input": case["input"], "variants": variants})
    if not index:
        raise ValueError("Для сравнения нужно хотя бы два WAV на одном входе")
    write(public / "index.json", index)
    write(output / "key.json", {"mapping": key, "omissions": failures})


class Listener(SimpleHTTPRequestHandler):
    lock = Lock()

    def __init__(self, *args, pack, **kwargs):
        self.pack = pack
        self.scores = pack / "scores.json"
        super().__init__(*args, directory=str(pack / "public"), **kwargs)

    def end_headers(self):
        # A previous pack served on the same port may reuse the same clip names.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def reply(self, body, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self.reply((ROOT / "blind.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/scores.json":
            with self.lock:
                payload = self.scores.read_bytes() if self.scores.exists() else b"{}"
            self.reply(payload, "application/json; charset=utf-8")
        elif path == "/index.json":
            self.reply((self.pack / "public/index.json").read_bytes(), "application/json; charset=utf-8")
        elif re.fullmatch(r"/[a-z0-9-]+-[A-Z]\.wav", path):
            super().do_GET()
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/score" or self.headers.get_content_type() != "application/json":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16000:
                raise ValueError
            item = json.loads(self.rfile.read(size))
            allowed = {v["id"] for c in read(self.pack / "public/index.json") for v in c["variants"]}
            clip = item["id"]
            comment = item["comment"]
            ratings = item["ratings"]
            if (clip not in allowed or not isinstance(comment, str) or len(comment) > 2500
                    or not isinstance(ratings, dict) or set(ratings) != set(DIMENSIONS)
                    or any(v is not None and (type(v) is not int or not 1 <= v <= 5) for v in ratings.values())):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            self.send_error(400)
            return
        with self.lock:
            scores = read(self.scores) if self.scores.exists() else {}
            scores[clip] = {"ratings": ratings, "comment": comment}
            write(self.scores, scores)
        self.reply(b"{}", "application/json")


def main():
    parser = argparse.ArgumentParser(description="Локальное слепое сравнение Phonora")
    subcommands = parser.add_subparsers(dest="command", required=True)
    make = subcommands.add_parser("build")
    make.add_argument("--output", type=Path, default=ROUND / "blind")
    make.add_argument("--source", type=Path, action="append", required=True)
    serve = subcommands.add_parser("serve")
    serve.add_argument("--pack", type=Path, default=ROUND / "blind")
    serve.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.command == "build":
        build(args.output, args.source)
    else:
        read(args.pack / "public/index.json")
        with ThreadingHTTPServer(("127.0.0.1", args.port), partial(Listener, pack=args.pack)) as server:
            print(f"http://127.0.0.1:{server.server_port}", flush=True)
            server.serve_forever()


if __name__ == "__main__":
    main()
