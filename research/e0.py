"""Run single E0 probes or the versioned suite on an explicitly selected engine/device."""

from time import perf_counter

PROCESS_START = perf_counter()

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import distributions
import json
import logging
from pathlib import Path
import platform
import re
import subprocess
import sys
import warnings

import numpy as np
import psutil
from scipy.io import wavfile
import torch

from research.acoustics import measure
from research.assets import DEFAULT_ASSETS, sha256
from research.engines import Control, Kokoro, Toucan


CORPUS = Path(__file__).with_name("corpus.json")
RATE = 24000
SCHEMA_VERSION = 1


class LogCollector(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = set()

    def emit(self, record):
        self.messages.add(record.getMessage())


def write_json(path, data):
    temporary = path.with_suffix(".json.part")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def environment(device, threads):
    data = {
        "os": platform.platform(), "cpu": platform.processor(), "python": platform.python_version(),
        "ram_total_bytes": psutil.virtual_memory().total, "threads": threads,
        "device": str(device), "dtype": "float32", "torch_cuda_runtime": torch.version.cuda,
        "packages": {dist.metadata["Name"]: dist.version for dist in distributions()},
    }
    try:
        response = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,memory.free", "--format=csv"],
                                  text=True, capture_output=True, timeout=5, check=True)
        data["nvidia_smi_at_start"] = response.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        data["nvidia_smi_at_start"] = None
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA недоступна на выбранном устройстве")
        data.update(gpu=torch.cuda.get_device_name(device), compute_capability=torch.cuda.get_device_capability(device),
                    torch_cuda_arches=torch.cuda.get_arch_list(),
                    bf16_native=torch.cuda.is_bf16_supported(including_emulation=False))
    return data


def resources(device):
    memory = psutil.Process().memory_info()
    return {
        "process_rss_bytes": memory.rss,
        "process_peak_working_set_bytes": getattr(memory, "peak_wset", None),
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
    }


def plan(args, corpus):
    if args.command == "single":
        text = args.input if args.input is not None else args.input_file.read_text(encoding="utf-8-sig")
        control = Control(args.control or "natural", args.factor, args.span)
        return [({"id": "single", "mode": args.mode, "input": text}, "single", control, args.seed)]

    jobs = []
    for case in corpus["cases"]:
        if args.case and case["id"] not in args.case:
            continue
        is_long = case.get("split_sentences", False)
        is_probe = case.get("control_probe", False)
        if args.group == "smoke" and case["id"] not in {"ru-neutral", "ru-ipa-narrow"}:
            continue
        if (args.group == "short" and is_long) or (args.group == "long" and not is_long):
            continue
        if args.group == "controls" and not is_probe:
            continue
        name = case["id"]
        jobs.append((case, name, Control(), args.seed))
        if is_probe and args.group in {"all", "controls"}:
            jobs.extend([
                (case, f"{name}--repeat", Control(), args.seed),
                (case, f"{name}--different-seed", Control(), args.seed + 1),
                (case, f"{name}--baseline", Control("baseline"), args.seed),
            ])
            span = tuple(case["local_span"]) if args.engine == "toucan" and "local_span" in case else None
            if span is not None:
                jobs.append((case, f"{name}--local-baseline", Control("baseline", span=span), args.seed))
            for kind in ("duration", "pitch", "energy"):
                for factor in (0.8, 1.2):
                    jobs.append((case, f"{name}--{kind}-{factor}", Control(kind, factor), args.seed))
                if span is not None:
                    jobs.append((case, f"{name}--local-{kind}", Control(kind, 1.2, span), args.seed))
    if not jobs:
        raise ValueError("По фильтру не найдено примеров")
    return jobs


def run_case(engine, case, name, control, seed, device, destination, run):
    start = perf_counter()
    source = case["input"]
    segments = re.split(r"(?<=[.!?…])\s+", source) if case.get("split_sentences") else [source]
    record = {
        "schema_version": SCHEMA_VERSION, "artifact": name, "case": case, "seed": seed,
        "control": asdict(control), "run_metadata": "run.json", "engine": run["engine"],
        "model": run["model"], "device": str(device), "dtype": "float32",
        "waveform_alignment": None, "segments": [], "status": "error",
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    stage = "prepare"
    log = LogCollector()
    logging.getLogger().addHandler(log)
    captured = []
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            prepared = [engine.prepare(segment, case["mode"]) for segment in segments]
            prep_seconds = perf_counter() - start
            waves = []
            stage = "inference"
            inference_start = perf_counter()
            for segment, (model_input, encoding) in zip(segments, prepared):
                wave, internal = engine.synthesize(model_input, encoding, control, seed)
                waves.append(wave)
                record["segments"].append({"source": segment, "encoding": encoding, "internal": internal,
                                           "samples": len(wave)})
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            audio = np.concatenate(waves).astype(np.float32, copy=False)
            inference_seconds = perf_counter() - inference_start
            stage = "measure_and_write"
            analysis_start = perf_counter()
            metrics = measure(audio, RATE, internal if len(waves) == 1 else {})
            analysis_seconds = perf_counter() - analysis_start
            wav_path = destination / (name + ".wav")
            staging = wav_path.with_suffix(".wav.part")
            wavfile.write(staging, RATE, audio)
            staging.replace(wav_path)
            record.update(status="ok", wav=wav_path.name, wav_sha256=sha256(wav_path), metrics=metrics,
                          timings={"prepare_seconds": prep_seconds, "inference_seconds": inference_seconds,
                                   "analysis_seconds": analysis_seconds, "case_seconds": perf_counter() - start,
                                   "rtf": inference_seconds / metrics["duration_seconds"]})
    except (ValueError, KeyError) as error:
        record.update(status="rejected" if stage == "prepare" else "error", error=str(error), stage=stage)
    except Exception as error:
        record.update(error=f"{type(error).__name__}: {error}", stage=stage)
        if isinstance(error, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
    finally:
        logging.getLogger().removeHandler(log)
    record["warnings"] = sorted(log.messages | {str(item.message) for item in captured})
    record["resources"] = resources(device)
    write_json(destination / (name + ".json"), record)
    outcome = f"RTF {record['timings']['rtf']:.3f}" if record["status"] == "ok" else record["error"]
    print(f"{name} — {outcome}", flush=True)
    return record["status"]


def span_value(text):
    match = re.fullmatch(r"(\d+):(\d+)", text)
    if not match or int(match[1]) >= int(match[2]):
        raise argparse.ArgumentTypeError("Ожидается диапазон начало:конец, нумерация с нуля")
    return int(match[1]), int(match[2])


def main():
    flags = argparse.ArgumentParser(add_help=False)
    flags.add_argument("--engine", choices=["toucan", "kokoro"], required=True)
    flags.add_argument("--device", choices=["cuda:0", "cpu"], required=True)
    flags.add_argument("--output", type=Path, required=True)
    flags.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    flags.add_argument("--seed", type=int, default=42)
    flags.add_argument("--threads", type=int, default=4)
    parser = argparse.ArgumentParser(description="Фонетические и акустические эксперименты Phonora E0.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    suite = subcommands.add_parser("suite", parents=[flags], help="Запуск по зафиксированному корпусу")
    suite.add_argument("--group", choices=["smoke", "short", "controls", "long", "all"], default="all")
    suite.add_argument("--case", action="append", help="Фильтр по идентификатору, допускается несколько")
    single = subcommands.add_parser("single", parents=[flags], help="Один ввод и один параметр")
    single.add_argument("--mode", choices=["ipa", "text"], required=True)
    input_group = single.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input")
    input_group.add_argument("--input-file", type=Path)
    single.add_argument("--control", choices=["duration", "pitch", "energy"])
    single.add_argument("--factor", type=float, default=1.0)
    single.add_argument("--span", type=span_value)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**63 - 1 or args.threads < 1:
        parser.error("Требуются неотрицательный seed и хотя бы один поток")
    if args.command == "single":
        if not 0.5 <= args.factor <= 1.5 or (args.factor != 1.0 and not args.control):
            parser.error("Для коэффициента 0.5–1.5 требуется --control")
        if args.span is not None and (not args.control or args.engine != "toucan" or args.mode != "ipa"):
            parser.error("Диапазон доступен только для параметра в ручной МФА Toucan")

    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    jobs = plan(args, corpus)
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    run = {"schema_version": SCHEMA_VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
           "arguments": sys.argv[1:], "engine": args.engine, "corpus_version": corpus["version"],
           "corpus_sha256": sha256(CORPUS), "adapter_sha256": {
               module: sha256(CORPUS.with_name(module)) for module in ("e0.py", "engines.py", "ipa.py", "acoustics.py")},
           "rate": RATE, "wave_format": "mono IEEE float32, no level or tempo processing"}
    try:
        run["environment"] = environment(device, args.threads)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            engine_class = Toucan if args.engine == "toucan" else Kokoro
            engine = engine_class(args.assets.resolve(), device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        run.update(model=engine.metadata, cold_model_load_seconds=perf_counter() - start,
                   cold_start_to_ready_seconds=perf_counter() - PROCESS_START,
                   load_resources=resources(device), load_warnings=sorted({str(item.message) for item in captured}))
    except Exception as error:
        run.update(status="load_error", error=f"{type(error).__name__}: {error}")
        write_json(destination / "run.json", run)
        raise

    write_json(destination / "run.json", run)
    outcomes = {}
    for case, name, control, seed in jobs:
        outcomes[name] = run_case(engine, case, name, control, seed, device, destination, run)
    run.update(outcomes=outcomes, process_elapsed_seconds=perf_counter() - PROCESS_START,
               final_resources=resources(device))
    write_json(destination / "run.json", run)
    return int("error" in outcomes.values() or "ok" not in outcomes.values()
               or args.command == "single" and "rejected" in outcomes.values())


if __name__ == "__main__":
    raise SystemExit(main())
