"""Short, sequential model probes for the second E0 listening round."""

import argparse
import base64
from contextlib import ExitStack, nullcontext
from fnmatch import fnmatch
from functools import partial
from io import BytesIO
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from unittest.mock import patch

from huggingface_hub import snapshot_download
import numpy as np
from scipy.io import wavfile

from research.acoustics import measure
from research.assets import sha256
from research.blind import CORPUS, ROUND, write
from research.ipa import parse_ipa


def snapshot(repo, items, *, dataset=False):
    from research.round_assets import ASSETS, REVISIONS

    pinned = "4a5ec4e45db13c1f0c27c9b406fbe7f96dcc82e4" if dataset else None
    for known, revision in REVISIONS.values():
        if repo == known:
            pinned = revision
            directory = ASSETS / repo.replace("/", "--") / revision
            manifest = directory / "files.json"
            if manifest.is_file():
                names = json.loads(manifest.read_text(encoding="utf-8"))
                if all(any(fnmatch(name, pattern) for name in names) for pattern in items if "*" not in pattern):
                    return directory
    return Path(snapshot_download(repo, revision=pinned, repo_type="dataset" if dataset else "model",
                                  allow_patterns=items))


def reference():
    repo = "herimor/voxtream3-prompts"
    directory = snapshot(repo, ["ru/female.flac", "metadata.jsonl"], dataset=True)
    entries = [json.loads(row) for row in (directory / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    metadata = next(entry for entry in entries if entry["file_name"] == "ru/female.flac")
    path = directory / metadata["file_name"]
    return path, {**metadata, "repo": repo, "revision": directory.name, "sha256": sha256(path)}


def reference_prefix(prompt, info, samples=68040):
    import soundfile as sf

    audio, rate = sf.read(prompt, dtype="float32", frames=samples)
    path = prompt.with_name("reference-prefix.wav")
    sf.write(path, audio, rate, subtype="PCM_16")
    return path, {**info, "full_transcript": info["text"],
                  "text": "Причиной дебатов стали разногласия.",
                  "prefix_samples": samples, "prefix_end_seconds": samples / rate,
                  "prefix_sha256": sha256(path)}


def qwen(device, dtype, prompt, info, *, codec_cpu=False):
    from qwen_tts import Qwen3TTSModel
    from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer
    import soundfile as sf

    repo = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    directory = snapshot(repo, ["*.json", "*.safetensors", "*.txt", "*.model"])
    codec_loader = Qwen3TTSTokenizer.from_pretrained

    def load_codec_on_cpu(path, **kwargs):
        return codec_loader(path, **{**kwargs, "device_map": "cpu"})

    edit = patch.object(Qwen3TTSTokenizer, "from_pretrained", load_codec_on_cpu) if codec_cpu else nullcontext()
    with edit:
        model = Qwen3TTSModel.from_pretrained(str(directory), device_map=str(device), dtype=dtype,
                                             attn_implementation="sdpa")
    reference_audio = sf.read(prompt, dtype="float32")
    conditioning = model.create_voice_clone_prompt(ref_audio=reference_audio, ref_text=info["text"])

    def generate(case):
        waves, rate = model.generate_voice_clone(text=case["input"], language="Russian",
                                                voice_clone_prompt=conditioning, max_new_tokens=640)
        return waves[0], rate, {"language": "Russian", "max_new_tokens": 640, "prompt_mode": "ICL"}

    return generate, {"repo": repo, "revision": directory.name, "codec_device": "cpu" if codec_cpu else str(device)}, False


def espeech(device, dtype, prompt, info):
    from f5_tts.infer import utils_infer
    from f5_tts.model import DiT
    from ruaccent import RUAccent
    import soundfile as sf
    import torch

    from research.assets import DEFAULT_ASSETS

    repo = "ESpeech/ESpeech-TTS-1_RL-V2"
    paths = snapshot(repo, ["*.pt", "vocab.txt"])
    vocoder_repo = "charactr/vocos-mel-24khz"
    vocoder_files = snapshot(vocoder_repo, ["config.yaml", "pytorch_model.bin"])
    config = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
    load = torch.load
    upstream_checkpoint = utils_infer.load_checkpoint

    def load_checkpoint(path, *args, **kwargs):
        # Map the checkpoint on the CPU so the raw weights and EMA do not both occupy VRAM.
        return load(path, *args, **{**kwargs, "map_location": "cpu", "mmap": True})

    def load_requested_dtype(model, path, device, **kwargs):
        return upstream_checkpoint(model, path, device, **{**kwargs, "dtype": dtype})

    with patch.object(torch, "load", load_checkpoint), patch.object(utils_infer, "load_checkpoint", load_requested_dtype):
        model = utils_infer.load_model(DiT, config, str(paths / "espeech_tts_rlv2.pt"),
                                       vocab_file=str(paths / "vocab.txt"), device=str(device))
    vocoder = utils_infer.load_vocoder(is_local=True, local_path=str(vocoder_files), device=str(device))
    accent = RUAccent()
    accent.load(omograph_model_size="turbo3.1", use_dictionary=True, tiny_mode=False,
                workdir=str(DEFAULT_ASSETS / "ruaccent-assets"), device="CPU")
    voice, rate = sf.read(prompt, dtype="float32", frames=info.get("prefix_samples", -1))
    ref = (torch.from_numpy(voice).unsqueeze(0), rate)
    ref_text = accent.process_all(info["text"])

    def generate(case):
        text = accent.process_all(case["input"])
        if not ref_text or not text:
            raise ValueError("Русский акцентуатор вернул пустой текст")
        wave, output_rate, _ = next(utils_infer.infer_batch_process(
            ref, ref_text, [text], model, vocoder, nfe_step=48, speed=1.0, device=str(device),
        ))
        return wave, output_rate, {"accentuated_text": text, "accentuated_reference": ref_text, "nfe_step": 48}

    return generate, {"repo": repo, "revision": paths.name, "vocoder": vocoder_repo,
                      "vocoder_revision": vocoder_files.name}, False


def manual_vox_tokens(source, ctx):
    from voxtream.utils.dataset.phoneme_vocab import ROOT, ROOT_UNK
    from voxtream.utils.generator.text import SpokenWord, language_tokens
    from voxtream.utils.text.ru.stress import RU_STRESS, VOWEL_PHONES

    _, _, elements = parse_ipa(source)
    words = []
    phones = []
    pending_stress = ""
    for element in elements:
        if element.kind == "space":
            if pending_stress:
                raise ValueError("Ударение без гласного в слове")
            if phones:
                words.append(SpokenWord(phones, "", "".join(phones), ctx.language))
                phones = []
        elif element.kind == "segment":
            if len(element.bases) != 1 or element.marks:
                raise ValueError(f"Составной МФА-элемент ещё не проверен для VoXtream3: {element.text}")
            if element.stress:
                if pending_stress:
                    raise ValueError("Два знака ударения перед одним гласным")
                pending_stress = element.stress
            phone = element.bases[0]
            if pending_stress and phone in VOWEL_PHONES:
                mark = RU_STRESS if ctx.language == "ru" and pending_stress == "ˈ" else pending_stress
                if mark not in ctx.vocab.stress:
                    raise ValueError(f"VoXtream3 не поддерживает знак ударения {mark!r}")
                phone = mark + phone
                pending_stress = ""
            if ctx.vocab.row(phone)[ROOT] == ROOT_UNK:
                raise ValueError(f"В словаре VoXtream3 нет {element.text!r}")
            phones.append(phone)
        else:
            raise ValueError(f"Пунктуация IPA ещё не проверена для VoXtream3: {element.text}")
    if pending_stress:
        raise ValueError("Ударение без гласного в слове")
    if phones:
        words.append(SpokenWord(phones, "", "".join(phones), ctx.language))
    return (*language_tokens(words, ctx.vocab), [word.phones for word in words])


def voxtream(device, dtype, prompt, info, *, gguf=False):
    import espeakng_loader
    from moshi.utils.compile import no_compile
    from voxtream.generator import DTYPE_MAP, SpeechGenerator, SpeechGeneratorConfig
    from voxtream.resources import find_file
    from voxtream.utils.generator import text as text_backend
    from voxtream.utils.text import phonemizer
    from voxtream.utils.text.ru import stress as ru_stress
    from research.assets import DEFAULT_ASSETS

    repo = "herimor/voxtream3"
    patterns = ["config.json", "phoneme_vocab.json"]
    patterns += ["*.gguf", "voxtream_gguf.json", "model_cpu.safetensors"] if gguf else ["model.safetensors"]
    directory = snapshot(repo, patterns)
    settings = json.loads(Path(find_file("configs/generator.json")).read_text(encoding="utf-8"))
    settings.update(gguf=gguf, gguf_dir=str(directory),
                    model_config_path=str(directory / "config.json"),
                    phoneme_vocab_path=str(directory / "phoneme_vocab.json"), cpu_threads=4)
    if not gguf:
        settings["model_weight_path"] = str(directory / "model.safetensors")
    DTYPE_MAP[device.type] = dtype
    speeds = json.loads(Path(find_file("configs/speaking_rate.json")).read_text(encoding="utf-8"))
    env = {"ESPEAK_LIBRARY": espeakng_loader.get_library_path(), "ESPEAK_DATA_PATH": espeakng_loader.get_data_path()}
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, env))
        if phonemizer.ESpeak._ESPEAK_LIB is None:
            espeak_version = phonemizer._LibESpeak.bundled().version
            stack.enter_context(patch.object(phonemizer.ESpeak, "_ESPEAK_LIB", "espeak-ng"))
            stack.enter_context(patch.object(phonemizer, "get_espeakng_version", return_value=espeak_version))
            stack.enter_context(patch.object(phonemizer.ESpeak, "is_available", staticmethod(phonemizer.ESpeak.library_available)))
        phonemizer.ESpeak(library=settings["phonemizer"])
        model = SpeechGenerator(SpeechGeneratorConfig(**settings), speeds)
    if model.ctx.device != device.type or (model.gguf is not None) != gguf:
        raise ValueError("Модель выбрала другой вычислительный режим")
    with no_compile():
        conditioning = model.encode_prompt(prompt)
    accent_repair = None
    if (DEFAULT_ASSETS / "ruaccent-assets").is_dir():
        legacy_repair = ru_stress.repair

        def repair_if_supported(accent):
            nonlocal accent_repair
            accent_repair = hasattr(accent, "_process_omographs")
            return legacy_repair(accent) if accent_repair else accent

        with patch.object(ru_stress, "repair", repair_if_supported):
            model.ctx.frontends._accent = ru_stress.load(model="turbo3.1", threads=4,
                                                        workdir=str(DEFAULT_ASSETS / "ruaccent-assets"))

    def generate(case):
        raw = case["input"]
        is_ipa = case["mode"] == "ipa"
        language = "en" if case["id"] == "ipa-thin" else "ru"
        metadata = {"language": language, "manual_ipa_bypass": is_ipa}

        def direct(text, ctx, full_streaming=False):
            tokens, carry, languages, phones = manual_vox_tokens(raw, ctx)
            metadata["phone_inputs"] = phones
            metadata["phone_rows"] = tokens.tolist()
            return tokens, carry, languages

        edit = patch.object(text_backend, "read_text", direct) if is_ipa else nullcontext()
        with edit, no_compile():
            frames = []
            for frame, _ in model.generate_stream(prompt_audio_path=prompt, prompt_encoding=conditioning,
                                                  text=raw, language=language):
                frames.append(frame)
                if len(frames) > 400:
                    raise ValueError("Синтез превысил 32 секунды для короткого опыта")
        return np.concatenate(frames), model.config.mimi_sr, metadata

    return generate, {"repo": repo, "revision": directory.name, "gguf": gguf,
                      "ruaccent": "turbo3.1", "ruaccent_version": version("ruaccent"),
                      "legacy_accent_repair": accent_repair, "moshi_compile": False}, True


def moss(prompt, port):
    import requests
    import soundfile as sf

    url = f"http://127.0.0.1:{port}"
    response = requests.get(f"{url}/info", timeout=10)
    response.raise_for_status()
    server = response.json()
    reference_wav = BytesIO()
    samples, rate = sf.read(prompt)
    sf.write(reference_wav, samples, rate, format="WAV", subtype="PCM_16")
    encoded = base64.b64encode(reference_wav.getvalue()).decode("ascii")

    def generate(case):
        text = case["input"]
        if case["mode"] == "ipa":
            text = f"/{text[1:-1]}/"
        language = "en" if case["id"] == "ipa-thin" else "ru"
        params = {"text": text, "language": language, "max_new_tokens": 240, "sampling": {"seed": 42}}
        result = requests.post(f"{url}/tts", json={**params, "reference_wav_b64": encoded}, timeout=(5, 310))
        if not result.ok:
            raise RuntimeError(f"HTTP {result.status_code} {result.text[:300]}")
        return result.content, None, params

    return generate, {"repo": "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5",
                      "runtime": "openmoss-ggml v0.3.0", "server": server}, True


def main():
    parser = argparse.ArgumentParser(description="Короткий прогон E0 для слепого сравнения")
    parser.add_argument("engine", choices=["qwen", "espeech", "voxtream", "moss"])
    parser.add_argument("--device", choices=["cuda:0", "cpu", "vulkan-cpu"], required=True)
    parser.add_argument("--dtype", choices=["float16", "float32", "q8_0"], required=True)
    parser.add_argument("--moss-port", type=int, default=8772)
    parser.add_argument("--qwen-codec-cpu", action="store_true")
    parser.add_argument("--voxtream-gguf", action="store_true")
    parser.add_argument("--espeech-reference-prefix", action="store_true",
                        help="Использовать проверенный фрагмент первых 2,835 с общего референса")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    external = args.engine == "moss"
    if external and (args.device, args.dtype) != ("vulkan-cpu", "q8_0"):
        parser.error("Для MOSS укажите --device vulkan-cpu --dtype q8_0")
    if not external and (args.device == "vulkan-cpu" or args.dtype == "q8_0"):
        parser.error("Для PyTorch укажите cpu или cuda:0 и float32 или float16")
    if args.voxtream_gguf and (args.engine, args.device) != ("voxtream", "cpu"):
        parser.error("GGUF в стенде VoXtream доступен на CPU")
    if args.qwen_codec_cpu and (args.engine, args.device) != ("qwen", "cuda:0"):
        parser.error("Выгрузка кодека предназначена для запуска Qwen на CUDA")
    if args.espeech_reference_prefix and args.engine != "espeech":
        parser.error("Короткий референс подготовлен для ESpeech")
    if args.device == "cpu" and args.engine == "voxtream":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    if external:
        runtime = {"os": platform.platform(), "python": platform.python_version()}
    else:
        import torch
        from research.e0 import environment, resources

        device = torch.device(args.device)
        torch.set_num_threads(4)
        runtime = environment(device, 4)
    output = args.output or ROUND / args.engine
    output.mkdir(parents=True, exist_ok=False)
    prompt, ref = reference()
    if args.espeech_reference_prefix:
        transcript = "Причиной дебатов стали разногласия"
        if not ref["text"].startswith(transcript + " ") or ref["sample_rate"] != 24000:
            raise ValueError("Начало общего референса не соответствует проверенному фрагменту")
        prompt, ref = reference_prefix(prompt, ref, 68040)
        ref.update(boundary_method="Vosk word timestamps ru-0.22, official transcript")
    run = {"engine": args.engine, "reference": ref, "corpus_sha256": sha256(CORPUS),
           "adapter_sha256": sha256(Path(__file__)),
           "environment": {**runtime, "dtype": args.dtype, "device": args.device}}
    start = perf_counter()
    print(f"Загрузка {args.engine} ({args.device}, {args.dtype})", flush=True)
    try:
        if external:
            generate, model, supports_ipa = moss(prompt, args.moss_port)
        else:
            load = {"qwen": partial(qwen, codec_cpu=args.qwen_codec_cpu), "espeech": espeech,
                    "voxtream": partial(voxtream, gguf=args.voxtream_gguf)}[args.engine]
            generate, model, supports_ipa = load(device, getattr(torch, args.dtype), prompt, ref)
    except Exception as error:
        run.update(status="load_error", error=f"{type(error).__name__}: {error}")
        write(output / "run.json", run)
        raise
    run.update(model=model, load_seconds=perf_counter() - start, outcomes={})
    if not external:
        run["load_resources"] = resources(device)
    write(output / "run.json", run)
    print(f"Модель готова за {run['load_seconds']:.2f} с", flush=True)
    abort_reason = None
    for case in json.loads(CORPUS.read_text(encoding="utf-8"))["cases"]:
        stem = case["id"]
        if args.case and stem not in args.case:
            continue
        job = {"case": case, "seed": 42, "status": "error", "device": args.device, "dtype": args.dtype}
        if case["mode"] == "ipa" and not supports_ipa:
            job.update(status="unsupported", error="Движок принимает текст, прямой вход МФА недоступен")
        elif abort_reason:
            job.update(status="skipped", error=abort_reason)
        else:
            try:
                if not external:
                    torch.manual_seed(42)
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                start = perf_counter()
                with nullcontext() if external else torch.inference_mode():
                    wave, rate, metadata = generate(case)
                if not external and device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = perf_counter() - start
                if external:
                    import soundfile as sf
                    audio, rate = sf.read(BytesIO(wave), dtype="float32")
                else:
                    audio = np.asarray(wave, dtype=np.float32)
                if not audio.size or not np.isfinite(audio).all():
                    raise ValueError(f"Некорректный WAV: {np.isfinite(audio).sum()} конечных отсчётов из {audio.size}, форма {audio.shape}")
                mono = audio.mean(axis=1) if audio.ndim == 2 else audio
                metrics = measure(mono, rate, {})
                metrics["channels"] = 1 if audio.ndim == 1 else audio.shape[1]
                if not np.any(audio):
                    raise ValueError("Движок вернул тишину")
                wav = output / f"{stem}.wav"
                if external:
                    wav.write_bytes(wave)
                else:
                    wavfile.write(wav, rate, audio)
                job.update(status="ok", wav=wav.name, wav_sha256=sha256(wav), sample_rate=rate,
                           timings={"inference_seconds": elapsed, "rtf": elapsed / metrics["duration_seconds"]},
                           metrics=metrics, parameters=metadata)
            except Exception as error:
                job["error"] = f"{type(error).__name__}: {error}"
                if not external and isinstance(error, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                if not external and "device-side assert triggered" in str(error):
                    abort_reason = "CUDA-контекст недоступен после ошибки предыдущей пробы"
        if not external and not abort_reason:
            job["resources"] = resources(device)
        write(output / f"{stem}.json", job)
        run["outcomes"][stem] = job["status"]
        write(output / "run.json", run)
        print(stem, job.get("timings", job.get("error")), flush=True)
    return int("ok" not in run["outcomes"].values())


if __name__ == "__main__":
    sys.exit(main())
