"""One fixed phoneme intervention in Kokoro RU v2, outside the listening pack."""

import argparse
import math
from pathlib import Path
from time import perf_counter

from scipy.io import wavfile
import torch

from research.acoustics import measure
from research.assets import DEFAULT_ASSETS, sha256
from research.blind import ROUND, write
from research.e0 import environment, resources
from research.engines import Kokoro


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Один локальный опыт Kokoro RU на [ɨ]")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda:0"])
    parser.add_argument("--output", type=Path, default=ROUND / "kokoro-local")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    engine = Kokoro(DEFAULT_ASSETS, device)
    text = "[ˈmamə ˈmɨlə ˈramʊ]"
    phones, meta = engine.prepare(text, "ipa")
    row = phones.index("ɨ") + 1  # the model prepends a boundary token
    style = engine.voice[meta["voice_row"]]
    frame_samples = 600
    rate = 24000
    results = {}

    def run(name, hook=None):
        torch.manual_seed(42)
        start = perf_counter()
        try:
            output = engine.model(phones, style, 1.0, return_output=True)
        finally:
            if hook is not None:
                hook.remove()
        frames = output.pred_dur.tolist()
        wave = output.audio.numpy()
        if sum(frames) * frame_samples != len(wave):
            raise ValueError("Длина в кадрах не соответствует числу PCM-отсчётов")
        metrics = measure(wave, rate, {"frame_samples": frame_samples, "selected_rows": [row],
                                       "duration_frames": frames})
        path = args.output / f"{name}.wav"
        wavfile.write(path, rate, wave)
        results[name] = {"wav": path.name, "sha256": sha256(path), "duration_frames": frames,
                         "seconds": perf_counter() - start, "metrics": metrics}
        return frames

    base = run("baseline")
    target_frames = base[row] + 6
    low, high = sum(base[:row]) * 2, sum(base[:row + 1]) * 2

    def duration_hook(module, args, logits):
        logits = logits.clone()
        if target_frames >= logits.shape[-1]:
            raise ValueError("Длительность за пределами диапазона предиктора")
        logits[:, row] = torch.logit(logits.new_tensor(target_frames / logits.shape[-1]))
        return logits

    def decoder_hook(kind, factor):
        def edit(module, args):
            features, f0, n, style = args
            if f0.shape[-1] != sum(base) * 2 or n.shape != f0.shape:
                raise ValueError("Не подтверждено соответствие кадров F0/N и длительности")
            if kind == "pitch":
                f0 = f0.clone()
                f0[..., low:high] *= factor
            else:
                n = n.clone()
                n[..., low:high] += math.log(factor)
            return features, f0, n, style
        return edit

    duration = run("duration", engine.model.predictor.duration_proj.register_forward_hook(duration_hook))
    if duration[row] != target_frames or duration[:row] != base[:row] or duration[row + 1:] != base[row + 1:]:
        raise ValueError("Проверка изменения одной длительности не пройдена")
    for kind in ("pitch", "energy"):
        frames = run(kind, engine.model.decoder.register_forward_pre_hook(decoder_hook(kind, 1.4)))
        if frames != base:
            raise ValueError(f"Неожиданно изменились предсказанные длительности в опыте {kind}")
    write(args.output / "run.json", {"input": text, "target": "ɨ", "row": row, "seed": 42,
                                   "frame_samples": frame_samples, "input_metadata": meta,
                                   "engine": engine.metadata, "environment": environment(device, 4),
                                   "resources": resources(device), "results": results,
                                   "intervention": {"duration_frames": target_frames,
                                                    "pitch_multiplier": 1.4, "n_offset": math.log(1.4)}})


if __name__ == "__main__":
    main()
