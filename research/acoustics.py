"""Measurements from the exported waveform and optional model-frame windows."""

import numpy as np
import parselmouth


def dbfs(amplitude):
    return 20.0 * float(np.log10(amplitude)) if amplitude > 0 else None


def pitch_stats(values):
    voiced = values[values > 0]
    return {
        "median_hz": float(np.median(voiced)) if voiced.size else None,
        "p10_hz": float(np.percentile(voiced, 10)) if voiced.size else None,
        "p90_hz": float(np.percentile(voiced, 90)) if voiced.size else None,
        "voiced_frames": int(voiced.size),
        "total_frames": int(values.size),
    }


def measure(audio, rate, internal):
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Выход модели должен быть конечным непустым монофоническим сигналом")
    samples = audio.astype(np.float64)
    duration = samples.size / rate
    times, frequencies = np.array([]), np.array([])
    if duration >= 0.06 and np.any(samples):
        pitch = parselmouth.Sound(samples, sampling_frequency=rate).to_pitch_ac(
            time_step=0.01, pitch_floor=60, pitch_ceiling=500,
        )
        times, frequencies = pitch.xs(), pitch.selected_array["frequency"]

    # 10-ms RMS blocks. Only internal low-level spans of at least 100 ms count as pauses.
    block_size = round(rate * 0.01)
    blocks = samples[: (samples.size // block_size) * block_size].reshape(-1, block_size)
    levels = np.sqrt(np.mean(blocks**2, axis=1))
    threshold = max(10**(-55 / 20), levels.max(initial=0.0) * 10**(-40 / 20))
    low = levels < threshold
    starts = np.flatnonzero(np.diff(np.r_[False, low].astype(int)) == 1)
    stops = np.flatnonzero(np.diff(np.r_[low, False].astype(int)) == -1) + 1
    pauses = [{"start_seconds": lo * block_size / rate, "end_seconds": hi * block_size / rate}
              for lo, hi in zip(starts.tolist(), stops.tolist())
              if hi - lo >= 10 and lo > 0 and hi < len(blocks)]
    peak = float(np.max(np.abs(samples)))
    metrics = {
        "samples": int(samples.size), "duration_seconds": duration,
        "rms_dbfs": dbfs(np.sqrt(np.mean(samples**2))), "peak_dbfs": dbfs(peak),
        "samples_at_or_above_full_scale": int(np.count_nonzero(np.abs(samples) >= 1.0)),
        "f0": pitch_stats(frequencies), "low_level_threshold_dbfs": dbfs(threshold),
        "pause_duration_seconds": sum(p["end_seconds"] - p["start_seconds"] for p in pauses),
        "pauses": pauses,
    }

    frame_samples = internal.get("frame_samples")
    selected = internal.get("selected_rows", [])
    if frame_samples and selected:
        boundaries = np.r_[0, np.cumsum(internal["duration_frames"]) * frame_samples]
        if boundaries[-1] == len(samples):
            lo, hi = boundaries[selected[0]], boundaries[selected[-1] + 1]
            indices = np.rint(times * rate).astype(int)
            inside = (indices >= lo) & (indices < hi)
            metrics["model_frame_window"] = {
                "start_seconds": float(lo / rate), "end_seconds": float(hi / rate),
                "f0": pitch_stats(frequencies[inside]),
                "rms_dbfs": dbfs(np.sqrt(np.mean(samples[lo:hi]**2))) if hi > lo else None,
            }
    return metrics
