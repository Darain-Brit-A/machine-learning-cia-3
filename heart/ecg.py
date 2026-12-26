"""ECG filtering, R-peak detection and heart-rate variability."""

import numpy as np
from scipy import signal

MAX_HEART_RATE = 220  # sets the shortest gap allowed between two beats
MIN_BEAT_SIMILARITY = 0.7  # below this the "beats" do not look alike: noise, not a heartbeat


def synthetic_ecg(seconds: float = 10, heart_rate: float = 75, rate: int = 200,
                  noise: float = 0.02, seed: int = 0) -> np.ndarray:
    """A P-QRS-T shaped test signal."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * rate)) / rate
    period = 60 / heart_rate
    wave = np.zeros_like(t)
    for beat in np.arange(period / 2, seconds, period):
        for offset, height, width in [(-0.16, 0.12, 0.025), (-0.03, -0.15, 0.01), (0, 1.0, 0.012),
                                      (0.03, -0.25, 0.01), (0.22, 0.3, 0.045)]:
            wave += height * np.exp(-0.5 * ((t - beat - offset) / width) ** 2)
    return wave + rng.normal(0, noise, len(t))


def beat_similarity(trace: np.ndarray, peaks: np.ndarray, rate: int) -> float:
    """Typical correlation of each beat with the average of the others (1 = identical shapes)."""
    half = int(0.12 * rate)
    beats = np.array([trace[p - half:p + half + 1] for p in peaks if half <= p < len(trace) - half])
    if len(beats) < 3:
        return 0.0
    scores = [np.corrcoef(beat, np.delete(beats, i, 0).mean(0))[0, 1] for i, beat in enumerate(beats)]
    return float(np.nan_to_num(np.median(scores)))


def analyse(samples, rate: int = 200) -> dict:
    """Heart rate and HRV from a raw single-lead trace."""
    samples = np.asarray(samples, dtype=float)
    if rate < 100 or len(samples) < 3 * rate:
        raise ValueError("Need at least 3 seconds of ECG sampled at 100 Hz or more")
    band = signal.butter(2, [5, min(20, 0.45 * rate)], btype="band", fs=rate, output="sos")
    trace = signal.sosfiltfilt(band, samples)
    energy = trace ** 2
    height = 0.3 * np.percentile(energy, 99)
    peaks, _ = signal.find_peaks(energy, height=height, distance=int(rate * 60 / MAX_HEART_RATE))
    similarity = beat_similarity(trace, peaks, rate) if height > 0 else 0.0
    quality = round(100 * max(similarity, 0.0), 1)
    if similarity < MIN_BEAT_SIMILARITY:
        return {"beats": len(peaks), "signal_quality": quality, "heart_rate_bpm": None,
                "rr_interval_ms": None, "rmssd_ms": None, "sdnn_ms": None, "r_peaks": peaks.tolist()}
    rr = np.diff(peaks) / rate * 1000
    return {
        "beats": len(peaks),
        "signal_quality": quality,
        "heart_rate_bpm": float(60_000 / rr.mean()),
        "rr_interval_ms": float(rr.mean()),
        "rmssd_ms": float(np.sqrt(np.mean(np.diff(rr) ** 2))),
        "sdnn_ms": float(rr.std(ddof=1)),
        "r_peaks": peaks.tolist(),
    }
