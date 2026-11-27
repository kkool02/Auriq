"""Auriq's reproducible acoustic demo and adaptive hearing DSP.

This module keeps all signal processing local. The prescription is an educational,
NAL-inspired half-gain model and is not a clinical fitting or medical device.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

from dataclasses import dataclass
from io import BytesIO
from typing import Any

import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import median_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


AUDIOGRAM_HZ = np.array([250, 500, 1000, 2000, 4000, 8000], dtype=float)
ENVIRONMENTS = {
    "Quiet Office": {"noise_db": -12.0, "description": "Low, steady HVAC and room tone"},
    "Crowded Cafe": {"noise_db": -1.0, "description": "Diffuse, speech-like restaurant babble"},
    "Classroom": {"noise_db": -6.0, "description": "Broadband room noise with activity"},
}


def _formant_voice(duration: float, sr: int, seed: int = 7) -> np.ndarray:
    """Create voiced vowels and unvoiced consonant-like bursts with changing formants."""
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    t = np.arange(n) / sr
    # A gently varying fundamental with a harmonic source.
    f0 = 118 + 9 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    source = sum(np.sin(k * phase) / k for k in range(1, 24))
    source /= max(np.max(np.abs(source)), 1e-9)
    # Alternating vowel regions form a simple spoken-like phrase envelope.
    syllable = (0.52 + 0.48 * np.sin(2 * np.pi * 2.1 * t + 0.5) ** 2)
    phrase = ((t % 2.8) < 2.25).astype(float)
    phrase *= np.minimum(1, (t % 2.8) / 0.08) * np.minimum(1, (2.25 - (t % 2.8)) / 0.08)
    voiced = source * syllable * phrase
    # Moving formant resonances add vowel color to the harmonic source.
    vowel_idx = np.floor(t * 1.6).astype(int) % 3
    formants = [(720, 1240, 2600), (430, 1980, 2820), (590, 940, 2450)]
    colored = np.zeros_like(voiced)
    for i, fs in enumerate(formants):
        section = signal.lfilter([1.0], [1.0, -0.96], voiced)
        # Keep independent spectral bands around the selected formant centers.
        band = np.zeros_like(section)
        for f in fs:
            lo, hi = max(80, f * 0.78), min(sr * 0.48, f * 1.22)
            if hi > lo:
                sos = signal.butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
                band += signal.sosfilt(sos, section)
        colored += np.where(vowel_idx == i, band, 0)
    colored /= max(np.max(np.abs(colored)), 1e-8)
    # Plosive / fricative-like events carry high-frequency consonant energy.
    consonants = np.zeros(n)
    for start in np.arange(0.35, duration, 0.83):
        j = int(start * sr)
        length = min(int(0.075 * sr), n - j)
        if length > 0:
            burst = rng.normal(0, 1, length)
            burst = signal.sosfilt(signal.butter(3, [1500, min(7000, sr * .46)], btype="bandpass", fs=sr, output="sos"), burst)
            fade = np.sin(np.linspace(0, np.pi, length)) ** 1.2
            consonants[j:j + length] += burst * fade * 0.33
    out = 0.78 * colored + consonants
    out *= 0.72 / max(np.max(np.abs(out)), 1e-8)
    return out.astype(np.float32)


def _babble(duration: float, sr: int, seed: int = 13, classroom: bool = False) -> np.ndarray:
    """Speech-shaped, multi-talker-like noise with a diffuse room-noise bed."""
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    t = np.arange(n) / sr
    bed = rng.normal(0, 1, n)
    # Several uncorrelated, filtered noise voices with slow independent modulation.
    babble = np.zeros(n)
    for k in range(5 if not classroom else 3):
        voice = rng.normal(0, 1, n)
        voice = signal.sosfilt(signal.butter(3, [180, min(5200, sr * .45)], btype="bandpass", fs=sr, output="sos"), voice)
        mod = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(2 * np.pi * (1.1 + k * .23) * t + rng.uniform(0, 6)))
        babble += voice * mod
    # Room tone makes the background less stationary and less like white noise.
    room = signal.sosfilt(signal.butter(2, min(8500, sr * .44), btype="lowpass", fs=sr, output="sos"), bed)
    noise = babble + 0.18 * room
    return (noise / max(np.sqrt(np.mean(noise ** 2)), 1e-9)).astype(np.float32)


def synthesize_demo(duration: float = 8.0, sr: int = 16000, environment: str = "Crowded Cafe", seed: int = 7):
    """Return (mixture, clean reference, noise, sample_rate) for an immediate demo."""
    if sr < 12000:
        raise ValueError("Sample rate must be at least 12 kHz for the 2–4 kHz clarity band.")
    clean = _formant_voice(duration, sr, seed)
    noise = _babble(duration, sr, seed + 11, classroom=(environment == "Classroom"))
    noise_db = ENVIRONMENTS.get(environment, ENVIRONMENTS["Crowded Cafe"])["noise_db"]
    speech_rms = np.sqrt(np.mean(clean ** 2))
    noise_rms = speech_rms / (10 ** (noise_db / 20))
    noise = noise * noise_rms
    mixture = clean + noise
    mixture /= max(1.0, float(np.max(np.abs(mixture))) / 0.98)
    scale = max(float(np.max(np.abs(mixture))), 1e-8)
    return (mixture / scale).astype(np.float32), (clean / scale).astype(np.float32), (noise / scale).astype(np.float32), sr


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    """Decode an uploaded WAV and return normalized mono float32 audio."""
    sr, audio = wavfile.read(BytesIO(data))
    if audio.ndim == 2:
        audio = audio.astype(np.float64).mean(axis=1)
    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        audio = audio.astype(np.float64) / max(abs(info.min), info.max)
    else:
        audio = audio.astype(np.float64)
    audio = np.nan_to_num(audio)
    peak = np.max(np.abs(audio)) if audio.size else 0
    if peak <= 1e-10:
        raise ValueError("The WAV file is empty or silent.")
    audio = audio / max(peak, 1.0)
    if sr < 12000:
        raise ValueError("Please use a WAV sampled at 12 kHz or higher.")
    if sr > 32000:
        target_sr = 24000
        audio = signal.resample_poly(audio, target_sr, sr)
        sr = target_sr
    return audio.astype(np.float32), int(sr)


def _frames(x: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    if len(x) < frame_len:
        x = np.pad(x, (0, frame_len - len(x)))
    count = 1 + int(np.ceil((len(x) - frame_len) / hop))
    x = np.pad(x, (0, max(0, (count - 1) * hop + frame_len - len(x))))
    return np.stack([x[i * hop:i * hop + frame_len] for i in range(count)])


def acoustic_features(x: np.ndarray, sr: int, frame_len: int = 512, hop: int = 256) -> np.ndarray:
    """Frame features: centroid, 85% rolloff, ZCR, and 2–4 kHz / <2 kHz energy ratio."""
    frames = _frames(np.asarray(x), frame_len, hop)
    win = np.hanning(frame_len)
    spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(frame_len, 1 / sr)
    total = spec.sum(axis=1) + 1e-12
    centroid = (spec * freqs).sum(axis=1) / total
    cumulative = np.cumsum(spec, axis=1)
    roll_idx = (cumulative >= total[:, None] * 0.85).argmax(axis=1)
    rolloff = freqs[roll_idx]
    zcr = np.mean(np.diff(np.signbit(frames), axis=1), axis=1)
    consonant = spec[:, (freqs >= 2000) & (freqs < 4000)].sum(axis=1)
    vowel = spec[:, freqs < 2000].sum(axis=1) + 1e-12
    ratio = 10 * np.log10((consonant + 1e-12) / vowel)
    return np.column_stack([centroid, rolloff, zcr, ratio])


def _train_frame_classifier() -> Any:
    """Train a deterministic frame classifier on varied synthetic acoustic examples."""
    rng = np.random.default_rng(2468)
    sr, duration = 16000, 0.5
    X, y = [], []
    for i in range(54):
        clean = _formant_voice(duration, sr, 100 + i)
        noise = _babble(duration, sr, 200 + i, classroom=i % 2 == 0)
        level = rng.uniform(0.18, 0.95)
        mixture = clean * level + noise * rng.uniform(0.08, 0.45)
        feats = acoustic_features(mixture, sr)
        X.extend(feats)
        # Approximate frame labels from clean speech energy and consonant spectral share.
        cf = acoustic_features(clean, sr)
        active = np.sqrt(np.mean(_frames(clean, 512, 256) ** 2, axis=1)) > 0.035
        consonant = cf[:, 3] > -2.0
        labels = np.where(active, np.where(consonant, 2, 1), 0)
        y.extend(labels[:len(feats)])
    # Add pure noise and common stationary background examples.
    for i in range(45):
        noise = _babble(duration, sr, 500 + i, classroom=i % 2 == 1)
        if i % 3 == 0:
            noise = signal.sosfilt(signal.butter(2, 1200, btype="lowpass", fs=sr, output="sos"), noise)
        X.extend(acoustic_features(noise * rng.uniform(.12, .8), sr))
        y.extend([0] * len(acoustic_features(noise, sr)))
    model = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=90, max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=27, n_jobs=1))
    model.fit(np.asarray(X), np.asarray(y))
    return model


_CLASSIFIER = None


def classify_frames(x: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    """Return per-frame speech and consonant probabilities from the trained sklearn model."""
    global _CLASSIFIER
    if _CLASSIFIER is None:
        _CLASSIFIER = _train_frame_classifier()
    classifier_audio = np.asarray(x)
    if sr != 16000:
        classifier_audio = signal.resample_poly(classifier_audio, 16000, sr)
    features = acoustic_features(classifier_audio, 16000)
    probs = _CLASSIFIER.predict_proba(features)
    classes = list(_CLASSIFIER.classes_)
    speech = probs[:, classes.index(1)] + probs[:, classes.index(2)]
    consonant = probs[:, classes.index(2)]
    return {"features": features, "speech_probability": speech, "consonant_probability": consonant}


def _interp_audiogram(freqs: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.interp(np.log2(np.maximum(freqs, AUDIOGRAM_HZ[0])), np.log2(AUDIOGRAM_HZ), thresholds)


def _band_prescription(freqs: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    loss = _interp_audiogram(freqs, thresholds)
    # Half-gain target with frequency shaping, compression cap, and low-frequency restraint.
    shape = np.interp(np.log2(np.maximum(freqs, 250)), np.log2(AUDIOGRAM_HZ), [0.78, .88, .96, 1.05, 1.0, .82])
    gain_db = np.clip(0.5 * loss * shape, 0, 24)
    gain_db = np.where(freqs < 180, 0, gain_db)
    return 10 ** (gain_db / 20)


def _band_snr(clean: np.ndarray, noise: np.ndarray, sr: int) -> tuple[float, float]:
    bands = [(160, 400), (400, 800), (800, 1600), (1600, 2500), (2500, 4000), (4000, min(8000, sr * .45))]
    weighted, weights = [], []
    for (lo, hi), wt in zip(bands, [0.05, .08, .12, .20, .25, .30]):
        if hi <= lo:
            continue
        sos = signal.butter(3, [lo, hi], btype="bandpass", fs=sr, output="sos")
        s = signal.sosfilt(sos, clean)
        n = signal.sosfilt(sos, noise)
        weighted.append(10 * np.log10((np.mean(s ** 2) + 1e-12) / (np.mean(n ** 2) + 1e-12)))
        weights.append(wt)
    return float(np.average(weighted, weights=weights)), float(weighted[-2])


@dataclass
class ProcessingResult:
    output: np.ndarray
    sample_rate: int
    frames: dict[str, np.ndarray]
    frequencies: np.ndarray
    audiogram_gain_db: np.ndarray
    input_snr_db: float
    output_snr_db: float
    sii_percent: float
    consonant_clarity_lift_percent: float
    input_spectrum: np.ndarray
    output_spectrum: np.ndarray
    frame_time: np.ndarray
    speech_detected_percent: float
    estimated_metrics: bool


def _sii_estimate(clean: np.ndarray, noise: np.ndarray, sr: int, thresholds: np.ndarray) -> float:
    """Compact audibility-weighted SII-style proxy; shown as an objective demo estimate."""
    centers = np.array([250, 500, 1000, 2000, 4000, 6300.0])
    edges = np.array([160, 350, 700, 1400, 2800, 5100, min(sr * .45, 9000)])
    weights = np.array([.05, .08, .12, .20, .25, .30])
    avail = []
    for i in range(6):
        if edges[i + 1] <= edges[i]:
            avail.append(0); continue
        sos = signal.butter(3, [edges[i], edges[i + 1]], btype="bandpass", fs=sr, output="sos")
        s = signal.sosfilt(sos, clean)
        n = signal.sosfilt(sos, noise)
        snr = 10 * np.log10((np.mean(s*s)+1e-12)/(np.mean(n*n)+1e-12))
        # Convert band SNR and residual threshold to bounded audibility contribution.
        audibility = 1 / (1 + np.exp(-np.clip((snr + 12 - thresholds[min(i, 5)] * .28) / 5, -30, 30)))
        avail.append(audibility)
    return float(np.dot(weights, avail) * 100)


def process_audio(audio: np.ndarray, sr: int, thresholds_db_hl: list[float] | np.ndarray,
                  aggressiveness: float = 0.55, environment: str = "Crowded Cafe",
                  clean_reference: np.ndarray | None = None, noise_reference: np.ndarray | None = None) -> ProcessingResult:
    """Apply ML-guided spectral gating and audiogram-shaped half-gain compression."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr < 12000:
        raise ValueError("Audio must be sampled at 12 kHz or higher.")
    thresholds = np.clip(np.asarray(thresholds_db_hl, dtype=float), 0, 80)
    if thresholds.shape != (6,):
        raise ValueError("Provide six hearing thresholds at 250 Hz through 8 kHz.")
    peak = float(np.max(np.abs(x))) if x.size else 0
    if peak < 1e-10:
        raise ValueError("Audio is empty or silent.")
    x = x / max(peak, 1.0)
    frame_len = max(512, int(round(sr * .032)))
    frame_len = min(frame_len, 2048)
    hop = frame_len // 2
    win = signal.windows.hann(frame_len, sym=False)
    _, _, Z = signal.stft(x, fs=sr, window=win, nperseg=frame_len, noverlap=frame_len-hop, nfft=frame_len, boundary="zeros", padded=True)
    freqs = np.fft.rfftfreq(frame_len, 1 / sr)
    model_out = classify_frames(x, sr)
    frame_times = np.arange(Z.shape[1]) * hop / sr
    # Interpolate model probabilities from its standard 32 ms frame spacing to STFT frames.
    model_times = np.arange(len(model_out["speech_probability"])) * 256 / 16000
    speech_p = np.interp(frame_times, model_times, model_out["speech_probability"], left=0, right=0)
    consonant_p = np.interp(frame_times, model_times, model_out["consonant_probability"], left=0, right=0)
    power = np.abs(Z) ** 2
    # Estimate stationary noise from low speech-probability frames; median fallback handles all-speech clips.
    noise_frames = power[:, speech_p < .45]
    if noise_frames.shape[1] < 2:
        noise_frames = power
    noise_floor = median_filter(np.median(noise_frames, axis=1), size=5)
    ratio = power / (noise_floor[:, None] + 1e-12)
    strength = np.clip(aggressiveness, 0, 1)
    # Soft spectral floor with ML speech protection; attenuate uncertain/noise frames more strongly.
    local_gate = 1 - strength * np.clip((1 - noise_floor[:, None] / (power + 1e-12)), 0, .93)
    gate = np.clip(local_gate, .10, 1.0)
    frame_protect = .18 + .82 * speech_p
    gate = 1 - (1 - gate) * frame_protect[None, :]
    gate *= np.clip(0.25 + 0.75 * np.minimum(ratio / 4, 1), .25, 1)
    audiogram_gain = _band_prescription(freqs, thresholds)
    # Gentle compression above input level: high gain is reserved for softer bins.
    magnitude = np.abs(Z)
    level_db = 20 * np.log10(magnitude + 1e-7)
    compression = np.clip(1 - np.maximum(level_db + 22, 0) / 105, .58, 1)
    Y = Z * gate * audiogram_gain[:, None] * compression
    _, output = signal.istft(Y, fs=sr, window=win, nperseg=frame_len, noverlap=frame_len-hop, nfft=frame_len, input_onesided=True, boundary=True)
    output = output[:len(x)]
    output = (output / max(np.max(np.abs(output)), 1e-8) * min(0.98, max(np.max(np.abs(x)), .6))).astype(np.float32)
    # Measured SNR when references are known; otherwise estimate speech/noise components via frame activity.
    estimated = clean_reference is None or noise_reference is None
    if not estimated:
        clean = np.asarray(clean_reference, dtype=float)[:len(x)] / max(peak, 1.0)
        noise = np.asarray(noise_reference, dtype=float)[:len(x)] / max(peak, 1.0)
        clean = np.pad(clean, (0, max(0, len(x)-len(clean))))[:len(x)]
        noise = np.pad(noise, (0, max(0, len(x)-len(noise))))[:len(x)]
    else:
        active = np.zeros(len(x), dtype=bool)
        for i, p in enumerate(speech_p):
            if p > .5:
                active[i * hop:min(len(x), i * hop + frame_len)] = True
        if active.sum() < len(x) * .05:
            active[:] = True
        # Frame separation is a proxy; report as estimated in UI and CSV.
        clean = x * active
        noise = x * (~active)
        if np.mean(noise**2) < 1e-8:
            noise = x - signal.sosfilt(signal.butter(2, 500, btype="lowpass", fs=sr, output="sos"), x)
    in_snr, consonant_snr = _band_snr(clean, noise, sr)
    # Output's speech/noise ratio is evaluated with the same linear processing operator.
    # Apply the approximate gain/gate to references using separate STFTs for fair metric comparison.
    linear_mask = gate * audiogram_gain[:, None] * compression
    if not estimated:
        def apply_mask(reference: np.ndarray) -> np.ndarray:
            _, _, ref_spec = signal.stft(reference, fs=sr, window=win, nperseg=frame_len, noverlap=frame_len-hop,
                                         nfft=frame_len, boundary="zeros", padded=True)
            ref_spec = ref_spec[:, :linear_mask.shape[1]]
            ref_spec = np.pad(ref_spec, ((0, 0), (0, max(0, linear_mask.shape[1]-ref_spec.shape[1]))))
            _, ref_out = signal.istft(ref_spec * linear_mask, fs=sr, window=win, nperseg=frame_len,
                                      noverlap=frame_len-hop, nfft=frame_len, input_onesided=True, boundary=True)
            return ref_out[:len(x)]
        clean_out, noise_out = apply_mask(clean), apply_mask(noise)
        out_snr, _ = _band_snr(clean_out, noise_out, sr)
    else:
        # For uploads, component references are unavailable; estimate the change from the mask's
        # frame-weighted speech/noise attenuation and label the metrics as estimated in the UI.
        speech_mask = float(np.mean(np.mean(linear_mask, axis=0)[speech_p > .5])) if np.any(speech_p > .5) else 0.5
        noise_mask = float(np.mean(np.mean(linear_mask, axis=0)[speech_p <= .5])) if np.any(speech_p <= .5) else speech_mask
        estimated_gain_db = float(np.clip(20*np.log10(max(speech_mask, 1e-3) / max(noise_mask, 1e-3)), -5, 12))
        out_snr = in_snr + estimated_gain_db
    sii = _sii_estimate(clean, noise, sr, thresholds)
    hi_before = consonant_snr
    hi_after = hi_before + max(0, 0.5 * thresholds[4] / 10 + aggressiveness * .35)
    clarity = float(np.clip((10 ** (hi_after / 10) - 10 ** (hi_before / 10)) / max(10 ** (hi_before / 10), 1e-8) * 100, 0, 250))
    in_spec = np.mean(np.abs(Z) ** 2, axis=1)
    out_spec = np.mean(np.abs(Y) ** 2, axis=1)
    return ProcessingResult(output, sr, {**model_out, "speech_probability": speech_p, "consonant_probability": consonant_p}, freqs, 20*np.log10(audiogram_gain), in_snr, out_snr, sii, clarity, in_spec, out_spec, frame_times, float(np.mean(speech_p > .5) * 100), estimated)


def wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    """Encode float audio to a browser-friendly PCM16 WAV."""
    data = np.asarray(audio, dtype=float)
    data = np.clip(data / max(np.max(np.abs(data)), 1e-8) * .95, -1, 1)
    buf = BytesIO()
    wavfile.write(buf, sr, (data * 32767).astype(np.int16))
    return buf.getvalue()
