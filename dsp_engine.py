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


def mix_with_environment(clean_voice: np.ndarray, sr: int, environment: str = "Crowded Cafe",
                         target_snr_db: float | None = None, seed: int = 97):
    """Create a repeatable noisy test from a real, clean microphone phrase."""
    clean = np.asarray(clean_voice, dtype=np.float32)
    if clean.ndim > 1:
        clean = clean.mean(axis=1)
    if not len(clean) or np.max(np.abs(clean)) < 1e-8:
        raise ValueError("The clean voice recording is empty or silent.")
    clean = clean / max(float(np.max(np.abs(clean))), 1.0)
    noise = _babble(len(clean) / sr, sr, seed, classroom=(environment == "Classroom"))[:len(clean)]
    snr_db = ENVIRONMENTS.get(environment, ENVIRONMENTS["Crowded Cafe"])["noise_db"] if target_snr_db is None else float(target_snr_db)
    speech_rms = np.sqrt(np.mean(clean**2) + 1e-12)
    noise *= speech_rms / (10 ** (snr_db / 20))
    scale = max(1.0, float(np.max(np.abs(clean + noise))) / .98)
    clean, noise = clean / scale, noise / scale
    return (clean + noise).astype(np.float32), clean.astype(np.float32), noise.astype(np.float32)


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    """Decode an uploaded WAV and return normalized mono float32 audio."""
    sr, audio = wavfile.read(BytesIO(data))
    if audio.ndim == 2:
        audio = audio.astype(np.float64).mean(axis=1)
    if np.issubdtype(audio.dtype, np.unsignedinteger):
        midpoint = (np.iinfo(audio.dtype).max + 1) / 2
        audio = (audio.astype(np.float64) - midpoint) / midpoint
    elif np.issubdtype(audio.dtype, np.integer):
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


def get_frame_classifier() -> Any:
    """Return the process-wide trained frame classifier, fitting it once on first use."""
    global _CLASSIFIER
    if _CLASSIFIER is None:
        _CLASSIFIER = _train_frame_classifier()
    return _CLASSIFIER


def classify_frames(x: np.ndarray, sr: int, classifier: Any | None = None) -> dict[str, np.ndarray]:
    """Return per-frame speech and consonant probabilities from the trained sklearn model."""
    classifier = classifier or get_frame_classifier()
    classifier_audio = np.asarray(x)
    if sr != 16000:
        classifier_audio = signal.resample_poly(classifier_audio, 16000, sr)
    features = acoustic_features(classifier_audio, 16000)
    probs = classifier.predict_proba(features)
    classes = list(classifier.classes_)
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
    input_signal: np.ndarray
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


def simulate_hearing_loss(audio: np.ndarray, sr: int, thresholds_db_hl: list[float] | np.ndarray) -> np.ndarray:
    """Apply a smooth, intentionally audible audiogram-shaped attenuation for demos."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    thresholds = np.clip(np.asarray(thresholds_db_hl, dtype=float), 0, 80)
    if thresholds.shape != (6,):
        raise ValueError("Provide six hearing thresholds at 250 Hz through 8 kHz.")
    if not np.any(thresholds):
        return x.copy()
    n_fft = 2048 if sr >= 24000 else 1024
    hop = n_fft // 4
    freqs, _, spectrum = signal.stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft-hop, boundary="zeros")
    # Map threshold values to comfortable playback attenuation, with extra high-frequency loss.
    attenuation = np.interp(thresholds, [0, 20, 40, 60, 80], [0, 2, 7, 18, 30])
    attenuation *= np.array([.62, .72, .86, 1.0, 1.08, .96])
    curve_db = np.interp(np.log2(np.maximum(freqs, AUDIOGRAM_HZ[0])), np.log2(AUDIOGRAM_HZ), attenuation)
    curve_db[freqs < 150] *= .3
    _, simulated = signal.istft(spectrum * (10 ** (-curve_db / 20))[:, None], fs=sr,
                                nperseg=n_fft, noverlap=n_fft-hop, input_onesided=True, boundary=True)
    return simulated[:len(x)].astype(np.float32)


def _syllabic_gain(power: np.ndarray, freqs: np.ndarray, speech_p: np.ndarray,
                   consonant_p: np.ndarray, sr: int, hop: int) -> np.ndarray:
    """Apply frame-varying compression, with extra 2–5 kHz consonant makeup gain."""
    gain = np.ones_like(power)
    smooth_frames = max(3, int(round(.09 * sr / hop)) | 1)
    bands = [(160, 500, -34, 3), (500, 1000, -34, 3), (1000, 2000, -35, 4),
             (2000, 5000, -37, 7), (5000, sr * .45, -39, 4)]
    for lo, hi, target_db, max_gain_db in bands:
        bins = (freqs >= lo) & (freqs < hi)
        if not np.any(bins):
            continue
        envelope = np.sqrt(np.mean(power[bins], axis=0) + 1e-12)
        envelope = median_filter(envelope, size=smooth_frames, mode="nearest")
        level_db = 20 * np.log10(envelope + 1e-8)
        makeup_db = np.clip((target_db - level_db) * .48, 0, max_gain_db)
        makeup_db *= np.clip((speech_p - .12) / .58, 0, 1)
        if lo == 2000:
            makeup_db += 2.0 * np.clip(consonant_p, 0, 1)
        gain[bins] = 10 ** (makeup_db[None, :] / 20)
    return gain


def process_audio(audio: np.ndarray, sr: int, thresholds_db_hl: list[float] | np.ndarray,
                  aggressiveness: float = 0.75, environment: str = "Crowded Cafe",
                  clean_reference: np.ndarray | None = None, noise_reference: np.ndarray | None = None,
                  simulate_user_hearing_loss: bool = False, classifier: Any | None = None) -> ProcessingResult:
    """Apply optional hearing-loss simulation and ML-guided multi-band Wiener enhancement."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr < 12000:
        raise ValueError("Audio must be sampled at 12 kHz or higher.")
    thresholds = np.clip(np.asarray(thresholds_db_hl, dtype=float), 0, 80)
    if thresholds.shape != (6,):
        raise ValueError("Provide six hearing thresholds at 250 Hz through 8 kHz.")
    if simulate_user_hearing_loss:
        x = simulate_hearing_loss(x, sr, thresholds)
        if clean_reference is not None:
            clean_reference = simulate_hearing_loss(clean_reference, sr, thresholds)
        if noise_reference is not None:
            noise_reference = simulate_hearing_loss(noise_reference, sr, thresholds)
    peak = float(np.max(np.abs(x))) if x.size else 0
    if peak < 1e-10:
        raise ValueError("Audio is empty or silent.")
    x = x / max(peak, 1.0)
    frame_len = min(2048, max(512, int(round(sr * .032))))
    hop = frame_len // 2
    win = signal.windows.hann(frame_len, sym=False)
    _, _, Z = signal.stft(x, fs=sr, window=win, nperseg=frame_len, noverlap=frame_len-hop,
                          nfft=frame_len, boundary="zeros", padded=True)
    freqs = np.fft.rfftfreq(frame_len, 1 / sr)
    model_out = classify_frames(x, sr, classifier=classifier)
    frame_times = np.arange(Z.shape[1]) * hop / sr
    model_times = np.arange(len(model_out["speech_probability"])) * 256 / 16000
    speech_p = np.interp(frame_times, model_times, model_out["speech_probability"], left=0, right=0)
    consonant_p = np.interp(frame_times, model_times, model_out["consonant_probability"], left=0, right=0)
    power = np.abs(Z) ** 2
    noise_frames = power[:, speech_p < .45]
    if noise_frames.shape[1] < 2:
        energy = np.mean(power, axis=0)
        noise_frames = power[:, energy <= np.quantile(energy, .2)]
    noise_floor = median_filter(np.percentile(noise_frames, 35, axis=1), size=7)
    noise_floor = np.maximum(noise_floor, np.percentile(power, 18, axis=1) * .35)
    ratio = power / (noise_floor[:, None] + 1e-12)
    strength = float(np.clip(aggressiveness, 0, 1))
    # Stronger subtraction below 2 kHz and above 5 kHz; preserve the 2–5 kHz consonant band.
    alpha = np.interp(freqs, [0, 500, 2000, 5000, sr*.45], [2.5, 3.1, 2.9, 1.65, 2.3]) * (.55 + 1.25*strength)
    floor = .008 + .035 * (1-strength)
    subtracted = np.maximum(power - alpha[:, None]*noise_floor[:, None], floor*noise_floor[:, None])
    wiener = np.sqrt(np.clip(subtracted/(power+1e-12), floor, 1))
    wiener *= np.sqrt(np.clip(ratio/(ratio+1), .02, 1))
    speech_protect = .90 * np.clip(speech_p, 0, 1)
    wiener = np.clip(wiener + (1-wiener)*speech_protect[None, :], .025, 1)
    audiogram_gain = _band_prescription(freqs, thresholds)
    dynamic_gain = _syllabic_gain(power, freqs, speech_p, consonant_p, sr, hop)
    Y = Z * wiener * audiogram_gain[:, None] * dynamic_gain
    _, output = signal.istft(Y, fs=sr, window=win, nperseg=frame_len, noverlap=frame_len-hop,
                             nfft=frame_len, input_onesided=True, boundary=True)
    output = output[:len(x)]
    output = (0.98 * np.tanh(output / .98)).astype(np.float32)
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
                active[i*hop:min(len(x), i*hop+frame_len)] = True
        if active.sum() < len(x)*.05:
            active[:] = True
        clean, noise = x*active, x*(~active)
        if np.mean(noise**2) < 1e-8:
            lowpassed = signal.sosfilt(signal.butter(2, 500, btype="lowpass", fs=sr, output="sos"), x)
            noise = x-lowpassed
    in_snr, high_before = _band_snr(clean, noise, sr)
    linear_mask = wiener * audiogram_gain[:, None] * dynamic_gain
    def apply_mask(reference: np.ndarray) -> np.ndarray:
        _, _, ref_spec = signal.stft(reference, fs=sr, window=win, nperseg=frame_len,
                                     noverlap=frame_len-hop, nfft=frame_len, boundary="zeros", padded=True)
        ref_spec = ref_spec[:, :linear_mask.shape[1]]
        ref_spec = np.pad(ref_spec, ((0, 0), (0, max(0, linear_mask.shape[1]-ref_spec.shape[1]))))
        _, ref_out = signal.istft(ref_spec*linear_mask, fs=sr, window=win, nperseg=frame_len,
                                  noverlap=frame_len-hop, nfft=frame_len, input_onesided=True, boundary=True)
        return ref_out[:len(x)]
    clean_out, noise_out = apply_mask(clean), apply_mask(noise)
    out_snr, high_after = _band_snr(clean_out, noise_out, sr)
    sii = _sii_estimate(clean, noise, sr, thresholds)
    clarity = float(np.clip((10**(high_after/10)-10**(high_before/10)) /
                            max(10**(high_before/10), 1e-8)*100, 0, 500))
    in_spec = np.mean(np.abs(Z)**2, axis=1)
    out_spec = np.mean(np.abs(Y)**2, axis=1)
    return ProcessingResult(x.copy(), output, sr,
                            {**model_out, "speech_probability": speech_p, "consonant_probability": consonant_p},
                            freqs, 20*np.log10(audiogram_gain), in_snr, out_snr, sii, clarity,
                            in_spec, out_spec, frame_times, float(np.mean(speech_p > .5)*100), estimated)


def wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    """Encode float audio to a browser-friendly PCM16 WAV."""
    data = np.asarray(audio, dtype=float)
    data = np.clip(data / max(np.max(np.abs(data)), 1e-8) * .95, -1, 1)
    buf = BytesIO()
    wavfile.write(buf, sr, (data * 32767).astype(np.int16))
    return buf.getvalue()
