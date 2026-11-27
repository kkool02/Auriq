# Auriq

**Live Interactive App:** [https://auriq-ai.streamlit.app](https://auriq-ai.streamlit.app)

**Auriq** is an AI-powered adaptive hearing and speech-clarity research prototype. It provides an immediate synthetic speech-in-noise demonstration, an upload path for WAV files, an interactive audiogram-shaped DSP lab, and a simple service-scale scenario model.

![Auriq Dashboard](dashboard.png)

## Biomedical motivation

Listeners with hearing loss can have difficulty tracking speech in competing sound, especially when high-frequency consonant cues such as /s/, /f/, and /t/ are masked. Auriq makes that problem tangible with a reproducible multi-formant speech-like signal mixed with speech-shaped restaurant babble, alongside controls for six hearing thresholds. It lets a user inspect the signal, the estimated speech activity, the applied spectral shaping, and several summary measures in one place.

The demo is educational and is **not** a diagnostic system, clinical fitting, or medical device. Its SII-style score and clarity-lift estimate are engineering proxies, and a licensed audiologist should determine an individual's hearing care.

## ML and DSP architecture

- A deterministic synthetic source combines harmonic, changing vowel formants and brief high-frequency consonant bursts. The background is a multi-talker-like, speech-shaped noise bed with slow modulation and room tone.
- A scikit-learn `StandardScaler` + `RandomForestClassifier` is trained locally on synthetic frame examples. Frame features are spectral centroid, 85% spectral rolloff, zero-crossing rate, and 2–4 kHz energy relative to energy below 2 kHz. The classifier estimates background, vowel-like speech, and consonant-like speech activity.
- The adaptive DSP uses the six audiogram points (250 Hz through 8 kHz) to interpolate frequency-shaped half-gain targets, with a gain ceiling and level-dependent compression. A soft spectral gate combines local noise-floor estimates with the ML speech probability to reduce uncertain background while protecting likely speech.
- The dashboard reports input/output SNR, a weighted audibility/SII-style estimate, and high-frequency consonant clarity lift. Synthetic-demo SNR uses the known clean/noise references; uploaded WAV metrics are estimates because no clean reference is available. The SII-style value and clarity lift remain prototype estimates in either mode.

The prescription is **NAL-inspired only**, not an implementation of NAL-NL2 or a validated prescription. No audio or profile data is uploaded by the app; processing runs in the local Streamlit process.

## Setup

Use Python 3.10 or newer, then install dependencies and launch the dashboard:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Select **Synthetic speech in noise** to begin without an audio file. Or select **Upload a WAV** to analyze a mono or stereo WAV sampled at 12 kHz or higher. Files above 32 kHz are resampled to 24 kHz for the demo pipeline.

## What to explore

1. Adjust thresholds at 250, 500, 1k, 2k, 4k, and 8k Hz.
2. Compare raw and enhanced audio while changing the listening environment and suppression strength.
3. Inspect the audiogram, before/after power spectrum, and ML speech/consonant activity tracks.
4. Download the session summary CSV or change the assumptions in the service impact calculator.
