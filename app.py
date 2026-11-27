"""Auriq: interactive adaptive hearing and speech clarity research demo."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

from datetime import datetime, timezone
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from dsp_engine import AUDIOGRAM_HZ, ENVIRONMENTS, decode_wav, process_audio, synthesize_demo, wav_bytes


st.set_page_config(page_title="Auriq | Adaptive Hearing Lab", page_icon="◉", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --bg:#080d14; --panel:#101924; --line:#233344; --cyan:#48e0d0; --blue:#83b8ff; --muted:#8da0b2; }
.stApp { background: radial-gradient(ellipse at 10% 0%, #10202b 0, #080d14 44%); color:#edf4fa; font-family:'Manrope',sans-serif; }
.block-container { padding-top:1.5rem; max-width:1500px; }
[data-testid="stSidebar"] { background:#0c131c; border-right:1px solid #1c2b39; }
h1,h2,h3 { letter-spacing:-.035em; }
.brand { font:800 1.05rem 'Manrope',sans-serif; letter-spacing:.18em; color:#dffaf7; }
.eyebrow { color:var(--cyan); font:500 .72rem 'DM Mono',monospace; letter-spacing:.17em; text-transform:uppercase; }
.hero { padding:1.25rem 0 .8rem; }
.hero h1 { font-size:2.75rem; margin:.2rem 0 .35rem; }
.hero p { color:#9badbd; font-size:1.02rem; max-width:760px; }
.panel { background:linear-gradient(135deg,rgba(17,27,39,.94),rgba(12,19,28,.94)); border:1px solid #223344; border-radius:17px; padding:1rem 1.15rem; }
.tiny { color:#90a4b8; font: .72rem 'DM Mono',monospace; letter-spacing:.08em; }
.notice { border-left:3px solid #e9bd71; padding:.55rem .8rem; background:#201d18; border-radius:5px; color:#d8c9ad; font-size:.82rem; }
[data-testid="stMetric"] { background:#101a25; padding:.9rem 1rem; border:1px solid #243545; border-radius:13px; }
[data-testid="stMetricValue"] { color:#ddf7f3; }
.stTabs [data-baseweb="tab-list"] { gap:.55rem; border-bottom:1px solid #253646; }
.stTabs [data-baseweb="tab"] { height:3.1rem; background:#0d151e; border:1px solid #203142; border-bottom:0; border-radius:10px 10px 0 0; padding:0 1.3rem; }
.stTabs [aria-selected="true"] { color:#52e2d1 !important; background:#14232b !important; }
div[data-testid="stDownloadButton"] button { border:1px solid #46d9cd; color:#c9fffa; background:#13232a; border-radius:9px; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_demo(environment: str):
    return synthesize_demo(environment=environment)


@st.cache_data(show_spinner=False)
def get_result(audio: np.ndarray, sr: int, thresholds: tuple, aggressiveness: float, environment: str,
               clean: np.ndarray | None, noise: np.ndarray | None):
    return process_audio(audio, sr, thresholds, aggressiveness, environment, clean, noise)


def chart_audiogram(ax, thresholds):
    ax.set_facecolor("#101924")
    ax.plot(AUDIOGRAM_HZ, thresholds, marker="o", linewidth=2.5, color="#48e0d0", markersize=7)
    ax.fill_between(AUDIOGRAM_HZ, thresholds, 0, color="#48e0d0", alpha=.10)
    ax.set_xscale("log"); ax.invert_yaxis(); ax.set_xticks(AUDIOGRAM_HZ)
    ax.set_xticklabels(["250", "500", "1k", "2k", "4k", "8k"])
    ax.set_ylim(85, -5); ax.set_ylabel("Threshold (dB HL)", color="#aab9c7")
    ax.set_title("CLINICAL AUDIOGRAM", color="#dce9f2", fontsize=10, loc="left", pad=12)
    ax.grid(True, color="#314251", alpha=.58); ax.tick_params(colors="#91a3b3", labelsize=8)
    for s in ax.spines.values(): s.set_color("#2b3c4c")


st.markdown('<div class="brand">◉ &nbsp; AURIQ <span style="color:#6f8799;font-weight:500">/ RESEARCH PREVIEW</span></div>', unsafe_allow_html=True)
st.markdown('<div class="hero"><div class="eyebrow">ADAPTIVE HEARING · SPEECH CLARITY ENGINE</div><h1>Hear the detail.<br><span style="color:#48e0d0">Keep the voice.</span></h1><p>A local signal-processing lab for exploring audiogram-shaped amplification, ML speech activity, and high-frequency consonant audibility.</p></div>', unsafe_allow_html=True)
st.markdown('<div class="notice">Research prototype only. The NAL-inspired prescription and metrics are educational estimates; they are not a clinical fitting, diagnostic result, or substitute for an audiologist.</div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="eyebrow">01 / INPUT & PROFILE</div>', unsafe_allow_html=True)
    source = st.radio("Signal source", ["Synthetic speech in noise", "Upload a WAV"], label_visibility="collapsed")
    environment = st.selectbox("Listening environment", list(ENVIRONMENTS), index=1)
    st.caption(ENVIRONMENTS[environment]["description"])
    upload = st.file_uploader("WAV audio", type=["wav"]) if source == "Upload a WAV" else None
    st.markdown("<hr style='border-color:#263747'>", unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">02 / HEARING PROFILE · dB HL</div>', unsafe_allow_html=True)
    thresholds = [st.slider(f"{int(f)} Hz", 0, 80, value=20 if f < 2000 else 35, step=5, key=f"thr_{int(f)}") for f in AUDIOGRAM_HZ]
    aggressiveness = st.slider("ML suppression strength", 0.0, 1.0, 0.55, 0.05, help="Controls soft spectral attenuation in frames classified as background/noise.")
    st.caption("Half-gain shaping · six audiogram bands · ML-guided soft gate")

audio = clean = noise = None
sr = None
input_name = "Synthetic speech-in-noise demo"
if source == "Synthetic speech in noise":
    audio, clean, noise, sr = get_demo(environment)
elif upload is not None:
    input_name = upload.name
    try:
        audio, sr = decode_wav(upload.getvalue())
    except Exception as exc:
        st.error(f"Could not read this WAV: {exc}")
if audio is None:
    st.info("Choose the synthetic demo or upload a WAV file to begin.")
    st.stop()

with st.spinner("Analyzing acoustic frames and applying the adaptive prescription…"):
    result = get_result(audio, sr, tuple(thresholds), aggressiveness, environment, clean, noise)

tab_dsp, tab_impact = st.tabs(["Adaptive DSP & Audiogram Lab", "Clinical & Business Impact Model"])
with tab_dsp:
    left, right = st.columns([1.05, 1.45], gap="large")
    with left:
        st.markdown('<div class="eyebrow">SIGNAL COMPARISON</div>', unsafe_allow_html=True)
        st.markdown("### Listen to the difference")
        st.caption(f"{input_name} · {sr:,} Hz · {len(audio)/sr:.1f} seconds")
        st.markdown("**Raw input**")
        st.audio(wav_bytes(audio, sr), format="audio/wav")
        st.markdown("**Auriq enhanced output**")
        st.audio(wav_bytes(result.output, sr), format="audio/wav")
        st.markdown('<div class="tiny">FRAME CLASSIFIER · SPEECH DETECTED</div>', unsafe_allow_html=True)
        st.progress(int(result.speech_detected_percent), text=f"{result.speech_detected_percent:.0f}% of analyzed frames")
    with right:
        snr_label = "Estimated SNR gain" if result.estimated_metrics else "SNR gain"
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Input SNR", f"{result.input_snr_db:.1f} dB", help="Measured against known synthetic noise for the demo; estimated for uploads.")
        m2.metric("Output SNR", f"{result.output_snr_db:.1f} dB", f"{result.output_snr_db-result.input_snr_db:+.1f} dB")
        m3.metric("SII-style score", f"{result.sii_percent:.0f}%")
        m4.metric("Consonant clarity lift", f"{result.consonant_clarity_lift_percent:.0f}%")
        fig, axs = plt.subplots(1, 3, figsize=(14, 4.1), gridspec_kw={"width_ratios":[.92,1.22,.92]})
        fig.patch.set_facecolor("#101924")
        chart_audiogram(axs[0], thresholds)
        ax = axs[1]; ax.set_facecolor("#101924")
        eps = 1e-12
        ax.plot(result.frequencies, 10*np.log10(result.input_spectrum+eps), color="#8497a8", lw=1.5, label="Raw")
        ax.plot(result.frequencies, 10*np.log10(result.output_spectrum+eps), color="#48e0d0", lw=1.7, label="Enhanced")
        ax.set_xlim(100, min(8000, sr/2)); ax.set_xlabel("Frequency (Hz)", color="#aab9c7"); ax.set_ylabel("Power (dB)", color="#aab9c7")
        ax.set_title("POWER SPECTRAL DENSITY", color="#dce9f2", fontsize=10, loc="left", pad=12); ax.grid(True, color="#314251", alpha=.58); ax.tick_params(colors="#91a3b3", labelsize=8); ax.legend(frameon=False, fontsize=8, labelcolor="#c4d2de")
        for s in ax.spines.values(): s.set_color("#2b3c4c")
        ax = axs[2]; ax.set_facecolor("#101924")
        ax.plot(result.frame_time, result.frames["speech_probability"], color="#48e0d0", lw=1.25, label="Speech probability")
        ax.plot(result.frame_time, result.frames["consonant_probability"], color="#83b8ff", lw=1, alpha=.8, label="Consonant")
        ax.axhline(.5, color="#8393a0", lw=.8, ls="--"); ax.set_ylim(0,1.04); ax.set_xlabel("Time (s)", color="#aab9c7")
        ax.set_title("ML SPEECH-ACTIVITY MASK", color="#dce9f2", fontsize=10, loc="left", pad=12); ax.grid(True, color="#314251", alpha=.58); ax.tick_params(colors="#91a3b3", labelsize=8); ax.legend(frameon=False, fontsize=7, labelcolor="#c4d2de", loc="upper right")
        for s in ax.spines.values(): s.set_color("#2b3c4c")
        fig.tight_layout(pad=1.5)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    report = pd.DataFrame([{
        "session_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": input_name,
        "environment": environment, "sample_rate_hz": sr, "duration_s": round(len(audio)/sr, 3),
        "metrics_status": "estimated (uploaded audio; no clean reference)" if result.estimated_metrics else "reference-based synthetic demo",
        "input_snr_db": round(result.input_snr_db, 2), "output_snr_db": round(result.output_snr_db, 2),
        "snr_gain_db": round(result.output_snr_db-result.input_snr_db, 2), "sii_style_percent": round(result.sii_percent, 1),
        "high_frequency_consonant_clarity_lift_percent": round(result.consonant_clarity_lift_percent, 1),
        "speech_frames_percent": round(result.speech_detected_percent, 1), "suppression_aggressiveness": aggressiveness,
        **{f"threshold_{int(f)}hz_db_hl": thresholds[i] for i, f in enumerate(AUDIOGRAM_HZ)},
        **{f"prescribed_gain_{int(f)}hz_db": round(float(np.interp(np.log2(f), np.log2(result.frequencies[1:]), result.audiogram_gain_db[1:])), 1) for f in AUDIOGRAM_HZ},
    }])
    st.download_button("↓  Download clinical audiology session report · CSV", report.to_csv(index=False).encode("utf-8"), file_name="auriq_session_report.csv", mime="text/csv")

with tab_impact:
    st.markdown('<div class="eyebrow">SERVICE MODEL / SCENARIO PLANNER</div>', unsafe_allow_html=True)
    st.markdown("## Extend access without extending overhead")
    st.caption("Illustrative operating model for a local clinic or community screening program. Edit the assumptions to explore a monthly cohort.")
    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        patients = st.number_input("Patients screened per month", min_value=10, max_value=5000, value=180, step=10)
        adoption = st.slider("Auriq-assisted follow-up adoption", 0, 100, 65, 5, format="%d%%")
        st.markdown('<div class="panel"><div class="tiny">MONTHLY SCREENING CAPACITY</div><h2 style="color:#48e0d0">%s</h2><span style="color:#91a3b3">people / month</span></div>' % f"{patients:,}", unsafe_allow_html=True)
    with c2:
        traditional = st.number_input("Traditional hearing-aid hardware cost / patient ($)", min_value=500, max_value=15000, value=4500, step=250)
        auriq_cost = st.number_input("Auriq pathway hardware / patient ($)", min_value=0, max_value=5000, value=900, step=100)
        supported = patients * adoption / 100
        savings = supported * max(0, traditional - auriq_cost)
        st.markdown('<div class="panel"><div class="tiny">MONTHLY HARDWARE COST AVOIDANCE</div><h2 style="color:#48e0d0">$%s</h2><span style="color:#91a3b3">$%s annually · based on chosen assumptions</span></div>' % (f"{savings:,.0f}", f"{savings*12:,.0f}"), unsafe_allow_html=True)
    with c3:
        retention_delta = st.slider("Annual patient-retention improvement", 0, 40, 12, 1, format="+%d%%")
        annual_cohort = supported * 12
        retained = annual_cohort * retention_delta / 100
        value_per_patient = st.number_input("Annual value per retained patient ($)", min_value=0, max_value=10000, value=650, step=50)
        value = retained * value_per_patient
        st.markdown('<div class="panel"><div class="tiny">INCREMENTAL PATIENTS RETAINED / YEAR</div><h2 style="color:#48e0d0">%s</h2><span style="color:#91a3b3">$%s estimated annual service value</span></div>' % (f"{retained:,.0f}", f"{value:,.0f}"), unsafe_allow_html=True)
    st.markdown("#### Assumptions & interpretation")
    st.write(f"At **{patients:,} screenings/month** and **{adoption}% adoption**, the scenario supports about **{supported:,.0f} patients monthly**. The modeled annual hardware cost difference is **${savings*12:,.0f}**. A **{retention_delta}%** retention improvement represents **{retained:,.0f} additional retained patients** per year, valued at **${value:,.0f}** using your service-value assumption.")
    st.caption("This calculator compares user-entered scenario assumptions. It does not predict reimbursement, clinical outcomes, or realized savings; an Auriq pathway is not a replacement for appropriately fitted hearing aids.")

st.markdown("<div style='text-align:center;color:#64788a;font: .7rem DM Mono,monospace;padding:2rem 0 1rem'>AURIQ · LOCAL RESEARCH PREVIEW · AUDIO IS PROCESSED IN THIS SESSION</div>", unsafe_allow_html=True)
