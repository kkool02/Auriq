"""Auriq adaptive hearing and speech-clarity console."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
import hashlib
import secrets

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit_shadcn_ui as ui

from dsp_engine import (
    AUDIOGRAM_HZ,
    ENVIRONMENTS,
    decode_wav,
    get_frame_classifier,
    mix_with_environment,
    process_audio,
    synthesize_demo,
    wav_bytes,
)


st.set_page_config(
    page_title="Auriq | Adaptive Audiogram Console",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
    :root { --gunmetal:#141619; --panel:#1E2126; --line:#2E333D; --amber:#F59E0B; --teal:#14B8A6; --tungsten:#9CA3AF; --paper:#F3F4F6; }
    html, body, [class*="css"] { font-family:'IBM Plex Sans',sans-serif; }
    .block-container { padding-top: 3.1rem; padding-bottom:1.8rem; max-width:1500px; }
    [data-testid="stVerticalBlockBorderWrapper"] > div { background:#1E2126; border:1px solid #2E333D; border-radius:3px; }
    h1, h2, h3, h4 { letter-spacing:-0.02em; line-height:1.15; }
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"], [data-testid="stNumberInput"] input { font-family:'IBM Plex Mono',monospace; font-variant-numeric:tabular-nums; }
    [data-testid="stCaptionContainer"] { color:#9CA3AF; }
    [data-testid="stSidebar"] { background:#191C20; border-right:1px solid #2E333D; }
    [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] > div { background:#1E2126; }
    [data-testid="stButton"] button, [data-testid="stDownloadButton"] button { border-radius:3px; font-family:'IBM Plex Sans',sans-serif; }
    [data-testid="stButton"] button[kind="primary"], [data-testid="stDownloadButton"] button { border-color:#F59E0B; }
    [data-testid="stAudio"] { border-radius:3px; }
    .auriq-title { font-size:34px; font-weight:700; letter-spacing:-.02em; line-height:1.0; color:#F3F4F6; margin:0; }
    .auriq-subtitle { color:#9CA3AF; font-size:13px; margin-top:5px; }
    .instrument-index { color:#9CA3AF; font:500 11px 'IBM Plex Mono',monospace; letter-spacing:.07em; text-transform:uppercase; margin:0 0 .4rem 0; }
    .instrument-rule { border:0; border-top:1px solid #2E333D; margin:.5rem 0 1rem 0; }
    div[data-testid="stHorizontalBlock"] { gap:14px; }
    </style>
    """,
    unsafe_allow_html=True,
)


STUDY_CSV = Path(__file__).with_name("auriq_listener_study.csv")
NAV_OPTIONS = [
    "DSP & Audiogram Lab",
    "Clinic Impact Model",
    "Blind Listener Study",
]
PHRASE_PRESETS = {
    "Consonant-rich": "Peter packed a bright blue paper package.",
    "Music & listening": "The violin section plays softly in the afternoon.",
    "Everyday phrase": "Seven bright syllables carry useful detail.",
}
STUDY_COLUMNS = [
    "trial_id", "timestamp_utc", "preferred_audio", "raw_clarity_rating",
    "auriq_clarity_rating", "raw_word_score", "enhanced_word_score",
    "improvement_points", "target_word_count",
]


@st.cache_data(show_spinner=False)
def get_demo(environment: str):
    return synthesize_demo(environment=environment)


@st.cache_resource(show_spinner="Preparing acoustic classifier…")
def get_acoustic_classifier():
    return get_frame_classifier()


@st.cache_data(show_spinner=False)
def get_result(
    audio: np.ndarray,
    sr: int,
    thresholds: tuple,
    aggressiveness: float,
    environment: str,
    clean: np.ndarray | None,
    noise: np.ndarray | None,
    simulate_loss: bool,
    _classifier,
):
    return process_audio(
        audio,
        sr,
        thresholds,
        aggressiveness,
        environment,
        clean,
        noise,
        simulate_user_hearing_loss=simulate_loss,
        classifier=_classifier,
    )


def render_metric_row(items: list[tuple[str, str, str, str]], key_prefix: str) -> None:
    columns = st.columns(4, gap="small")
    for index, (label, value, description, delta) in enumerate(items):
        with columns[index]:
            ui.metric_card(
                label=label,
                value=value,
                description=description,
                delta=delta,
                key=f"{key_prefix}_metric_{index}",
            )


def render_signal_telemetry(result, thresholds, sr) -> go.Figure:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=False, vertical_spacing=.15,
                        specs=[[{"secondary_y": True}], [{}], [{}]],
                        subplot_titles=("Audiogram and NAL-Inspired Gain Profile", "Power Spectral Density: Before and After", "ML Speech and Consonant Activity"))
    freq_labels = ["250 Hz", "500 Hz", "1 kHz", "2 kHz", "4 kHz", "8 kHz"]
    gain_bands = [float(np.interp(np.log2(f), np.log2(result.frequencies[1:]), result.audiogram_gain_db[1:])) for f in AUDIOGRAM_HZ]
    fig.add_trace(go.Scatter(x=freq_labels, y=thresholds, name="Hearing threshold", mode="lines+markers", line=dict(color="#9CA3AF", dash="dash", width=2), hovertemplate="%{x}<br>%{y} dB HL<extra></extra>"), row=1,col=1)
    fig.add_trace(go.Scatter(x=freq_labels, y=gain_bands, name="Target gain", mode="lines+markers", line=dict(color="#14B8A6", width=2), hovertemplate="%{x}<br>%{y:.1f} dB gain<extra></extra>"), row=1,col=1,secondary_y=True)
    freq = result.frequencies
    fig.add_trace(go.Scatter(x=freq, y=10*np.log10(result.input_spectrum+1e-12), name="Raw input", line=dict(color="#9CA3AF",width=1.2)), row=2,col=1)
    fig.add_trace(go.Scatter(x=freq, y=10*np.log10(result.output_spectrum+1e-12), name="Enhanced", line=dict(color="#F59E0B",width=1.8)), row=2,col=1)
    fig.add_vrect(x0=2000,x1=5000,fillcolor="rgba(245,158,11,0.08)",line_width=0,row=2,col=1)
    fig.add_trace(go.Scatter(x=result.frame_time, y=result.frames["speech_probability"], name="Speech probability", mode="lines", line=dict(color="#F59E0B",width=1.2), fill="tozeroy", fillcolor="rgba(245,158,11,.14)"), row=3,col=1)
    fig.add_trace(go.Scatter(x=result.frame_time, y=result.frames["consonant_probability"], name="Consonant probability", mode="lines", line=dict(color="#14B8A6",width=1.2)), row=3,col=1)
    fig.update_xaxes(
        type="log",
        row=2,
        col=1,
        range=[np.log10(100), np.log10(min(8000, sr / 2))],
        title_text="Frequency (Hz)",
        tickmode="array",
        tickvals=[100, 250, 500, 1000, 2000, 4000, 8000],
        ticktext=["100 Hz", "250 Hz", "500 Hz", "1 kHz", "2 kHz", "4 kHz", "8 kHz"],
        minor=dict(showgrid=False),
    )
    fig.update_xaxes(title_text="Time (s)", row=3,col=1)
    fig.update_yaxes(title_text="Threshold (dB HL)", range=[80,0], row=1,col=1,secondary_y=False)
    fig.update_yaxes(title_text="Prescription gain (dB)", rangemode="tozero", row=1,col=1,secondary_y=True)
    fig.update_yaxes(title_text="Power (dB)", row=2,col=1)
    fig.update_yaxes(title_text="Probability", range=[0,1.02], row=3,col=1)
    fig.update_layout(
        height=780,
        template="plotly_dark",
        paper_bgcolor="#1E2126",
        plot_bgcolor="#1E2126",
        font=dict(family="IBM Plex Sans", color="#D1D5DB", size=11),
        margin=dict(l=34, r=42, t=155, b=38),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.08,
            xanchor="left",
            x=0,
            font=dict(size=10),
            entrywidth=120,
            entrywidthmode="pixels",
        ),
        hovermode="x unified",
    )
    fig.update_annotations(font=dict(color="#F3F4F6",size=13))
    fig.update_xaxes(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.12)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.12)")
    return fig


def word_recognition_score(reference: str, response: str) -> float | None:
    target = [word.strip(".,!?;:\"'()[]{}-").lower() for word in reference.split()]
    target = [word for word in target if word]
    heard = [word.strip(".,!?;:\"'()[]{}-").lower() for word in response.split()]
    heard = [word for word in heard if word]
    if not target:
        return None
    matches = sum(
        block.size
        for block in SequenceMatcher(None, target, heard, autojunk=False).get_matching_blocks()
    )
    return round(100 * matches / len(target), 1)


def load_study_history() -> pd.DataFrame:
    if STUDY_CSV.exists():
        try:
            history = pd.read_csv(STUDY_CSV)
            for column in STUDY_COLUMNS:
                if column not in history:
                    history[column] = np.nan
            return history[STUDY_COLUMNS]
        except (OSError, ValueError, pd.errors.ParserError):
            pass
    return pd.DataFrame(columns=STUDY_COLUMNS)


def new_study_trial(signature: str) -> dict:
    enhanced_first = bool(secrets.randbelow(2))
    return {
        "id": secrets.token_hex(5),
        "signature": signature,
        "mapping": {
            "A": "enhanced" if enhanced_first else "raw",
            "B": "raw" if enhanced_first else "enhanced",
        },
    }


with st.sidebar:
    st.markdown('<p class="instrument-index">01 // AUDIO SOURCE</p>', unsafe_allow_html=True)
    source = ui.select(
        "Audio source",
        ["Synthetic speech in noise", "Upload a WAV", "Record live voice test"],
        value="Synthetic speech in noise",
        key="select_audio_source",
    )
    upload = recording = None
    target_text = ""
    overlay_noise = False
    overlay_snr = 0
    if source == "Upload a WAV":
        with st.container(border=True):
            upload = st.file_uploader("WAV audio", type=["wav"], key="upload_audio_wav")
            target_text = ui.input(
                "Spoken target phrase (optional)",
                value="",
                key="input_upload_target_phrase",
            ) or ""
    elif source == "Record live voice test":
        preset_name = ui.select(
            "Real-voice phrase prompt",
            list(PHRASE_PRESETS),
            value="Consonant-rich",
            key="select_phrase_preset",
        )
        target_text = PHRASE_PRESETS[preset_name]
        ui.card("Phrase Prompt", target_text, "Multi-syllable phrase for a repeatable voice sample.", key="card_voice_phrase_prompt")
        with st.container(border=True):
            recording = st.audio_input("Record live voice test")
        overlay_noise = st.checkbox(
            "Add controlled babble to this clean recording",
            value=False,
            key="checkbox_controlled_babble",
            help="Record the phrase in a quiet room, then mix in repeatable environment noise.",
        )
        if overlay_noise:
            overlay_snr = st.slider(
                "Speech-to-noise ratio",
                min_value=-8,
                max_value=18,
                value=0,
                step=1,
                format="%d dB",
                key="slider_preset_snr",
            )

    st.divider()
    st.markdown('<p class="instrument-index">02 // ACOUSTIC SCENE</p>', unsafe_allow_html=True)
    st.markdown("**Clinical and Acoustic Presets**")
    preset_defs = {
        "Flat 0 dB": ([0, 0, 0, 0, 0, 0], "Quiet Office"),
        "Mild HF Loss": ([10, 10, 15, 25, 35, 40], "Classroom"),
        "Orchestra": ([5, 5, 10, 15, 20, 25], "Classroom"),
        "Cafe Noise": ([15, 20, 25, 35, 50, 60], "Crowded Cafe"),
    }
    for index, preset_name in enumerate(preset_defs):
        if ui.button(label=preset_name, variant="outline", key=f"btn_preset_{index}"):
            preset_thresholds, preset_environment = preset_defs[preset_name]
            for frequency, value in zip(AUDIOGRAM_HZ, preset_thresholds):
                st.session_state[f"thr_{int(frequency)}"] = value
            st.session_state["select_environment"] = preset_environment
            st.toast(f"Loaded {preset_name} calibration")
            st.rerun()
    st.markdown("**Environment & Simulation**")
    if "select_environment" not in st.session_state:
        st.session_state["select_environment"] = "Crowded Cafe"
    environment = ui.select(
        "Listening environment",
        list(ENVIRONMENTS),
        value=st.session_state["select_environment"],
        key="select_environment",
    )
    st.caption(ENVIRONMENTS[environment]["description"])
    simulate_loss = st.checkbox(
        "Simulate User Hearing Loss on Raw Audio",
        value=False,
        key="checkbox_simulate_hearing_loss",
    )

    st.divider()
    st.markdown('<p class="instrument-index">03 // PURE-TONE AUDIOGRAM, dB HL</p>', unsafe_allow_html=True)
    reset_clicked = ui.button(
        label="Reset Audiogram",
        variant="outline",
        key="btn_reset_audiogram",
    )
    if reset_clicked:
        for frequency in AUDIOGRAM_HZ:
            st.session_state[f"thr_{int(frequency)}"] = 0
        st.toast("Audiogram reset to 0 dB HL")
        st.rerun()
    default_thresholds = [20, 20, 20, 35, 35, 35]
    thresholds = []
    for index, frequency in enumerate(AUDIOGRAM_HZ):
        state_key = f"thr_{int(frequency)}"
        if state_key not in st.session_state:
            st.session_state[state_key] = default_thresholds[index]
        thresholds.append(
            st.slider(
                f"{int(frequency)} Hz",
                min_value=0,
                max_value=80,
                step=5,
                key=state_key,
            )
        )
    aggressiveness = st.slider(
        "ML Suppression Strength",
        min_value=0.0,
        max_value=1.0,
        value=0.8,
        step=0.05,
        key="slider_wiener_strength",
    )

audio = clean = noise = None
sr = None
input_name = source
if source == "Synthetic speech in noise":
    audio, clean, noise, sr = get_demo(environment)
elif source == "Upload a WAV" and upload is not None:
    input_name = upload.name
    try:
        audio, sr = decode_wav(upload.getvalue())
    except Exception as exc:
        st.error(f"Could not read this WAV: {exc}")
elif source == "Record live voice test" and recording is not None:
    input_name = "Live microphone recording"
    try:
        audio, sr = decode_wav(recording.getvalue())
        if overlay_noise:
            audio, clean, noise = mix_with_environment(audio, sr, environment, overlay_snr)
            input_name = "Real voice + controlled babble"
    except Exception as exc:
        st.error(f"Could not read this recording: {exc}")

st.markdown(
    '<div style="display:flex;align-items:center;gap:16px;min-height:48px"><div><div class="auriq-title">AURIQ</div><div class="auriq-subtitle">Adaptive Audiogram and Speech-Clarity DSP Console</div></div></div>',
    unsafe_allow_html=True,
)
active_mode = input_name if audio is not None else source
ui.badges(
    [
        ("WIENER + SYLLABIC DSP", "outline"),
        ("24 KHZ LOCAL", "secondary"),
        ("SIMULATION ON" if simulate_loss else "SIMULATION OFF", "default"),
        (active_mode.upper(), "secondary"),
    ],
    key="badge_system_status",
)

if audio is not None and len(audio) > 30 * sr:
    audio = audio[:30 * sr]
    if clean is not None:
        clean, noise = clean[:len(audio)], noise[:len(audio)]
    st.info("Live analysis is limited to the first 30 seconds.")

if audio is None:
    st.info("Select a source, upload a WAV, or record a voice sample to start the session.")
    st.stop()

with st.spinner("Analyzing speech frames and applying the adaptive prescription…"):
    result = get_result(
        audio,
        sr,
        tuple(thresholds),
        aggressiveness,
        environment,
        clean,
        noise,
        simulate_loss,
        get_acoustic_classifier(),
    )

selected_view = ui.tabs(
    options=NAV_OPTIONS,
    value=NAV_OPTIONS[0],
    key="main_nav_tabs",
)

report = pd.DataFrame([{
    "session_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "source": input_name,
    "environment": environment,
    "sample_rate_hz": sr,
    "duration_s": round(len(audio) / sr, 3),
    "metrics_status": "estimated (no isolated clean/noise reference)" if result.estimated_metrics else "reference-based controlled speech/noise mix",
    "input_snr_db": round(result.input_snr_db, 2),
    "output_snr_db": round(result.output_snr_db, 2),
    "snr_gain_db": round(result.output_snr_db - result.input_snr_db, 2),
    "sii_style_percent": round(result.sii_percent, 1),
    "high_frequency_consonant_clarity_lift_percent": round(result.consonant_clarity_lift_percent, 1),
    "speech_frames_percent": round(result.speech_detected_percent, 1),
    "wiener_enhancement_strength": aggressiveness,
    "hearing_loss_simulation": simulate_loss,
    **{f"threshold_{int(frequency)}hz_db_hl": thresholds[i] for i, frequency in enumerate(AUDIOGRAM_HZ)},
    **{
        f"prescribed_gain_{int(frequency)}hz_db": round(
            float(np.interp(np.log2(frequency), np.log2(result.frequencies[1:]), result.audiogram_gain_db[1:])), 1
        )
        for frequency in AUDIOGRAM_HZ
    },
}])


if selected_view == NAV_OPTIONS[0]:
    render_metric_row(
        [
            ("Input SNR", f"{result.input_snr_db:.1f} dB", "Baseline or simulated profile", "Input"),
            ("Output SNR", f"{result.output_snr_db:.1f} dB", "Enhanced speech estimate", f"{result.output_snr_db-result.input_snr_db:+.1f} dB"),
            ("SII-Style Audibility", f"{result.sii_percent:.0f}%", "Weighted audibility proxy", "Speech"),
            ("Consonant Clarity Lift", f"{result.consonant_clarity_lift_percent:.0f}%", "2–5 kHz articulation band", "High frequency"),
        ],
        "dsp",
    )
    left, right = st.columns([1.0, 1.4], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<p class="instrument-index">01 // SIGNAL A/B PLAYBACK</p>', unsafe_allow_html=True)
            ui.badges(
                [("Speech Activity", "default"), (f"{result.speech_detected_percent:.0f}% Frames", "secondary")],
                key="badge_speech_activity",
            )
            ui.badges(
                [("Hearing-loss simulation active" if simulate_loss else "Hearing-loss simulation off", "outline")],
                key="badge_hearing_simulation",
            )
            st.caption(f"{input_name}  |  {sr:,} Hz  |  {len(audio)/sr:.1f} seconds")
            if simulate_loss:
                st.markdown("**Original recording**")
                st.audio(wav_bytes(audio, sr), format="audio/wav")
                st.markdown("**Simulated Hearing-Loss Input**")
            else:
                st.markdown("**Raw Input**")
            st.audio(wav_bytes(result.input_signal, sr), format="audio/wav")
            st.markdown("**Auriq Enhanced**")
            st.audio(wav_bytes(result.output, sr), format="audio/wav")
            st.download_button(
                "Export Session CSV",
                report.to_csv(index=False).encode("utf-8"),
                file_name="auriq_session_report.csv",
                mime="text/csv",
                key="download_session_csv",
            )
            band_df = pd.DataFrame({
                "Frequency": ["250 Hz", "500 Hz", "1 kHz", "2 kHz", "4 kHz", "8 kHz"],
                "Threshold (dB HL)": thresholds,
                "Applied Gain (dB)": [
                    round(float(np.interp(np.log2(frequency), np.log2(result.frequencies[1:]), result.audiogram_gain_db[1:])), 1)
                    for frequency in AUDIOGRAM_HZ
                ],
            })
            ui.data_table(data=band_df, row_id="Frequency", key="table_band_gains")
    with right:
        with st.container(border=True):
            st.markdown('<p class="instrument-index">02 // SPECTRAL AND AUDIOGRAM TELEMETRY</p>', unsafe_allow_html=True)
            fig = render_signal_telemetry(result, thresholds, sr)
            st.plotly_chart(fig, width="stretch", key="plot_signal_telemetry")
            st.caption(
                "SNR is measured against known clean/noise references for controlled mixes and estimated from frame activity for natural recordings."
            )

elif selected_view == NAV_OPTIONS[1]:
    monthly_volume = st.session_state.get("input_monthly_volume", 180)
    traditional_cost = st.session_state.get("input_traditional_cost", 4500)
    auriq_cost = st.session_state.get("input_auriq_cost", 900)
    retention_lift = st.session_state.get("input_retention_lift", 12)
    retained_value = st.session_state.get("input_retained_value", 650)
    annual_patients = monthly_volume * 12
    unit_delta = traditional_cost - auriq_cost
    retained_patients = annual_patients * retention_lift / 100
    annual_value = annual_patients * unit_delta + retained_patients * retained_value
    render_metric_row(
        [
            ("Annual Patients Screened", f"{annual_patients:,}", "Monthly volume × 12", "12 months"),
            ("Per-Patient Cost Delta", f"${unit_delta:,.0f}", "Traditional less Auriq pathway", "Per patient"),
            ("Annual Clinic Value", f"${annual_value:,.0f}", "Savings + retention", "Illustrative"),
            ("12-Month Retention Lift", f"{retained_patients:,.0f}", "Additional retained patients", f"{retention_lift}% lift"),
        ],
        "impact",
    )
    left, right = st.columns([1.0, 1.4], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Unit-Economics Calibration")
            monthly_volume = ui.number_input("Monthly clinic volume", value=180, min_value=10, max_value=5000, step=10, key="input_monthly_volume")
            traditional_cost = ui.number_input("Traditional device benchmark ($)", value=4500, min_value=500, max_value=15000, step=250, key="input_traditional_cost")
            auriq_cost = ui.number_input("Auriq screening pathway cost ($)", value=900, min_value=0, max_value=5000, step=100, key="input_auriq_cost")
            retention_lift = ui.number_input("12-month retention lift (%)", value=12, min_value=0, max_value=40, step=1, key="input_retention_lift")
            retained_value = ui.number_input("Annual value per retained patient ($)", value=650, min_value=0, max_value=10000, step=50, key="input_retained_value")
    annual_patients = monthly_volume * 12
    unit_delta = traditional_cost - auriq_cost
    retained_patients = annual_patients * retention_lift / 100
    annual_value = annual_patients * unit_delta + retained_patients * retained_value
    months = np.arange(1, 13)
    roi_projection_df = pd.DataFrame({
        "Month": months,
        "Patients screened": [monthly_volume] * 12,
        "Hardware savings ($)": [monthly_volume * unit_delta] * 12,
        "Retained patients (cumulative)": np.round(monthly_volume * months * retention_lift / 100, 1),
        "Clinic value (cumulative $)": np.round(monthly_volume * months * (unit_delta + retention_lift/100*retained_value), 2),
    })
    roi_table_df = roi_projection_df.rename(columns={
        "Patients screened": "Patients",
        "Hardware savings ($)": "Save / mo",
        "Retained patients (cumulative)": "Retained",
        "Clinic value (cumulative $)": "Value",
    })[["Month", "Save / mo", "Retained", "Value"]]
    with right:
        ui.card(
            "Executive Insight",
            f"At {monthly_volume:,} screenings per month, the modeled 12-month cohort reaches {annual_patients:,} patients. The per-patient hardware delta is ${unit_delta:,.0f}; projected annual value is ${annual_value:,.0f} under the current assumptions.",
            "Scenario model only. It does not predict reimbursement or clinical outcomes.",
            key="card_executive_insight",
        )
        st.markdown("#### 12-Month Scaling Schedule")
        roi_fig = go.Figure()
        roi_fig.add_trace(go.Scatter(x=roi_projection_df["Month"], y=roi_projection_df["Clinic value (cumulative $)"], name="Cumulative modeled value", mode="lines+markers", line=dict(color="#14B8A6", width=2.5), fill="tozeroy", fillcolor="rgba(20,184,166,.10)"))
        roi_fig.add_trace(go.Bar(x=roi_projection_df["Month"], y=roi_projection_df["Hardware savings ($)"], name="Monthly hardware savings", marker_color="rgba(245,158,11,.48)", yaxis="y2"))
        roi_fig.update_layout(height=350, template="plotly_dark", paper_bgcolor="#1E2126", plot_bgcolor="#1E2126", font=dict(family="IBM Plex Sans",color="#D1D5DB"), margin=dict(l=34,r=40,t=72,b=34), xaxis_title="Month", yaxis=dict(title="Cumulative value ($)",gridcolor="rgba(156,163,175,.14)"), yaxis2=dict(title="Monthly savings ($)",overlaying="y",side="right",showgrid=False), legend=dict(orientation="h",yanchor="bottom",y=1.10,xanchor="left",x=0), barmode="overlay")
        st.plotly_chart(roi_fig, width="stretch", key="plot_roi_projection")
        ui.data_table(data=roi_table_df, row_id="Month", key="table_roi_projection")

elif selected_view == NAV_OPTIONS[2]:
    if "listener_history" not in st.session_state:
        st.session_state.listener_history = load_study_history()
    disk_history = load_study_history()
    if len(disk_history) >= len(st.session_state.listener_history):
        st.session_state.listener_history = disk_history
    history = st.session_state.listener_history.copy()
    if st.session_state.get("listener_flash"):
        st.success(st.session_state.pop("listener_flash"))
    scored = history.dropna(subset=["raw_word_score", "enhanced_word_score"]).copy()
    n_trials = len(history)
    preference_rate = 100 * (history["preferred_audio"] == "Auriq").mean() if n_trials else 0
    raw_accuracy = pd.to_numeric(scored["raw_word_score"], errors="coerce").mean() if len(scored) else 0
    auriq_accuracy = pd.to_numeric(scored["enhanced_word_score"], errors="coerce").mean() if len(scored) else 0
    recognition_lift = auriq_accuracy - raw_accuracy if len(scored) else 0
    render_metric_row(
        [
            ("Blinded Trials Logged", f"{n_trials}", "Saved locally", "A/B"),
            ("Auriq Preference Rate", f"{preference_rate:.0f}%", "Among saved trials", "Listener choice"),
            ("Target-Word Recognition Lift", f"{recognition_lift:+.1f} pts", "Mean Auriq minus raw WRS", "Matched target phrase"),
            ("Raw Baseline Accuracy", f"{raw_accuracy:.1f}%", "Mean raw word score", "Reference phrase"),
        ],
        "study",
    )
    left, right = st.columns([1.05, 1.35], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Blinded A/B Trial")
            st.caption("Clip order is randomized; audio labels do not reveal raw or enhanced identity.")
            signature = hashlib.sha256(
                result.input_signal.tobytes() + result.output.tobytes() + input_name.encode("utf-8")
            ).hexdigest()
            if "listener_trial" not in st.session_state or st.session_state.listener_trial["signature"] != signature:
                st.session_state.listener_trial = new_study_trial(signature)
            trial = st.session_state.listener_trial
            already_saved = bool((history["trial_id"] == trial["id"]).any()) if n_trials else False
            if ui.button(label="Randomize New Trial", variant="outline", key="btn_randomize_trial"):
                st.session_state.listener_trial = new_study_trial(signature)
                st.rerun()
            clip_a = result.output if trial["mapping"]["A"] == "enhanced" else result.input_signal
            clip_b = result.output if trial["mapping"]["B"] == "enhanced" else result.input_signal
            clip_col_a, clip_col_b = st.columns(2)
            with clip_col_a:
                st.markdown("**Clip A**")
                st.audio(wav_bytes(clip_a, sr), format="audio/wav")
            with clip_col_b:
                st.markdown("**Clip B**")
                st.audio(wav_bytes(clip_b, sr), format="audio/wav")
            if source == "Synthetic speech in noise" and not target_text:
                st.caption("Built-in speech-like demo has no lexical ground truth; choose a real-voice prompt for word scoring.")
            target_phrase = ui.input(
                "Target phrase for scoring",
                value=target_text,
                key="input_listener_target_phrase",
            ) or ""
            transcript_col_a, transcript_col_b = st.columns(2)
            with transcript_col_a:
                transcript_a = ui.input("Words heard in Clip A", value="", key="input_listener_transcript") or ""
            with transcript_col_b:
                transcript_b = ui.input("Words heard in Clip B", value="", key="input_listener_transcript_b") or ""
            choice = ui.select(
                "Clip preference",
                ["Clip A", "Clip B", "No difference"],
                value="No difference",
                key="select_listener_choice",
            )
            rating_col_a, rating_col_b = st.columns(2)
            with rating_col_a:
                rating_a = st.slider("Clip A clarity (1–5)", 1, 5, 3, key="slider_listener_rating_a")
            with rating_col_b:
                rating_b = st.slider("Clip B clarity (1–5)", 1, 5, 3, key="slider_listener_rating_b")
            if ui.button(
                label="Record Trial",
                variant="default",
                key="btn_log_trial",
                disabled=already_saved,
            ):
                score_a = word_recognition_score(target_phrase, transcript_a)
                score_b = word_recognition_score(target_phrase, transcript_b)
                raw_score = score_a if trial["mapping"]["A"] == "raw" else score_b
                enhanced_score = score_a if trial["mapping"]["A"] == "enhanced" else score_b
                raw_rating = rating_a if trial["mapping"]["A"] == "raw" else rating_b
                enhanced_rating = rating_a if trial["mapping"]["A"] == "enhanced" else rating_b
                if choice == "No difference":
                    preference = "No difference"
                else:
                    selected_clip = choice[-1]
                    preference = "Auriq" if trial["mapping"][selected_clip] == "enhanced" else "Raw"
                improvement = (
                    round(enhanced_score - raw_score, 1)
                    if raw_score is not None and enhanced_score is not None
                    else np.nan
                )
                new_row = pd.DataFrame([{
                    "trial_id": trial["id"],
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "preferred_audio": preference,
                    "raw_clarity_rating": raw_rating,
                    "auriq_clarity_rating": enhanced_rating,
                    "raw_word_score": raw_score,
                    "enhanced_word_score": enhanced_score,
                    "improvement_points": improvement,
                    "target_word_count": len(target_phrase.split()),
                }])
                history = pd.concat([history, new_row], ignore_index=True)
                st.session_state.listener_history = history
                try:
                    history[STUDY_COLUMNS].to_csv(STUDY_CSV, index=False)
                    st.session_state["listener_flash"] = "Trial recorded. Scores saved to the local anonymized study log."
                    st.toast("Blind listener trial submitted")
                except OSError:
                    st.session_state["listener_flash"] = "Trial recorded for this session; the local study file could not be written here."
                    st.toast("Trial saved for this session")
                st.rerun()
    with right:
        with st.container(border=True):
            st.subheader("Cumulative Study Log")
            if len(history):
                history_table = pd.DataFrame({
                    "Trial": history["trial_id"].astype(str),
                    "Date": pd.to_datetime(history["timestamp_utc"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d"),
                    "Preferred": history["preferred_audio"],
                    "Raw WRS": pd.to_numeric(history["raw_word_score"], errors="coerce"),
                    "Auriq WRS": pd.to_numeric(history["enhanced_word_score"], errors="coerce"),
                    "Lift (pts)": pd.to_numeric(history["improvement_points"], errors="coerce"),
                })
                ui.data_table(data=history_table, row_id="Trial", key="table_listener_trials")
                st.download_button(
                    "Export Study CSV",
                    history.to_csv(index=False).encode("utf-8"),
                    file_name="auriq_listener_study.csv",
                    mime="text/csv",
                    key="download_study_csv",
                )
                if len(scored):
                    chart_df = scored[["raw_word_score", "enhanced_word_score"]].apply(pd.to_numeric).copy()
                    chart_df.columns = ["Raw WRS", "Auriq WRS"]
                    chart_df["Trial"] = np.arange(1, len(chart_df) + 1)
                    chart_df["Cumulative Raw WRS"] = chart_df["Raw WRS"].expanding().mean()
                    chart_df["Cumulative Auriq WRS"] = chart_df["Auriq WRS"].expanding().mean()
                    study_fig = go.Figure()
                    study_fig.add_trace(go.Scatter(x=chart_df["Trial"], y=chart_df["Cumulative Raw WRS"], name="Raw", mode="lines+markers", line=dict(color="#9CA3AF", width=2)))
                    study_fig.add_trace(go.Scatter(x=chart_df["Trial"], y=chart_df["Cumulative Auriq WRS"], name="Auriq enhanced", mode="lines+markers", line=dict(color="#F59E0B", width=2)))
                    study_fig.update_layout(height=300, template="plotly_dark", paper_bgcolor="#1E2126", plot_bgcolor="#1E2126", font=dict(family="IBM Plex Sans", color="#D1D5DB"), margin=dict(l=35, r=24, t=60, b=34), xaxis_title="Scored trial", yaxis_title="Word recognition score (%)", legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0), yaxis=dict(range=[0, 100], gridcolor="rgba(156,163,175,.14)"))
                    st.plotly_chart(study_fig, width="stretch", key="plot_study_word_recognition")
            else:
                ui.card(
                    "No Trials Yet",
                    "Save a blinded A/B response to start the cumulative word-recognition record.",
                    "Only preference ratings and recognition scores are persisted; transcript text is not stored.",
                    key="card_empty_study",
                )
            st.caption("Informal listener exercise; results are participant-entered and not independently verified.")
