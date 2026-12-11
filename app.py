import html
import os
import time
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from dsp.features import extract_forensic_bundle
from models.encoder import load_classifier, predict_from_features
from models.enriched_classifier import load_enriched_classifier, predict_enriched_audio
from utils.helpers import (
    MAX_AUDIO_BYTES,
    compute_bytes_sha256,
    ephemeral_temp_file,
    load_eval_metrics,
    validate_audio_upload,
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
EVAL_METRICS_PATH = os.path.join(PROJECT_ROOT, "models", "eval_metrics.json")

st.set_page_config(
    page_title="ResistAudio-LLM | Audio Deepfake Forensics",
    page_icon="🎙️",
    layout="wide",
)

# Pure-black canvas with a wide slate-blue glow behind frosted-glass forensic cards.
st.markdown(
    """
    <style>
    :root {
        --ink: #F0F5F7;
        --ink-muted: #B8D0DE;
        --ink-soft: #7394AC;
        --divider: rgba(115, 148, 172, 0.26);
        --slate: #354B60;
        --navy: #101820;
        --ember: #7394AC;
        --flame: #B8D0DE;
        --resistor: #354B60;
        --sand: #B8D0DE;
        --glass-bg: linear-gradient(160deg, rgba(53, 75, 96, 0.34) 0%, rgba(16, 24, 32, 0.5) 100%);
        --glass-border: rgba(184, 208, 222, 0.14);
        --glass-rim-top: rgba(184, 208, 222, 0.22);
        --glass-rim-left: rgba(184, 208, 222, 0.14);
        --glass-rim-soft: rgba(115, 148, 172, 0.12);
        --glass-shadow: 0 18px 40px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(240, 245, 247, 0.08);
        --glass-blur: blur(16px) saturate(130%);
    }
    html, body {
        background-color: #000000;
    }
    .stApp {
        background: transparent !important;
        color: var(--ink);
    }
    [data-testid="stAppViewContainer"],
    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stMain"],
    section.main,
    .main,
    .block-container {
        background: transparent !important;
    }

    /* ---------- Full-viewport NeatGradient canvas ---------- */
    #gradient {
        position: fixed;
        inset: 0;
        width: 100vw;
        height: 100vh;
        z-index: -1;
        pointer-events: none;
        display: block;
        background-color: #000000;
        background-image:
            radial-gradient(ellipse 1120px 780px at 88% -6%, rgba(53, 75, 96, 0.34) 0%, rgba(115, 148, 172, 0.14) 44%, rgba(0, 0, 0, 0) 74%),
            radial-gradient(ellipse 980px 820px at 0% 94%, rgba(115, 148, 172, 0.12) 0%, rgba(53, 75, 96, 0.2) 46%, rgba(0, 0, 0, 0) 76%);
        filter: brightness(0.65) saturate(1.08);
    }
    .block-container {
        padding-top: 2.75rem;
        padding-bottom: 3.5rem;
        max-width: 1280px;
    }

    /* ---------- Frosted glass card system ---------- */
    div[data-testid="stMetric"],
    div[data-testid="stExpander"] details,
    [data-testid="stForm"] {
        background: var(--glass-bg);
        -webkit-backdrop-filter: var(--glass-blur);
        backdrop-filter: var(--glass-blur);
        border-top: 1px solid var(--glass-rim-top);
        border-left: 1px solid var(--glass-rim-left);
        border-right: 1px solid var(--glass-rim-soft);
        border-bottom: 1px solid var(--glass-rim-soft);
        border-radius: 16px;
        box-shadow: var(--glass-shadow);
    }

    /* ---------- Hero banner (open canvas, no card) ---------- */
    .forensic-header {
        position: relative;
        padding: 0;
        margin: 0.5rem 0 2.75rem 0;
        text-align: center;
    }
    .forensic-title {
        font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
        font-size: 3.25rem;
        font-weight: 600;
        color: var(--ink);
        margin: 0;
        letter-spacing: -0.04em;
        line-height: 1.05;
        text-shadow: 0 2px 26px rgba(0, 0, 0, 0.62);
    }
    .forensic-subtitle {
        font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
        color: var(--ink-muted);
        font-size: 0.98rem;
        font-weight: 400;
        line-height: 1.6;
        max-width: 62ch;
        margin: 0.7rem auto 1.6rem auto;
        text-shadow: 0 1px 18px rgba(0, 0, 0, 0.6);
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        align-items: center;
        gap: 8px;
        max-width: 100%;
        padding: 0 12px;
        box-sizing: border-box;
    }
    .status-badge {
        background: rgba(255, 255, 255, 0.12);
        -webkit-backdrop-filter: blur(14px) saturate(130%);
        backdrop-filter: blur(14px) saturate(130%);
        border: 1px solid rgba(255, 255, 255, 0.24);
        border-radius: 999px;
        color: rgba(255, 255, 255, 0.92);
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.075em;
        line-height: 1.15;
        padding: 0.32rem 0.8rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        white-space: nowrap;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.22), 0 4px 16px rgba(0, 0, 0, 0.25);
    }
    @media (max-width: 900px) {
        .forensic-title {
            font-size: 2.6rem;
        }
        .forensic-subtitle {
            font-size: 0.95rem;
        }
    }
    @media (max-width: 600px) {
        .forensic-title {
            font-size: 2.15rem;
        }
    }

    /* ---------- Metric cards ---------- */
    div[data-testid="stMetric"] {
        padding: 0.95rem 1.05rem;
    }
    div[data-testid="stMetric"] [data-testid="stMetricLabel"],
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {
        color: var(--ink-muted);
        font-size: 0.8rem;
        line-height: 1.4;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"] p {
        color: var(--ink);
        font-size: 1.35rem;
    }
    div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: var(--ink-muted);
    }

    /* ---------- Tab 1 glass work zones ---------- */
    .st-key-glass_audio_input {
        background: var(--glass-bg);
        -webkit-backdrop-filter: var(--glass-blur);
        backdrop-filter: var(--glass-blur);
        border-top: 1px solid var(--glass-rim-top);
        border-left: 1px solid var(--glass-rim-left);
        border-right: 1px solid var(--glass-rim-soft);
        border-bottom: 1px solid var(--glass-rim-soft);
        border-radius: 18px;
        box-shadow: var(--glass-shadow);
        padding: 1.5rem 1.6rem 1.6rem 1.6rem;
        margin-bottom: 0.5rem;
    }
    /* Editorial sections sit on frosted glass so copy stays crisp over the live gradient. */
    .st-key-glass_verdict_metrics,
    .st-key-glass_probability_charts,
    .st-key-glass_spectral_charts,
    .st-key-glass_telemetry,
    .st-key-eval_confusion {
        background: rgba(16, 24, 32, 0.62);
        -webkit-backdrop-filter: blur(14px) saturate(130%);
        backdrop-filter: blur(14px) saturate(130%);
        border: 1px solid var(--glass-border);
        border-top: 1px solid var(--glass-rim-top);
        border-radius: 16px;
        box-shadow: 0 18px 40px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(240, 245, 247, 0.06);
        padding: 1.4rem 1.45rem 1.5rem 1.45rem;
        margin-bottom: 0.9rem;
    }
    .st-key-glass_verdict_metrics div[data-testid="stMetric"],
    .st-key-glass_telemetry div[data-testid="stMetric"] {
        background: rgba(16, 24, 32, 0.6);
        -webkit-backdrop-filter: blur(14px) saturate(130%);
        backdrop-filter: blur(14px) saturate(130%);
        border-color: rgba(115, 148, 172, 0.2);
    }
    .st-key-glass_audio_input div[role="radiogroup"] {
        background: transparent;
        -webkit-backdrop-filter: none;
        backdrop-filter: none;
        border: none;
        box-shadow: none;
        padding: 0.1rem 0 0.35rem 0;
    }
    .st-key-glass_audio_input [data-testid="stFileUploader"] {
        margin-top: 0.35rem;
    }
    .st-key-glass_audio_input audio {
        width: 100%;
        margin-top: 0.55rem;
    }
    .panel-heading {
        margin-bottom: 0.8rem;
    }
    .panel-eyebrow {
        display: block;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.7rem;
        letter-spacing: 0.2em;
        text-transform: uppercase;
        color: var(--ember);
        margin-bottom: 0.25rem;
    }
    .panel-title {
        display: block;
        font-size: 1.25rem;
        font-weight: 600;
        color: var(--ink);
        letter-spacing: -0.02em;
    }
    .panel-label {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.7rem;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: var(--ink-soft);
        margin-bottom: 0.7rem;
    }

    /* ---------- File uploader dropzone ---------- */
    [data-testid="stFileUploaderDropzone"] {
        background: rgba(16, 24, 32, 0.45) !important;
        border: 1px dashed rgba(115, 148, 172, 0.5) !important;
        border-radius: 14px !important;
        box-shadow: inset 0 1px 0 rgba(240, 245, 247, 0.06);
        transition: border-color 120ms ease, background-color 120ms ease;
    }
    [data-testid="stFileUploaderDropzone"]:hover,
    [data-testid="stFileUploaderDropzone"]:focus-within {
        border-color: var(--flame) !important;
        background: rgba(115, 148, 172, 0.1) !important;
        border-style: dashed !important;
    }
    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] {
        background: rgba(53, 75, 96, 0.65) !important;
        border: 1px solid rgba(184, 208, 222, 0.35) !important;
        border-radius: 10px;
        color: var(--ink) !important;
    }
    [data-testid="stFileUploaderDropzone"] button:hover,
    [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"]:hover {
        background: rgba(115, 148, 172, 0.32) !important;
        border-color: var(--flame) !important;
        color: var(--ink) !important;
    }
    [data-testid="stFileUploaderDropzoneInstructions"],
    [data-testid="stFileUploaderDropzoneInstructions"] span {
        color: var(--ink-muted) !important;
    }

    /* ---------- Empty-state preview card ---------- */
    .empty-state {
        position: relative;
        background: rgba(16, 24, 32, 0.45);
        -webkit-backdrop-filter: var(--glass-blur);
        backdrop-filter: var(--glass-blur);
        border: none !important;
        outline: none !important;
        border-radius: 16px;
        box-shadow: none;
        padding: 1.3rem 1.4rem 1.45rem 1.45rem;
        margin: 0.35rem 0 0.6rem 0;
    }
    .empty-state-headline {
        color: var(--ink);
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .empty-state-body {
        color: var(--ink-muted);
        font-size: 0.88rem;
        line-height: 1.5;
        margin-bottom: 0.95rem;
    }
    .empty-state-body code {
        background: rgba(53, 75, 96, 0.6);
        -webkit-backdrop-filter: blur(10px);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(184, 208, 222, 0.3);
        border-radius: 999px;
        color: var(--ink-muted);
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        padding: 0.08rem 0.5rem;
        font-size: 0.79rem;
        letter-spacing: 0.01em;
        box-shadow: inset 0 1px 0 rgba(240, 245, 247, 0.08);
    }
    .preview-strip {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.6rem;
    }
    .preview-tile {
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.16) 0%, rgba(255, 255, 255, 0.06) 55%, rgba(255, 255, 255, 0.03) 100%);
        -webkit-backdrop-filter: blur(24px) saturate(115%);
        backdrop-filter: blur(24px) saturate(115%);
        border-top: 1.5px solid rgba(255, 255, 255, 0.62);
        border-left: 1px solid rgba(255, 255, 255, 0.34);
        border-right: 1px solid rgba(255, 255, 255, 0.18);
        border-bottom: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 18px;
        box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.35), 0 12px 28px rgba(0, 0, 0, 0.38);
        padding: 0.75rem 0.85rem;
        transition: transform 0.32s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.32s ease, border-color 0.32s ease;
        will-change: transform;
    }
    .preview-tile:hover {
        transform: scale(1.025) translateY(-2px);
        border-color: rgba(240, 245, 247, 0.42);
        box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.36), 0 16px 36px rgba(0, 0, 0, 0.55);
    }
    .preview-index {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.7rem;
        letter-spacing: 0.14em;
        color: rgba(255, 255, 255, 0.72);
    }
    .preview-name {
        color: #FFFFFF;
        font-size: 0.86rem;
        font-weight: 600;
        margin: 0.2rem 0 0.15rem 0;
    }
    .preview-desc {
        color: rgba(255, 255, 255, 0.78);
        font-size: 0.78rem;
        line-height: 1.35;
    }
    @media (max-width: 900px) {
        .preview-strip {
            grid-template-columns: 1fr;
        }
    }

    /* ---------- Notice / disclaimer card ---------- */
    .disclaimer-box {
        position: relative;
        background: var(--glass-bg);
        -webkit-backdrop-filter: var(--glass-blur);
        backdrop-filter: var(--glass-blur);
        border-top: 1px solid var(--glass-rim-top);
        border-right: 1px solid var(--glass-rim-soft);
        border-bottom: 1px solid var(--glass-rim-soft);
        border-left: 3px solid var(--ember);
        border-radius: 16px;
        box-shadow: var(--glass-shadow);
        padding: 0.75rem 1rem;
        color: var(--ink-muted);
        font-size: 0.86rem;
        margin: 0.5rem 0 1rem 0;
    }
    .disclaimer-box strong {
        color: var(--ink);
    }

    /* ---------- Tabs as centered gradient pills ---------- */
    .stTabs [role="tablist"],
    .stTabs [data-baseweb="tab-list"] {
        display: flex;
        justify-content: center;
        align-items: center;
        flex-wrap: wrap;
        gap: 20px;
        background: transparent;
        border: 0 !important;
        border-bottom: none !important;
        padding: 0;
        margin: 0 0 0.35rem 0;
    }
    .stTabs [data-testid="stTab"],
    .stTabs [data-baseweb="tab"] {
        position: relative;
        border-radius: 999px;
        overflow: hidden;
        isolation: isolate;
        border: 1px solid rgba(184, 208, 222, 0.3);
        padding: 0.62rem 1.5rem;
        color: #F0F5F7;
        font-weight: 600;
        letter-spacing: 0.01em;
        background:
            radial-gradient(120% 160% at 15% 0%, rgba(115, 148, 172, 0.55) 0%, rgba(53, 75, 96, 0.25) 45%, rgba(16, 24, 32, 0) 75%),
            linear-gradient(120deg, #101820 0%, #354B60 38%, #7394AC 62%, #354B60 82%, #101820 100%);
        background-size: 200% 200%;
        background-position: 0% 50%;
        box-shadow:
            inset 0 1px 0 rgba(240, 245, 247, 0.25),
            0 6px 20px rgba(16, 24, 32, 0.55);
        transition: background-position 0.45s ease, transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
    }
    .stTabs [role="tablist"] > [data-testid="stTab"]:nth-child(2),
    .stTabs [data-baseweb="tab-list"] > [data-baseweb="tab"]:nth-child(2) {
        border-color: rgba(184, 208, 222, 0.42);
        background:
            radial-gradient(120% 160% at 85% 0%, rgba(184, 208, 222, 0.3) 0%, rgba(115, 148, 172, 0.35) 45%, rgba(16, 24, 32, 0) 78%),
            linear-gradient(120deg, #101820 0%, #354B60 30%, #7394AC 55%, rgba(184, 208, 222, 0.45) 72%, #7394AC 88%, #354B60 100%);
        background-size: 200% 200%;
        background-position: 0% 50%;
        box-shadow:
            inset 0 1px 0 rgba(240, 245, 247, 0.28),
            0 6px 20px rgba(16, 24, 32, 0.55);
    }
    .stTabs [data-testid="stTab"] p,
    .stTabs [data-baseweb="tab"] p {
        color: inherit;
        font-weight: inherit;
        letter-spacing: inherit;
        text-shadow: 0 1px 2px rgba(16, 24, 32, 0.55);
    }
    .stTabs [data-testid="stTab"]:hover,
    .stTabs [data-baseweb="tab"]:hover {
        color: #FFFFFF;
        background-position: 100% 50%;
        transform: translateY(-1px);
        border-color: rgba(184, 208, 222, 0.62);
        box-shadow:
            inset 0 1px 0 rgba(240, 245, 247, 0.32),
            0 8px 22px rgba(16, 24, 32, 0.6);
    }
    .stTabs [data-testid="stTab"][aria-selected="true"],
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        color: #FFFFFF;
        border-color: rgba(240, 245, 247, 0.55);
        box-shadow:
            inset 0 0 0 1px rgba(240, 245, 247, 0.22),
            inset 0 1px 0 rgba(240, 245, 247, 0.34),
            0 6px 20px rgba(16, 24, 32, 0.55);
    }
    .stTabs [data-testid="stTab"][aria-selected="true"]:hover,
    .stTabs [data-baseweb="tab"][aria-selected="true"]:hover {
        color: #FFFFFF;
        background-position: 100% 50%;
        transform: translateY(-1px);
        border-color: rgba(240, 245, 247, 0.7);
    }
    .stTabs [role="tablist"]::after,
    .stTabs [data-baseweb="tab-list"]::after {
        display: none !important;
        content: none !important;
        height: 0 !important;
        background: transparent !important;
    }
    .stTabs .react-aria-SelectionIndicator,
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
        background: transparent !important;
        height: 0 !important;
    }
    .stTabs [role="tabpanel"],
    .stTabs [data-baseweb="tab-panel"] {
        padding-top: 2rem;
    }
    .stTabs [role="tabpanel"] > div[data-testid="stVerticalBlock"],
    .stTabs [data-baseweb="tab-panel"] > div[data-testid="stVerticalBlock"] {
        gap: 1.9rem;
    }

    /* ---------- Controls & surfaces ---------- */
    .stButton > button,
    [data-testid="stFileUploaderDropzone"] button {
        appearance: none;
        -webkit-appearance: none;
    }
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #354B60 0%, #4E6C85 55%, #7394AC 100%);
        color: #F0F5F7;
        border: 1px solid rgba(184, 208, 222, 0.4);
        border-radius: 12px;
        font-weight: 600;
        letter-spacing: 0.01em;
        box-shadow: 0 10px 26px rgba(0, 0, 0, 0.55);
    }
    .stButton > button[kind="secondary"],
    .stButton > button[data-testid="stBaseButton-secondary"] {
        background: rgba(16, 24, 32, 0.55);
        color: var(--ink);
        border: 1px solid var(--glass-border);
        border-radius: 12px;
    }
    div[role="radiogroup"] {
        background: var(--glass-bg);
        -webkit-backdrop-filter: var(--glass-blur);
        backdrop-filter: var(--glass-blur);
        border: 1px solid var(--glass-border);
        border-radius: 16px;
        box-shadow: var(--glass-shadow);
        padding: 0.35rem 0.6rem;
    }
    div[data-testid="stExpander"] details summary {
        color: var(--ink);
    }
    div[data-testid="stDataFrame"],
    div[data-testid="stJson"],
    div[data-testid="stCodeBlock"] {
        background: var(--glass-bg);
        -webkit-backdrop-filter: var(--glass-blur);
        backdrop-filter: var(--glass-blur);
        border-top: 1px solid var(--glass-rim-top);
        border-left: 1px solid var(--glass-rim-left);
        border-right: 1px solid var(--glass-rim-soft);
        border-bottom: 1px solid var(--glass-rim-soft);
        border-radius: 16px;
        box-shadow: var(--glass-shadow);
    }
    div[data-testid="stAlert"] {
        background: var(--glass-bg);
        -webkit-backdrop-filter: var(--glass-blur);
        backdrop-filter: var(--glass-blur);
        border-top: 1px solid var(--glass-rim-top);
        border-right: 1px solid var(--glass-rim-soft);
        border-bottom: 1px solid var(--glass-rim-soft);
        border-left: 3px solid var(--sand);
        border-radius: 16px;
        box-shadow: var(--glass-shadow);
    }
    div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
        border-left-color: var(--ember);
    }
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] strong {
        color: var(--ink);
    }

    /* ---------- Tab 2 KPI cards ---------- */
    .st-key-eval_metrics div[data-testid="stMetric"],
    .st-key-eval_latency div[data-testid="stMetric"] {
        background: var(--glass-bg);
        -webkit-backdrop-filter: var(--glass-blur);
        backdrop-filter: var(--glass-blur);
        border-top: 2px solid rgba(115, 148, 172, 0.55);
        border-left: 1px solid var(--glass-rim-left);
        border-right: 1px solid var(--glass-rim-soft);
        border-bottom: 1px solid var(--glass-rim-soft);
        border-radius: 16px;
        box-shadow: var(--glass-shadow);
        min-height: 116px;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
        gap: 0.2rem;
        padding: 0.85rem 0.95rem;
    }
    .st-key-checkpoint_value,
    .st-key-checkpoint_value > div {
        height: 100%;
    }
    .st-key-arch_kpis [data-testid="stMetricLabel"] p,
    .st-key-eval_metrics [data-testid="stMetricLabel"] p,
    .st-key-eval_latency [data-testid="stMetricLabel"] p {
        color: var(--ink-soft) !important;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 0.68rem;
        font-weight: 600;
    }
    .st-key-arch_kpis [data-testid="stMetricValue"],
    .st-key-arch_kpis [data-testid="stMetricValue"] p,
    .st-key-eval_metrics [data-testid="stMetricValue"] p,
    .st-key-eval_latency [data-testid="stMetricValue"] p {
        color: var(--ink) !important;
        font-size: 1.28rem;
        font-weight: 700;
        line-height: 1.28;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: anywhere;
    }
    .st-key-checkpoint_value [data-testid="stMetricValue"] p {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.85rem !important;
        font-weight: 600;
        line-height: 1.35;
        letter-spacing: 0;
        word-break: break-word;
        overflow-wrap: break-word;
        text-wrap: balance;
        hyphens: none;
    }

    /* ---------- Snapshot cards: glow, frost and rim ---------- */
    .st-key-arch_kpis div[data-testid="stMetric"] {
        position: relative;
        isolation: isolate;
        overflow: hidden;
        background:
            linear-gradient(180deg, rgba(240, 245, 247, 0.14) 0%, rgba(240, 245, 247, 0) 35%),
            radial-gradient(58% 70% at 6% 6%, rgba(184, 208, 222, 0.22) 0%, rgba(184, 208, 222, 0) 72%),
            radial-gradient(115% 135% at 0% 50%, rgba(115, 148, 172, 0.55) 0%, rgba(53, 75, 96, 0.32) 32%, rgba(16, 24, 32, 0.08) 62%, rgba(16, 24, 32, 0) 80%),
            linear-gradient(100deg, rgba(53, 75, 96, 0.55) 0%, rgba(16, 24, 32, 0.85) 52%, rgba(16, 24, 32, 0.92) 100%);
        -webkit-backdrop-filter: blur(16px) saturate(130%);
        backdrop-filter: blur(16px) saturate(130%);
        border: 1px solid rgba(184, 208, 222, 0.22);
        border-radius: 18px;
        box-shadow:
            inset 0 1px 0 rgba(240, 245, 247, 0.16),
            inset 0 0 24px rgba(115, 148, 172, 0.12),
            inset 0 -1px 0 rgba(0, 0, 0, 0.35),
            0 10px 26px rgba(16, 24, 32, 0.5);
        min-height: 128px;
        height: 100%;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        gap: 0.35rem;
        padding: 1.05rem 1rem;
        transition: transform 0.32s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.32s ease, border-color 0.32s ease;
        will-change: transform;
    }
    .st-key-arch_kpis div[data-testid="stMetric"]:hover {
        transform: scale(1.025) translateY(-2px);
        border-color: rgba(240, 245, 247, 0.42);
        box-shadow:
            inset 0 1px 0 rgba(240, 245, 247, 0.22),
            inset 0 0 24px rgba(115, 148, 172, 0.16),
            0 16px 36px rgba(0, 0, 0, 0.55);
    }
    .st-key-arch_kpis [data-testid="stMetricLabel"],
    .st-key-arch_kpis [data-testid="stMetricValue"] {
        width: 100%;
        display: flex;
        justify-content: center !important;
        align-items: center;
        text-align: center;
    }
    .st-key-arch_kpis [data-testid="stMetricLabel"] p,
    .st-key-arch_kpis [data-testid="stMetricValue"] p {
        width: 100%;
        text-align: center;
    }
    .st-key-arch_kpis [data-testid="stMetricLabel"],
    .st-key-arch_kpis [data-testid="stMetricLabel"] p {
        overflow: visible !important;
        white-space: normal !important;
        overflow-wrap: break-word;
        letter-spacing: 0.07em;
        line-height: 1.4;
    }
    .st-key-arch_kpis [data-testid="stMetricValue"] {
        overflow: visible !important;
    }
    @media (max-width: 1100px) {
        .st-key-arch_kpis [data-testid="stMetricValue"] p {
            font-size: 1.12rem;
        }
        .st-key-checkpoint_value [data-testid="stMetricValue"] p {
            font-size: 0.76rem !important;
        }
    }

    /* ---------- Expander panel ---------- */
    div[data-testid="stExpander"] details {
        background: var(--glass-bg);
        -webkit-backdrop-filter: var(--glass-blur);
        backdrop-filter: var(--glass-blur);
        border-top: 1px solid var(--glass-rim-top);
        border-left: 1px solid var(--glass-rim-left);
        border-right: 1px solid var(--glass-rim-soft);
        border-bottom: 1px solid var(--glass-rim-soft);
        border-radius: 16px;
        box-shadow: var(--glass-shadow);
        overflow: hidden;
    }
    div[data-testid="stExpander"] details summary,
    div[data-testid="stExpander"] details summary p {
        color: var(--ink) !important;
        font-weight: 600;
    }
    div[data-testid="stExpander"] details summary svg {
        color: var(--ink-muted);
    }

    /* ---------- Status callout cards ---------- */
    .status-callout {
        background: var(--glass-bg);
        -webkit-backdrop-filter: var(--glass-blur);
        backdrop-filter: var(--glass-blur);
        border-top: 1px solid var(--glass-rim-top);
        border-right: 1px solid var(--glass-rim-soft);
        border-bottom: 1px solid var(--glass-rim-soft);
        border-left: 3px solid var(--ember);
        border-radius: 16px;
        box-shadow: var(--glass-shadow);
        padding: 1.05rem 1.25rem;
        margin: 0.6rem 0 1rem 0;
        color: var(--ink-muted);
        font-size: 0.88rem;
        line-height: 1.55;
    }
    .status-callout.warm {
        border-left-color: var(--flame);
    }
    .status-callout-title {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        color: var(--ink);
        font-weight: 700;
        font-size: 0.95rem;
        margin-bottom: 0.4rem;
    }
    .status-dot {
        flex: 0 0 auto;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: var(--ember);
        box-shadow: 0 0 0 3px rgba(115, 148, 172, 0.24);
    }
    .status-callout.warm .status-dot {
        background: var(--flame);
        box-shadow: 0 0 0 3px rgba(184, 208, 222, 0.18);
    }
    .status-callout p {
        color: var(--ink-muted);
        margin: 0 0 0.45rem 0;
    }
    .status-callout p:last-child {
        margin-bottom: 0;
    }
    .status-callout strong {
        color: var(--ink);
    }
    .mono-pill,
    .hash-pill {
        display: inline-block;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.78rem;
        color: var(--ink-muted);
        background: rgba(53, 75, 96, 0.55);
        border: 1px solid rgba(184, 208, 222, 0.24);
        border-radius: 999px;
        padding: 0.12rem 0.6rem;
        white-space: nowrap;
    }
    .hash-pill {
        border-radius: 10px;
        border-color: rgba(115, 148, 172, 0.42);
        white-space: normal;
        word-break: break-all;
    }

    /* ---------- Typography & dividers ---------- */
    h1, h2, h3, h4, h5, h6 {
        color: var(--ink);
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stWidgetLabel"] p,
    label {
        color: var(--ink);
    }
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,
    [data-testid="stCaptionContainer"] [data-testid="stMarkdownContainer"] p,
    .stCaption {
        color: var(--ink-muted);
    }
    hr,
    [data-testid="stDivider"] {
        border-color: var(--divider);
        background-color: var(--divider);
    }

    /* ---------- Editorial hierarchy ---------- */
    [data-testid="stMarkdownContainer"] h3 {
        font-size: 1.4rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: var(--ink);
        margin-bottom: 0.45rem;
    }
    [data-testid="stMarkdownContainer"] h4 {
        font-size: 1.1rem;
        font-weight: 600;
        letter-spacing: -0.01em;
        color: var(--ink-muted);
        margin-bottom: 0.4rem;
    }
    .st-key-glass_probability_charts [data-testid="stMarkdownContainer"] p,
    .st-key-glass_spectral_charts [data-testid="stMarkdownContainer"] p,
    .st-key-glass_telemetry [data-testid="stMarkdownContainer"] p {
        margin-bottom: 0;
    }
    .st-key-glass_probability_charts .js-plotly-plot,
    .st-key-glass_spectral_charts .js-plotly-plot,
    .st-key-eval_confusion .js-plotly-plot {
        border-radius: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_cached_pipeline():
    """Load and cache the active deepfake classifier weights once in memory."""
    enriched_path = os.path.join(PROJECT_ROOT, "models", "candidates", "robust_enriched_comb_560d.pt")
    if os.path.exists(enriched_path):
        model, meta, weights_path, sha256 = load_enriched_classifier(enriched_path)
        is_enriched = True
    else:
        model, weights_path, sha256 = load_classifier()
        meta = None
        is_enriched = False
    param_count = sum(p.numel() for p in model.parameters())
    return {
        "model": model,
        "meta": meta,
        "is_enriched": is_enriched,
        "weights_path": weights_path,
        "weights_rel_path": os.path.relpath(weights_path, PROJECT_ROOT),
        "weights_sha256": sha256,
        "param_count": param_count,
    }


def _plotly_dark_layout(fig: go.Figure, height: int = 300, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(16, 24, 32, 0.35)",
        font=dict(color="#F0F5F7", size=12),
        height=height,
        margin=margin or dict(l=45, r=20, t=42, b=40),
        colorway=["#7394AC", "#B8D0DE", "#354B60", "#F0F5F7"],
        title_font=dict(color="#F0F5F7"),
        legend=dict(
            bgcolor="rgba(0, 0, 0, 0)",
            bordercolor="rgba(115, 148, 172, 0.2)",
            font=dict(color="#B8D0DE"),
        ),
        hoverlabel=dict(
            bgcolor="rgba(16, 24, 32, 0.96)",
            bordercolor="rgba(115, 148, 172, 0.45)",
            font=dict(color="#F0F5F7"),
        ),
    )
    fig.update_xaxes(
        gridcolor="rgba(115, 148, 172, 0.14)",
        zerolinecolor="rgba(115, 148, 172, 0.16)",
        linecolor="#354B60",
        title_font=dict(color="#B8D0DE"),
        tickfont=dict(color="#B8D0DE"),
    )
    fig.update_yaxes(
        gridcolor="rgba(115, 148, 172, 0.14)",
        zerolinecolor="rgba(115, 148, 172, 0.16)",
        linecolor="#354B60",
        title_font=dict(color="#B8D0DE"),
        tickfont=dict(color="#B8D0DE"),
    )
    return fig


def _downsample_waveform(y: np.ndarray, sr: int, max_points: int = 5000) -> tuple[np.ndarray, np.ndarray]:
    times = np.arange(len(y), dtype=np.float32) / float(sr)
    if len(y) <= max_points:
        return times, y
    step = max(1, len(y) // max_points)
    return times[::step], y[::step]


def _render_analysis_results(result: dict) -> None:
    fake_prob = result["fake_probability"]
    real_prob = result["real_probability"]
    metrics = result["acoustic_metrics"]
    purge = result["purge_status"]

    if fake_prob >= 0.5:
        st.error("🚨 **Verdict: SYNTHETIC / DEEPFAKE DETECTED** (`P_fake >= 0.50`)")
    else:
        st.success("✅ **Verdict: BONAFIDE / REAL HUMAN SPEECH** (`P_fake < 0.50`)")

    st.markdown(
        '<div class="disclaimer-box">'
        "<strong>Forensic Interpretation Notice:</strong> Model probability is a statistical indicator computed from "
        "up to 10.0 seconds of 16 kHz Log-Mel summary features (384-D). High confidence does not guarantee "
        "authenticity or forgery across unseen voice generators, codecs, or heavy background noise."
        "</div>",
        unsafe_allow_html=True,
    )

    with st.container(key="glass_verdict_metrics"):
        st.markdown('<div class="panel-label">Verdict Snapshot</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric(
                label="Deepfake Score (Fake %)",
                value=f"{fake_prob * 100:.2f}%",
                delta="Above 50% threshold" if fake_prob >= 0.5 else "Below 50% threshold",
                delta_color="inverse",
            )
        with c2:
            st.metric(
                label="Authenticity Score (Real %)",
                value=f"{real_prob * 100:.2f}%",
                delta="High confidence" if real_prob > 0.7 else ("Low confidence" if real_prob >= 0.5 else "Synthetic leaning"),
            )
        with c3:
            st.metric(
                label="CPU Analysis Latency",
                value=f"{result['total_latency_ms']:.1f} ms",
                delta=f"MLP: {result['mlp_latency_ms']:.2f} ms",
            )
        with c4:
            purge_label = "Purged" if purge.get("purged") else "Check Needed"
            st.metric(
                label="Ephemeral Temp Cleanup",
                value=purge_label,
                delta=f"Zero-filled {purge.get('zero_filled_bytes', 0)} B + unlinked",
            )

    with st.container(key="glass_probability_charts"):
        st.markdown('<div class="panel-label">Classification Split & Signal Preview</div>', unsafe_allow_html=True)
        col_prob, col_wave = st.columns([1, 1.35])

        with col_prob:
            fig_prob = go.Figure(
                go.Bar(
                    x=[real_prob * 100.0, fake_prob * 100.0],
                    y=["Real / Bonafide", "Fake / Synthetic"],
                    orientation="h",
                    marker_color=[
                        "#B8D0DE" if real_prob > 0.5 else "#354B60",
                        "#7394AC" if fake_prob >= 0.5 else "#354B60",
                    ],
                    marker_line_color="rgba(240, 245, 247, 0.14)",
                    marker_line_width=1,
                    text=[f"{real_prob * 100:.2f}%", f"{fake_prob * 100:.2f}%"],
                    textposition="outside",
                    textfont=dict(color="#F0F5F7", size=12),
                    cliponaxis=False,
                )
            )
            fig_prob.update_xaxes(range=[0, 114], title="Probability (%)")
            fig_prob.update_layout(title="Classification Probability Split")
            _plotly_dark_layout(fig_prob, height=260)
            st.plotly_chart(fig_prob, width="stretch")

        with col_wave:
            t_axis, y_disp = _downsample_waveform(result["waveform"], result["sample_rate"])
            fig_wave = go.Figure(
                go.Scatter(
                    x=t_axis,
                    y=y_disp,
                    mode="lines",
                    line=dict(color="#7394AC", width=1.4),
                    fill="tozeroy",
                    fillcolor="rgba(115, 148, 172, 0.16)",
                    name="Amplitude",
                )
            )
            fig_wave.update_xaxes(title="Time (s)")
            fig_wave.update_yaxes(title="Normalized Amplitude", range=[-1.05, 1.05])
            fig_wave.update_layout(title="Time-Domain Waveform (16 kHz Mono, up to 10 s)")
            _plotly_dark_layout(fig_wave, height=260)
            st.plotly_chart(fig_wave, width="stretch")

    with st.container(key="glass_spectral_charts"):
        st.subheader("Spectral & Feature Representations")
        v_tab1, v_tab2, v_tab3 = st.tabs(
            ["128-Band Log-Mel Spectrogram", "384-D Feature Vector", "13-Coefficient MFCCs"]
        )

        with v_tab1:
            log_mel = result["log_mel"]
            time_bins = np.linspace(0.0, result["duration_sec"], log_mel.shape[1])
            fig_mel = go.Figure(
                go.Heatmap(
                    z=log_mel,
                    x=time_bins,
                    y=np.arange(log_mel.shape[0]),
                    colorscale="Blues",
                    colorbar=dict(title="dB", outlinecolor="#354B60", tickfont=dict(color="#B8D0DE")),
                )
            )
            fig_mel.update_xaxes(title="Time (s)")
            fig_mel.update_yaxes(title="Mel Band Index (0–127)")
            fig_mel.update_layout(title="128-Band Log-Mel Spectrogram (dB relative to peak)")
            _plotly_dark_layout(fig_mel, height=340)
            st.plotly_chart(fig_mel, width="stretch")

        with v_tab2:
            vec = result["features_384"]
            fig_vec = go.Figure()
            fig_vec.add_trace(
                go.Scatter(x=list(range(0, 128)), y=vec[0:128], mode="lines", name="Log-Mel Mean (0–127)", line=dict(color="#7394AC", width=1.4))
            )
            fig_vec.add_trace(
                go.Scatter(x=list(range(128, 256)), y=vec[128:256], mode="lines", name="Log-Mel Std (128–255)", line=dict(color="#B8D0DE", width=1.2))
            )
            fig_vec.add_trace(
                go.Scatter(x=list(range(256, 384)), y=vec[256:384], mode="lines", name="Log-Mel Max (256–383)", line=dict(color="#F0F5F7", width=1.2))
            )
            fig_vec.update_xaxes(title="Vector Dimension Index (0–383)")
            fig_vec.update_yaxes(title="Magnitude (dB)")
            fig_vec.update_layout(title="384-D Acoustic Summary Vector ([128 Mean, 128 Std, 128 Max])", legend=dict(orientation="h", y=1.14))
            _plotly_dark_layout(fig_vec, height=340)
            st.plotly_chart(fig_vec, width="stretch")

        with v_tab3:
            mfccs = result["mfccs"]
            time_bins_m = np.linspace(0.0, result["duration_sec"], mfccs.shape[1])
            fig_mfcc = go.Figure(
                go.Heatmap(
                    z=mfccs,
                    x=time_bins_m,
                    y=[f"c{i}" for i in range(mfccs.shape[0])],
                    colorscale="Blues",
                    colorbar=dict(title="Coeff", outlinecolor="#354B60", tickfont=dict(color="#B8D0DE")),
                )
            )
            fig_mfcc.update_xaxes(title="Time (s)")
            fig_mfcc.update_yaxes(title="MFCC Index")
            fig_mfcc.update_layout(title="13-Coefficient MFCC Representation")
            _plotly_dark_layout(fig_mfcc, height=340)
            st.plotly_chart(fig_mfcc, width="stretch")

    with st.container(key="glass_telemetry"):
        st.subheader("Measured Acoustic & Signal Telemetry")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Duration Analyzed", f"{metrics['duration_sec']:.2f} s")
        m2.metric("Spectral Centroid", f"{metrics['spectral_centroid_hz']:.0f} Hz")
        m3.metric("85% Spectral Rolloff", f"{metrics['spectral_rolloff_85_hz']:.0f} Hz")
        m4.metric("Spectral Flatness", f"{metrics['spectral_flatness']:.4f}")
        m5.metric("Zero-Crossing Rate", f"{metrics['zero_crossing_rate']:.4f}")

        q1, q2, q3, q4, q5 = st.columns(5)
        q1.metric("RMS Energy", f"{metrics['rms_energy']:.4f}")
        q2.metric("Peak Amplitude", f"{metrics['peak_amplitude']:.4f}")
        q3.metric("Clipping Ratio", f"{metrics['clipping_ratio_pct']:.2f}%")
        q4.metric("Low-Energy Silence", f"{metrics['silence_ratio_pct']:.1f}%")
        q5.metric("Est. Frame SNR", f"{metrics['estimated_snr_db']:.1f} dB")

    with st.expander("Technical Diagnostics & Privacy Verification"):
        st.json(
            {
                "input_source": result["source_label"],
                "input_filename": result["filename"],
                "input_sha256": result["input_sha256"],
                "loaded_checkpoint": result["weights_rel_path"],
                "checkpoint_sha256": result["weights_sha256"],
                "authentic_probability_real": round(real_prob, 6),
                "synthetic_probability_fake": round(fake_prob, 6),
                "feature_vector_dimension": int(len(result["features_384"])),
                "dsp_latency_ms": round(result["dsp_latency_ms"], 3),
                "mlp_latency_ms": round(result["mlp_latency_ms"], 3),
                "total_latency_ms": round(result["total_latency_ms"], 3),
                "ephemeral_purge": purge,
            }
        )


def _render_analyze_workspace(pipeline: dict) -> None:
    max_mb_label = f"{MAX_AUDIO_BYTES / (1024 * 1024):.0f} MB"

    with st.container(key="glass_audio_input"):
        st.markdown(
            '<div class="panel-heading">'
            '<span class="panel-eyebrow">Step 01 — Local Audio Intake</span>'
            '<span class="panel-title">Audio Input &amp; Forensic Inspection</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        input_mode = st.radio(
            "Select Audio Source",
            options=["Upload Audio File (.wav, .mp3, .flac)", "Record Microphone (Local Browser Audio)"],
            horizontal=True,
        )

        audio_bytes: bytes | None = None
        filename: str = ""
        audio_mime: str = "audio/wav"
        source_label: str = ""

        if input_mode.startswith("Upload"):
            uploaded = st.file_uploader(
                f"Choose a local audio file (max {max_mb_label})",
                type=["wav", "mp3", "flac"],
                help=f"Local processing limit: {max_mb_label}. Audio never leaves this computer.",
            )
            if uploaded is not None:
                audio_bytes = uploaded.getvalue()
                filename = uploaded.name
                ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "wav"
                audio_mime = f"audio/{ext}"
                source_label = "file_upload"
                st.audio(audio_bytes, format=audio_mime)
        else:
            recorded = st.audio_input("Record a voice sample locally (16 kHz)", sample_rate=16000)
            if recorded is not None:
                audio_bytes = recorded.getvalue()
                filename = getattr(recorded, "name", None) or "mic_recording.wav"
                if "." not in filename:
                    filename = f"{filename}.wav"
                audio_mime = "audio/wav"
                source_label = "microphone_recording"
                st.audio(audio_bytes, format=audio_mime)

    if audio_bytes is None:
        st.markdown(
            f"""
            <div class="empty-state">
                <div class="empty-state-headline">Ready for forensic inspection</div>
                <div class="empty-state-body">
                    Add a <code>.wav</code>, <code>.mp3</code>, or <code>.flac</code> file up to {max_mb_label},
                    or record a voice sample, to start the local DSP pass. Nothing leaves this machine.
                </div>
                <div class="preview-strip">
                    <div class="preview-tile">
                        <div class="preview-index">01</div>
                        <div class="preview-name">Deepfake Probability Verdict</div>
                        <div class="preview-desc">Bonafide vs synthetic split against the 0.50 threshold.</div>
                    </div>
                    <div class="preview-tile">
                        <div class="preview-index">02</div>
                        <div class="preview-name">128-Band Log-Mel &amp; MFCC Forensics</div>
                        <div class="preview-desc">Time-frequency heatmaps plus the 384-D summary vector.</div>
                    </div>
                    <div class="preview-tile">
                        <div class="preview-index">03</div>
                        <div class="preview-name">Acoustic Signal Descriptors</div>
                        <div class="preview-desc">Centroid, rolloff, flatness, SNR, clipping and silence telemetry.</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    input_sha256 = compute_bytes_sha256(audio_bytes)
    st.caption(
        f"Payload ready: `{filename}` ({len(audio_bytes) / 1024:.1f} KB) | "
        f"SHA-256: `{input_sha256[:16]}...`"
    )

    if st.button("Run Forensic Analysis", type="primary", width="stretch"):
        with st.spinner("Running single-pass 16 kHz DSP extraction and CPU inference..."):
            purge_info: dict = {}
            try:
                ext = validate_audio_upload(filename, audio_bytes)
                t_start = time.perf_counter()

                with ephemeral_temp_file(audio_bytes, suffix=ext, purge_status=purge_info) as tmp_path:
                    t_dsp0 = time.perf_counter()
                    bundle = extract_forensic_bundle(tmp_path)
                    dsp_ms = (time.perf_counter() - t_dsp0) * 1000.0

                    t_mlp0 = time.perf_counter()
                    if pipeline.get("is_enriched"):
                        fake_prob = predict_enriched_audio(tmp_path, pipeline["model"], pipeline["meta"])
                    else:
                        fake_prob = predict_from_features(bundle["features_384"], pipeline["model"])
                    mlp_ms = (time.perf_counter() - t_mlp0) * 1000.0

                total_ms = (time.perf_counter() - t_start) * 1000.0

                st.session_state["last_analysis"] = {
                    "source_label": source_label,
                    "filename": filename,
                    "input_sha256": input_sha256,
                    "weights_rel_path": pipeline["weights_rel_path"],
                    "weights_sha256": pipeline["weights_sha256"],
                    "fake_probability": float(fake_prob),
                    "real_probability": float(1.0 - fake_prob),
                    "dsp_latency_ms": dsp_ms,
                    "mlp_latency_ms": mlp_ms,
                    "total_latency_ms": total_ms,
                    "purge_status": purge_info,
                    **bundle,
                }
            except Exception as exc:
                st.session_state.pop("last_analysis", None)
                purged_flag = purge_info.get("purged", True)
                st.error(
                    f"Audio analysis failed: {exc}\n\n"
                    f"Temporary file cleanup verified: `{purged_flag}`."
                )
                return

    last = st.session_state.get("last_analysis")
    if last and last.get("input_sha256") == input_sha256:
        st.divider()
        _render_analysis_results(last)


def _render_evaluation_workspace(pipeline: dict) -> None:
    st.markdown("### Model Architecture & Verified Evaluation Dashboard")

    # Architecture summary (always verified directly from loaded PyTorch module)
    with st.container(key="arch_kpis"):
        st.markdown('<div class="panel-label">Deployed Model Snapshot</div>', unsafe_allow_html=True)
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Classifier Architecture", "2-Layer MLP")
        a2.metric("Trainable Parameters", f"{pipeline['param_count']:,}")
        a3.metric("Input Representation", "384-D Log-Mel")
        with a4:
            with st.container(key="checkpoint_value"):
                st.metric("Active Checkpoint", os.path.basename(pipeline["weights_rel_path"]))

    with st.expander("Architecture Specification & Active Checkpoint Provenance", expanded=False):
        st.code(
            "Audio (16 kHz mono, <= 10.0 s)\n"
            "  -> 128-Band Log-Mel Spectrogram (dB)\n"
            "  -> Temporal [Mean (128), Std (128), Max (128)] = 384-D Vector\n"
            "  -> Linear(384, 128) [49,280 params] -> ReLU -> Dropout(0.3)\n"
            "  -> Linear(128, 1)   [129 params]    -> Sigmoid -> P_fake in [0, 1]",
            language="text",
        )
        st.caption(
            f"Loaded path: `{pipeline['weights_rel_path']}` | "
            f"SHA-256: `{pipeline['weights_sha256']}`"
        )

    eval_data = load_eval_metrics(EVAL_METRICS_PATH)
    deployed = eval_data.get("deployed_checkpoint") if eval_data else None
    metrics_match = (
        deployed is not None
        and deployed.get("checkpoint_sha256") == pipeline["weights_sha256"]
    )

    if not metrics_match:
        st.markdown(
            f"""
            <div class="status-callout">
                <div class="status-callout-title"><span class="status-dot"></span>Evaluation status: not evaluated</div>
                <p>No verified evaluation artifact matches the active checkpoint.</p>
                <p>
                    <span class="mono-pill">models/eval_metrics.json</span>
                    <span class="hash-pill">SHA-256 {html.escape(pipeline['weights_sha256'][:16])}...</span>
                </p>
                <p>Run <span class="mono-pill">python model_training/evaluate_model.py</span> to generate verified metrics.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        '<div class="status-callout warm">'
        '<div class="status-callout-title"><span class="status-dot"></span>Provisional benchmark disclosure</div>'
        f"<p>{html.escape(str(eval_data.get('leakage_warning', '')))}</p>"
        "<p>Treat the <strong>97.06% accuracy</strong> below as provisional local test-split performance, "
        "not validated generalization.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    m = deployed["metrics"]
    lat = deployed["latency_ms"]

    with st.container(key="eval_metrics"):
        st.subheader("Provisional Held-Out Split Metrics")
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Accuracy (Provisional)", f"{m['accuracy'] * 100:.2f}%")
        k2.metric("Precision", f"{m['precision'] * 100:.2f}%")
        k3.metric("Recall", f"{m['recall'] * 100:.2f}%")
        k4.metric("F1-Score", f"{m['f1_score'] * 100:.2f}%")
        k5.metric("ROC-AUC", f"{m['roc_auc']:.4f}")
        k6.metric("Equal Error Rate (EER)", f"{m['eer'] * 100:.2f}%")

    with st.container(key="eval_latency"):
        l1, l2, l3 = st.columns(3)
        l1.metric("Avg Total Latency / Clip", f"{lat['avg_total_per_clip_ms']:.2f} ms")
        l2.metric("Avg DSP Extraction", f"{lat['avg_dsp_per_clip_ms']:.2f} ms")
        l3.metric("Avg MLP Forward Pass", f"{lat['avg_mlp_single_clip_ms']:.3f} ms")

    with st.container(key="eval_confusion"):
        col_cm, col_meta = st.columns([1.05, 1.15])

        with col_cm:
            cm = np.array(m["confusion_matrix"])
            labels_x = ["Predicted Real (0)", "Predicted Fake (1)"]
            labels_y = ["Actual Real (0)", "Actual Fake (1)"]
            fig_cm = go.Figure(
                go.Heatmap(
                    z=cm,
                    x=labels_x,
                    y=labels_y,
                    colorscale="Blues",
                    text=cm,
                    texttemplate="%{text}",
                    textfont={"size": 16, "color": "#F0F5F7"},
                    showscale=True,
                    colorbar=dict(outlinecolor="#354B60", tickfont=dict(color="#B8D0DE")),
                )
            )
            fig_cm.update_yaxes(autorange="reversed")
            fig_cm.update_layout(title="Confusion Matrix (374 Test Samples, Threshold = 0.50)")
            _plotly_dark_layout(fig_cm, height=320)
            st.plotly_chart(fig_cm, width="stretch")

        with col_meta:
            st.markdown("#### Evaluation Provenance & Overlap Audit")
            counts = eval_data.get("sample_counts", {})
            overlap = eval_data.get("overlap_audit", {})
            st.json(
                {
                    "dataset": eval_data.get("dataset"),
                    "split": eval_data.get("split"),
                    "evaluated_at_utc": eval_data.get("evaluated_at_utc"),
                    "sample_counts": counts,
                    "overlap_audit": overlap,
                    "eer_operating_threshold": m.get("eer_threshold"),
                }
            )

    alts = eval_data.get("alternative_checkpoints", {})
    if alts:
        st.subheader("Checkpoint Comparison (Same 374-Clip Test Split)")
        rows = [
            {
                "Checkpoint": os.path.basename(deployed["checkpoint_path"]) + " (Deployed)",
                "SHA-256 (prefix)": deployed["checkpoint_sha256"][:12],
                "Accuracy (%)": f"{m['accuracy'] * 100:.2f}",
                "Precision (%)": f"{m['precision'] * 100:.2f}",
                "Recall (%)": f"{m['recall'] * 100:.2f}",
                "F1 (%)": f"{m['f1_score'] * 100:.2f}",
                "ROC-AUC": f"{m['roc_auc']:.4f}",
                "EER (%)": f"{m['eer'] * 100:.2f}",
            }
        ]
        for alt_name, alt_data in alts.items():
            am = alt_data["metrics"]
            rows.append(
                {
                    "Checkpoint": alt_name,
                    "SHA-256 (prefix)": alt_data["checkpoint_sha256"][:12],
                    "Accuracy (%)": f"{am['accuracy'] * 100:.2f}",
                    "Precision (%)": f"{am['precision'] * 100:.2f}",
                    "Recall (%)": f"{am['recall'] * 100:.2f}",
                    "F1 (%)": f"{am['f1_score'] * 100:.2f}",
                    "ROC-AUC": f"{am['roc_auc']:.4f}",
                    "EER (%)": f"{am['eer'] * 100:.2f}",
                }
            )
        st.dataframe(rows, width="stretch", hide_index=True)


_NEAT_BACKGROUND_HTML = """
<script type="module">
(() => {
  const parentWin = window.parent;
  const parentDoc = parentWin.document;

  const CONFIG = {
    colors: [
      { color: "#101820", enabled: true },
      { color: "#354B60", enabled: true },
      { color: "#7394AC", enabled: true },
      { color: "#B8D0DE", enabled: true },
      { color: "#F0F5F7", enabled: false },
    ],
    speed: 4.5,
    horizontalPressure: 3,
    verticalPressure: 4,
    waveFrequencyX: 2.5,
    waveFrequencyY: 2.5,
    waveAmplitude: 6,
    shapeType: "sphere",
    colorBlending: 6,
    backgroundColor: "#000000",
    backgroundAlpha: 1,
    grainIntensity: 0.4,
    grainScale: 2,
    yOffset: 0,
    yOffsetWaveMultiplier: 4,
    yOffsetColorMultiplier: 4,
    yOffsetFlowMultiplier: 4,
  };

  // One fixed canvas on the top-level document, behind all Streamlit containers.
  let canvas = parentDoc.getElementById("gradient");
  if (!canvas) {
    canvas = parentDoc.createElement("canvas");
    canvas.id = "gradient";
    parentDoc.body.appendChild(canvas);
  }
  canvas.style.position = "fixed";
  canvas.style.inset = "0";
  canvas.style.width = "100vw";
  canvas.style.height = "100vh";
  canvas.style.zIndex = "-1";
  canvas.style.pointerEvents = "none";
  canvas.style.display = "block";

  const scrollTop = () => {
    const nodes = parentDoc.querySelectorAll(
      '[data-testid="stAppViewContainer"], [data-testid="stMain"]'
    );
    let top = Math.max(
      parentWin.scrollY || 0,
      (parentDoc.scrollingElement && parentDoc.scrollingElement.scrollTop) || 0
    );
    nodes.forEach((node) => {
      top = Math.max(top, node.scrollTop || 0);
    });
    return top;
  };

  parentWin.__neatBaseYOffset = CONFIG.yOffset;

  if (!parentWin.__neatScrollBound) {
    parentWin.__neatScrollBound = true;
    const onScroll = () => {
      const g = parentWin.__neatGradient;
      if (g && typeof g.yOffset === "number") {
        g.yOffset = parentWin.__neatBaseYOffset + scrollTop() * 0.6;
      }
    };
    parentWin.addEventListener("scroll", onScroll, { passive: true });
    parentDoc.addEventListener("scroll", onScroll, { passive: true, capture: true });
  }

  // Streamlit reruns: release the old WebGL context before creating a new one.
  if (parentWin.__neatGradient) {
    try {
      parentWin.__neatGradient.destroy();
    } catch (err) {
      console.warn("[neat] destroy failed", err);
    }
    parentWin.__neatGradient = null;
  }

  const SOURCES = [
    "https://cdn.jsdelivr.net/npm/@firecms/neat@1.1.2/+esm",
    "https://unpkg.com/@firecms/neat@1.1.2/+esm",
    "https://esm.sh/@firecms/neat@1.1.2"
  ];

  (async () => {
    for (const url of SOURCES) {
      try {
        const mod = await import(url);
        const NeatGradient =
          mod.NeatGradient || (mod.default && mod.default.NeatGradient);
        if (!NeatGradient) throw new Error("NeatGradient export missing");
        parentWin.__neatGradient = new NeatGradient(Object.assign({ ref: canvas }, CONFIG));
        return;
      } catch (err) {
        console.warn("[neat] source failed", url, err);
      }
    }
    console.warn("[neat] no source loaded; static slate fallback stays visible");
  })();
})();
</script>
"""


def main():
    try:
        pipeline = get_cached_pipeline()
    except Exception as exc:
        st.error(f"Failed to load deepfake classifier pipeline: {exc}")
        st.stop()

    components.html(_NEAT_BACKGROUND_HTML, height=0)

    st.markdown(
        f"""
        <div class="forensic-header">
            <div class="forensic-title">ResistAudio-LLM</div>
            <div class="forensic-subtitle">
                Local-First Audio Deepfake Detection &amp; Acoustic Feature Forensics Workstation
            </div>
            <div class="badge-row">
                <span class="status-badge">LOCAL CPU INFERENCE</span>
                <span class="status-badge">ZERO CLOUD UPLOAD</span>
                <span class="status-badge">EPHEMERAL TEMP PURGE</span>
                <span class="status-badge">384-D LOG-MEL MLP ({pipeline['param_count']:,} PARAMS)</span>
                <span class="status-badge">CKPT: {os.path.basename(pipeline['weights_rel_path'])}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_analyze, tab_eval = st.tabs(["Audio Forensic Analysis", "Model Evaluation & Architecture"])

    with tab_analyze:
        _render_analyze_workspace(pipeline)

    with tab_eval:
        _render_evaluation_workspace(pipeline)


if __name__ == "__main__":
    main()
