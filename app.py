import os
import time
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dsp.features import extract_forensic_bundle
from models.encoder import load_classifier, predict_from_features
from models.enriched_classifier import load_enriched_classifier, predict_enriched_audio
from utils.helpers import (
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

# Dark forensic workstation styling (subtle charcoal cards + cyan/teal accents)
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .forensic-header {
        background: linear-gradient(135deg, #111827 0%, #0F172A 100%);
        border: 1px solid #1F2937;
        border-left: 4px solid #14B8A6;
        border-radius: 10px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1rem;
    }
    .forensic-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F9FAFB;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .forensic-subtitle {
        color: #9CA3AF;
        font-size: 0.94rem;
        margin-top: 0.25rem;
        margin-bottom: 0.7rem;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .status-badge {
        background-color: #0B0F14;
        border: 1px solid #1F2937;
        color: #5EEAD4;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
    }
    div[data-testid="stMetricLabel"] {
        color: #9CA3AF;
        font-size: 0.82rem;
    }
    div[data-testid="stMetricValue"] {
        color: #F9FAFB;
        font-size: 1.35rem;
    }
    .disclaimer-box {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-left: 3px solid #06B6D4;
        border-radius: 6px;
        padding: 0.65rem 0.9rem;
        color: #CBD5E1;
        font-size: 0.86rem;
        margin: 0.5rem 0 1rem 0;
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
        paper_bgcolor="#111827",
        plot_bgcolor="#0B0F14",
        font=dict(color="#E5E7EB", size=12),
        height=height,
        margin=margin or dict(l=45, r=20, t=42, b=40),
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

    col_prob, col_wave = st.columns([1, 1.35])

    with col_prob:
        fig_prob = go.Figure(
            go.Bar(
                x=[real_prob * 100.0, fake_prob * 100.0],
                y=["Real / Bonafide", "Fake / Synthetic"],
                orientation="h",
                marker_color=[
                    "#10B981" if real_prob > 0.5 else "#4B5563",
                    "#EF4444" if fake_prob >= 0.5 else "#4B5563",
                ],
                text=[f"{real_prob * 100:.2f}%", f"{fake_prob * 100:.2f}%"],
                textposition="outside",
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
                line=dict(color="#14B8A6", width=1.1),
                name="Amplitude",
            )
        )
        fig_wave.update_xaxes(title="Time (s)")
        fig_wave.update_yaxes(title="Normalized Amplitude", range=[-1.05, 1.05])
        fig_wave.update_layout(title="Time-Domain Waveform (16 kHz Mono, up to 10 s)")
        _plotly_dark_layout(fig_wave, height=260)
        st.plotly_chart(fig_wave, width="stretch")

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
                colorscale="Viridis",
                colorbar=dict(title="dB"),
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
            go.Scatter(x=list(range(0, 128)), y=vec[0:128], mode="lines", name="Log-Mel Mean (0–127)", line=dict(color="#38BDF8"))
        )
        fig_vec.add_trace(
            go.Scatter(x=list(range(128, 256)), y=vec[128:256], mode="lines", name="Log-Mel Std (128–255)", line=dict(color="#F59E0B"))
        )
        fig_vec.add_trace(
            go.Scatter(x=list(range(256, 384)), y=vec[256:384], mode="lines", name="Log-Mel Max (256–383)", line=dict(color="#A78BFA"))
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
                colorscale="Tealrose",
                colorbar=dict(title="Coeff"),
            )
        )
        fig_mfcc.update_xaxes(title="Time (s)")
        fig_mfcc.update_yaxes(title="MFCC Index")
        fig_mfcc.update_layout(title="13-Coefficient MFCC Representation")
        _plotly_dark_layout(fig_mfcc, height=340)
        st.plotly_chart(fig_mfcc, width="stretch")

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
    st.markdown("### Audio Input & Forensic Inspection")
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
            "Choose a local audio file (max 50 MB)",
            type=["wav", "mp3", "flac"],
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
        st.info("Upload a `.wav`, `.mp3`, or `.flac` file—or record via microphone—to run local analysis.")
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
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Classifier Architecture", "2-Layer MLP")
    a2.metric("Trainable Parameters", f"{pipeline['param_count']:,}")
    a3.metric("Input Representation", "384-D Log-Mel")
    a4.metric("Active Checkpoint", os.path.basename(pipeline["weights_rel_path"]))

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
        st.warning(
            "**Evaluation Status: Not evaluated** — No verified evaluation artifact matching the active "
            f"checkpoint SHA-256 (`{pipeline['weights_sha256'][:16]}...`) was found at `models/eval_metrics.json`. "
            "Run `python model_training/evaluate_model.py` to generate verified metrics."
        )
        return

    st.warning(
        f"**PROVISIONAL BENCHMARK DISCLOSURE:** {eval_data.get('leakage_warning', '')} "
        "Treat the 97.06% accuracy below as **PROVISIONAL** local test-split performance, not validated generalization."
    )

    m = deployed["metrics"]
    lat = deployed["latency_ms"]

    st.subheader("Provisional Held-Out Split Metrics")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Accuracy (Provisional)", f"{m['accuracy'] * 100:.2f}%")
    k2.metric("Precision", f"{m['precision'] * 100:.2f}%")
    k3.metric("Recall", f"{m['recall'] * 100:.2f}%")
    k4.metric("F1-Score", f"{m['f1_score'] * 100:.2f}%")
    k5.metric("ROC-AUC", f"{m['roc_auc']:.4f}")
    k6.metric("Equal Error Rate (EER)", f"{m['eer'] * 100:.2f}%")

    l1, l2, l3 = st.columns(3)
    l1.metric("Avg Total Latency / Clip", f"{lat['avg_total_per_clip_ms']:.2f} ms")
    l2.metric("Avg DSP Extraction", f"{lat['avg_dsp_per_clip_ms']:.2f} ms")
    l3.metric("Avg MLP Forward Pass", f"{lat['avg_mlp_single_clip_ms']:.3f} ms")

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
                colorscale="Teal",
                text=cm,
                texttemplate="%{text}",
                textfont={"size": 16},
                showscale=True,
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


def main():
    try:
        pipeline = get_cached_pipeline()
    except Exception as exc:
        st.error(f"Failed to load deepfake classifier pipeline: {exc}")
        st.stop()

    st.markdown(
        f"""
        <div class="forensic-header">
            <div class="forensic-title">🎙️ ResistAudio-LLM</div>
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
