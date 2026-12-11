# ResistAudio-LLM

**Local-First Audio Deepfake Detection & Acoustic Feature Analysis Dashboard**

ResistAudio-LLM analyzes voice recordings locally on CPU using standardized 16 kHz digital signal processing (128-band Log-Mel spectrograms collapsed into a 384-dimensional `[Mean, Std, Max]` summary vector) and a lightweight 49,409-parameter PyTorch MLP classifier (`models/deepfake_classifier_clean.pt`).

---

## Implemented Features

- **Local Audio Analysis (`app.py`):**
  - Upload `.wav`, `.mp3`, or `.flac` files (up to 50 MB) or record directly via Streamlit's native browser microphone input (`st.audio_input` at 16 kHz).
  - Single-pass DSP extraction (`dsp/features.py`) and cached PyTorch model inference (`models/encoder.py`).
  - Interactive Plotly visualizations: Classification Probability Split, Time-Domain Waveform, 128-Band Log-Mel Spectrogram, 384-D `[Mean, Std, Max]` Feature Vector, and 13-Coefficient MFCC Heatmap.
  - Measured acoustic descriptors: Spectral Centroid, 85% Spectral Rolloff, Spectral Flatness, Zero-Crossing Rate, RMS Energy, Peak Amplitude, Clipping Ratio, Silence Ratio, and Estimated Frame SNR.
- **Ephemeral Privacy Handling (`utils/helpers.py`):**
  - Input validation, in-memory SHA-256 hashing, OS temporary file allocation via `tempfile.mkstemp`, and guaranteed `finally`-block zero-fill (leading 4,096 bytes) + `os.unlink()` cleanup.
  - Zero external cloud API calls or audio uploads.
- **Evaluation Dashboard (`models/eval_metrics.json`, `model_training/evaluate_model.py`):**
  - Displays verified metrics from `models/eval_metrics.json` (Accuracy, Precision, Recall, F1, ROC-AUC, EER, Confusion Matrix, Latency, and Checkpoint SHA-256) with explicit disclosure of detected train/test overlap (`PROVISIONAL` benchmark label).

---

## Quickstart

```bash
# Activate virtual environment
source venv/bin/activate

# Launch the Streamlit dashboard
streamlit run app.py
```

---

## Running Tests & Evaluation

```bash
# Run unit & privacy cleanup tests
python -m unittest discover -s tests -v

# Re-run evaluation on local test split (data/test/{real,fake})
python model_training/evaluate_model.py --source local
```

---

## Architecture & Limitations

- **Classifier:** `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 1) -> Sigmoid` (49,409 parameters) trained on 384-D Log-Mel `[Mean, Std, Max]` features (max 10.0 s at 16 kHz mono).
- **Provisional Benchmark Caveat:** In the current repository dataset (`data/` and `data/test/`), SHA-256 checks show overlap between `data/test/{real,fake}` and `data/{real,fake}`. Displayed evaluation accuracy (`97.06%`) is therefore labeled **PROVISIONAL** rather than validated cross-corpus generalization.
- **Scope Note:** Placeholder directories (`llm/`, `retrieval/`, `dsp/preprocess.py`) are not active in the runtime pipeline.
