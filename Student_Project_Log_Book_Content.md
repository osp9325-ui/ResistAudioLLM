# Student Project Log Book — ResistAudio-LLM

**Institute:** Vishwakarma Institute of Technology (Department of Computer Engineering)  
**Project Title:** ResistAudio-LLM: Local-First Audio Deepfake Detection & Acoustic Feature Vector Analysis  

---

## Page 1: Cover Page & Project Details

- **Department:** Computer Engineering
- **Academic Year:** `2026–2027` *(adjust to match your institute calendar)*
- **Semester:** `[Enter Semester, e.g., Semester I / VII]`
- **Year, Class and Division:** `[Enter Year, Class & Division, e.g., B.Tech / TY, CS-A]`
- **Subject:** `[Enter Subject Name, e.g., Engineering Design & Innovation / Major Project]`
- **Project Title:** ResistAudio-LLM: Local-First Audio Deepfake Detection & Acoustic Feature Vector Analysis
- **Project Area:** Digital Signal Processing (DSP), Deep Learning (PyTorch), Audio Forensics, Explainable AI Visualizations
- **Group Members Details:** `[Fill Sr. No., Roll No., G.R. No., Name of Student, Contact No., Email ID]`
- **Guide Name:** `[Enter Faculty Guide Name]`
- **Industry Mentor Name (if any):** N/A
- **Industry Name:** N/A
- **Start Date:** `27/07/2026`
- **Expected Completion Date:** `[Enter Submission Date, e.g., 07/12/2026]`

---

## Pages 2–13: Weekly Project Logs (Weeks 1–12, Items 1–24)

> Each week corresponds to one page of the logbook (2 numbered items per page). Adjust the `Date` ranges to match your official academic calendar.

### Week 1 (Page 2) — *Date: 27/07/2026 to 02/08/2026*
- **A. Work Planned**
  1. Conduct literature survey on synthetic speech / audio deepfake detection, Mel-spectrogram features, and local-first privacy risks.
  2. Define problem statement, system architecture, and initialize Git repository (`ResistAudio-LLM`) with MIT license.
- **B. Work Completed**
  1. Reviewed ASVspoof benchmarks, Log-Mel/MFCC acoustic analysis, and lightweight PyTorch classifier architectures.
  2. Initialized repository, `.gitignore`, `LICENSE`, and drafted baseline modular architecture (`dsp`, `models`, `llm`, `utils`).
- **Guide's Observations/Suggestions**
  - **Problem identified:** End-to-end transformer models require heavy GPU compute and large labeled corpora, making local CPU deployment slow.
  - **Root cause:** Processing raw variable-length waveforms directly through large deep networks increases inference latency and memory overhead.
  - **Solution/Action required/taken:** Decided to extract compact fixed-size Log-Mel statistical descriptors (384-D) paired with a lightweight PyTorch MLP classifier.

### Week 2 (Page 3) — *Date: 03/08/2026 to 09/08/2026*
- **A. Work Planned**
  3. Set up Python virtual environment (`venv`) and install audio processing dependencies (`librosa`, `soundfile`, `numpy`, `scipy`, `streamlit`).
  4. Verify Librosa installation and prototype baseline MFCC/spectral feature extraction script.
- **B. Work Completed**
  3. Created `requirements.txt` and configured local Python environment with `librosa`, `soundfile`, `numpy`, `scipy`, and `streamlit`.
  4. Implemented `dsp/test_audio.py` to validate 16 kHz audio generation and 13-coefficient MFCC extraction.
- **Guide's Observations/Suggestions**
  - **Problem identified:** Audio files across datasets arrive in heterogeneous formats (`.wav`, `.mp3`, `.flac`) and varying sample rates.
  - **Root cause:** Different recording sources and TTS vocoders export audio at 22.05 kHz, 44.1 kHz, or 48 kHz.
  - **Solution/Action required/taken:** Standardized all audio ingestion to a uniform `sr=16000` Hz sampling rate and capped clip loading at `duration=10.0` seconds.

### Week 3 (Page 4) — *Date: 10/08/2026 to 16/08/2026*
- **A. Work Planned**
  5. Scaffold full modular project folder structure (`dsp/`, `models/`, `llm/`, `model_training/`, `utils/`, `tests/`).
  6. Implement unified Log-Mel feature extraction pipeline in `dsp/features.py`.
- **B. Work Completed**
  5. Scaffolded all package modules (`__init__.py`, `preprocess.py`, `chain.py`, `prompt_templates.py`, `helpers.py`) and updated `README.md`.
  6. Designed `extract_mel_features()` using 128-band Mel spectrograms converted to decibels (`librosa.power_to_db`).
- **Guide's Observations/Suggestions**
  - **Problem identified:** Variable-length audio clips produce 2D Log-Mel matrices `(128 × T)` with varying frame counts `T`.
  - **Root cause:** Standard linear layers in an MLP require a fixed-dimensional input vector regardless of audio duration.
  - **Solution/Action required/taken:** Aggregated temporal frames along `axis=1` using Mean, Standard Deviation, and Max pooling to yield a fixed 384-D feature vector (`128 × 3`).

### Week 4 (Page 5) — *Date: 17/08/2026 to 23/08/2026*
- **A. Work Planned**
  7. Prepare and organize local binary audio dataset (`data/real` and `data/fake`) from HuggingFace `garystafford/deepfake-audio-detection`.
  8. Handle numerical stability edge cases (empty audio, NaN/Inf values) in feature extraction.
- **B. Work Completed**
  7. Curated balanced dataset splits: 933 real and 933 fake `.wav` files in `data/` (1,866 samples) and 187 real + 187 fake `.wav` files in `data/test/` (374 samples).
  8. Added zero-length guards and `np.nan_to_num(..., nan=0.0, posinf=0.0, neginf=0.0)` sanitization in `dsp/features.py`.
- **Guide's Observations/Suggestions**
  - **Problem identified:** Silent or corrupted audio segments caused `-inf` / `NaN` values during `power_to_db` conversion.
  - **Root cause:** Logarithm of zero-energy frames produces undefined or negative-infinity values that break neural network gradients.
  - **Solution/Action required/taken:** Added explicit empty-waveform checks returning a zero vector and `np.nan_to_num` sanitization before returning `float32` tensors.

### Week 5 (Page 6) — *Date: 24/08/2026 to 30/08/2026*
- **A. Work Planned**
  9. Design the PyTorch neural network classifier (`AudioDeepfakeClassifier`) in `models/encoder.py`.
  10. Build `AudioDataset` and PyTorch `DataLoader` pipeline in `model_training/train.py`.
- **B. Work Completed**
  9. Implemented `AudioDeepfakeClassifier` (`Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 1) -> Sigmoid`) totaling 49,409 trainable parameters.
  10. Implemented `AudioDataset` supporting `.wav`, `.mp3`, and `.flac` files with binary labels (`0.0 = Real`, `1.0 = Fake`).
- **Guide's Observations/Suggestions**
  - **Problem identified:** Risk of overfitting when training a multi-layer perceptron on 384-D summary statistics.
  - **Root cause:** Small hidden-layer capacity without regularization can memorize dataset-specific background noise.
  - **Solution/Action required/taken:** Added `Dropout(0.3)` between the hidden ReLU layer and output linear layer to improve generalization.

### Week 6 (Page 7) — *Date: 31/08/2026 to 06/09/2026*
- **A. Work Planned**
  11. Configure training loop with `BCELoss` and `Adam` optimizer (`lr=1e-3`, `batch_size=32`).
  12. Create Google Colab GPU training notebook (`notebooks/train_colab.ipynb`) for accelerated training.
- **B. Work Completed**
  11. Completed `train()` function in `model_training/train.py` with per-epoch loss and accuracy logging and `state_dict` checkpointing.
  12. Built `notebooks/train_colab.ipynb` supporting 30-epoch GPU training and exporting `models/deepfake_classifier_clean.pt`.
- **Guide's Observations/Suggestions**
  - **Problem identified:** Loading checkpoints saved on GPU onto local CPU machines caused device mismatch errors.
  - **Root cause:** Default `torch.load()` attempts to restore tensors onto CUDA devices if trained on Colab GPU.
  - **Solution/Action required/taken:** Enforced `map_location="cpu"` during `torch.load()` and saved only `model.classifier.state_dict()` for portability.

### Week 7 (Page 8) — *Date: 07/09/2026 to 13/09/2026*
- **A. Work Planned**
  13. Develop inference wrapper `predict_deepfake_probability()` in `models/encoder.py` with fallback checkpoint resolution.
  14. Write automated evaluation script `model_training/evaluate_model.py` using `scikit-learn`.
- **B. Work Completed**
  13. Implemented `predict_deepfake_probability()` loading `deepfake_classifier_clean.pt` (with fallback to `deepfake_classifier.pt`) in `model.eval()` and `torch.no_grad()` mode.
  14. Implemented `evaluate_model.py` on a stratified 20% test split (`seed=42`) computing Accuracy, Precision, Recall, F1-score, and Confusion Matrix.
- **Guide's Observations/Suggestions**
  - **Problem identified:** Evaluation script initially risked leaving temporary `.wav` slices in `/tmp/` after iterating over HuggingFace samples.
  - **Root cause:** Audio arrays streamed from HuggingFace Datasets must be written to disk briefly for file-path-based `librosa.load()`.
  - **Solution/Action required/taken:** Added explicit `os.remove(temp_path)` cleanup immediately after feature extraction for every sample.

### Week 8 (Page 9) — *Date: 14/09/2026 to 20/09/2026*
- **A. Work Planned**
  15. Design local Streamlit web dashboard (`app.py`) with file upload, audio playback, and cached model loading (`@st.cache_resource`).
  16. Implement ephemeral temporary file handling during user audio uploads.
- **B. Work Completed**
  15. Built wide-layout Streamlit UI (`app.py`) supporting `.wav`, `.mp3`, `.flac` uploads, `st.audio` playback, and verdict metrics (`Real %` vs `Fake %`).
  16. Wrapped inference in `tempfile.NamedTemporaryFile(delete=False)` with a guaranteed `finally: os.remove(tmp_audio_path)` cleanup block.
- **Guide's Observations/Suggestions**
  - **Problem identified:** Re-importing PyTorch and reloading model weights on every Streamlit button click slowed UI responsiveness.
  - **Root cause:** Streamlit re-executes the script top-to-bottom on every user interaction.
  - **Solution/Action required/taken:** Decorated `load_deepfake_pipeline()` with `@st.cache_resource` so model modules and weight paths persist in memory across runs.

### Week 9 (Page 10) — *Date: 21/09/2026 to 27/09/2026*
- **A. Work Planned**
  17. Build interactive acoustic forensic visualizations across three dashboard tabs in `app.py`.
  18. Add JSON diagnostic expander displaying loaded weights, probabilities, and feature vector dimensionality.
- **B. Work Completed**
  17. Implemented Tab 1 (Real vs. Fake horizontal probability bar chart), Tab 2 (tri-color 384-D `[Mean, Std, Max]` line plot), and Tab 3 (128-band Log-Mel Viridis spectrogram).
  18. Added `Technical Model Diagnostics` expander outputting structured JSON metadata (`loaded_weights`, `authentic_probability_real`, `synthetic_probability_fake`, `feature_vector_dimension`).
- **Guide's Observations/Suggestions**
  - **Problem identified:** Raw binary verdicts ("Real" or "Fake") alone do not help analysts understand *why* a clip was flagged.
  - **Root cause:** Black-box probability outputs hide high-frequency vocoder cutoffs and unnatural dynamic range compression.
  - **Solution/Action required/taken:** Added side-by-side 384-D Mean/Std/Max plots and 128-band Log-Mel spectrograms so users can visually inspect spectral anomalies.

### Week 10 (Page 11) — *Date: 28/09/2026 to 04/10/2026*
- **A. Work Planned**
  19. Validate trained checkpoints (`deepfake_classifier_clean.pt` and `deepfake_classifier_eval.pt`) across `data/test/real` and `data/test/fake`.
  20. Verify consistency between training feature extraction and inference feature extraction.
- **B. Work Completed**
  19. Verified local test inference on held-out real and synthetic `.wav` samples and confirmed checkpoint loading on CPU.
  20. Unified both `models/encoder.py` and `model_training/train.py` to import `extract_mel_features` directly from `dsp/features.py`.
- **Guide's Observations/Suggestions**
  - **Problem identified:** Duplicating feature extraction logic across `train.py` and `encoder.py` risked train-serve skew.
  - **Root cause:** Separate copies of `melspectrogram` parameters can diverge during tuning.
  - **Solution/Action required/taken:** Refactored both training and inference scripts to call the single source-of-truth `dsp.features.extract_mel_features()`.

### Week 11 (Page 12) — *Date: 05/10/2026 to 11/10/2026*
- **A. Work Planned**
  21. Document mathematical derivations of the 384-D Log-Mel pipeline and all implemented vs. unimplemented dashboard visualizations.
  22. Prepare presentation slide guide and technical documentation (`project_visualizations_breakdown.md`).
- **B. Work Completed**
  21. Authored `project_visualizations_breakdown.md` detailing STFT, Mel filterbank formula, dB scaling, Mean/Std/Max equations, and color-coded chart interpretations.
  22. Explicitly audited unimplemented plots (raw waveform plot, confusion matrix heatmap, ROC-AUC curve, t-SNE) to prevent documentation overclaiming.
- **Guide's Observations/Suggestions**
  - **Problem identified:** Project presentations often cite planned visualizations that are not actually rendered in code.
  - **Root cause:** Lack of synchronization between report/PPT drafts and the current codebase.
  - **Solution/Action required/taken:** Added an explicit implementation audit table in `project_visualizations_breakdown.md` distinguishing active Streamlit charts from future additions.

### Week 12 (Page 13) — *Date: 12/10/2026 to 18/10/2026* *(or final submission week)*
- **A. Work Planned**
  23. Conduct end-to-end UI testing of the Streamlit dashboard across `.wav`, `.mp3`, and `.flac` inputs and verify temporary file cleanup.
  24. Finalize project report, IEEE research paper draft, and VIT Student Project Log Book.
- **B. Work Completed**
  23. Verified end-to-end local upload, inference, 3-tab visualization rendering, and `finally:` temp file deletion in `app.py`.
  24. Compiled final technical paper, presentation material, and complete logbook records for submission.
- **Guide's Observations/Suggestions**
  - **Problem identified:** Future extension modules (`llm/chain.py`, `dsp/preprocess.py`, `utils/helpers.py`) remain scaffolded placeholders in the current release.
  - **Root cause:** Core milestone prioritized deterministic DSP feature extraction, PyTorch MLP training, and local Streamlit forensics first.
  - **Solution/Action required/taken:** Clearly documented implemented ML/DSP scope and scheduled local LLM reasoning (Ollama) and unit-test expansion as Phase 2 work.

---

## Page 14: Mid Semester Project Log

- **Month No:** `02` *(approx. September 2026)*
- **Date:** `[Enter Mid-Sem Review Date]`

### Technical Progress
| Activity | Remark |
| :--- | :--- |
| **Requirement analysis** | Completed; defined local-first privacy goal, supported audio formats (`.wav`, `.mp3`, `.flac`), and 16 kHz / 384-D feature constraints. |
| **Design** | Completed modular architecture (`dsp/`, `models/`, `model_training/`, `llm/`, `app.py`) and 2-layer MLP (`384 -> 128 -> 1`) specification. |
| **Coding** | Core DSP extractor (`dsp/features.py`) and PyTorch model (`models/encoder.py`, `model_training/train.py`) implemented; LLM modules scaffolded. |
| **Dataset preparation** | Completed; curated 1,866 training samples (`933` real, `933` fake) and 374 test samples (`187` real, `187` fake) from `garystafford/deepfake-audio-detection`. |
| **Documentation** | In progress; `README.md`, `LICENSE` (MIT), and Colab training notebook (`notebooks/train_colab.ipynb`) documented. |

### Quality Check
| Quality Parameter | Check | Evidence/Remarks |
| :--- | :--- | :--- |
| **Environment considered** | [x] Yes [ ] No [ ] N/A | Lightweight 49,409-parameter MLP runs on local CPU without requiring energy-intensive GPU clusters at inference time. |
| **Sustainability considered** | [x] Yes [ ] No [ ] N/A | Uses open-source libraries (`PyTorch`, `librosa`, `Streamlit`) and reusable modular scripts (`extract_mel_features`). |
| **Safety considered** | [x] Yes [ ] No [ ] N/A | Empty/corrupted audio files handled safely via `np.nan_to_num` and zero-length guards without application crashes. |
| **Security considered** | [x] Yes [ ] No [ ] N/A | No cloud API transmission; uploaded temporary files are removed via `finally: os.remove(tmp_audio_path)`. |
| **Ethics considered** | [x] Yes [ ] No [ ] N/A | Uses publicly available research dataset (`garystafford/deepfake-audio-detection`); tool designed for defensive deepfake forensics. |
| **Cost considered** | [x] Yes [ ] No [ ] N/A | Zero software licensing cost (100% open-source stack + free Google Colab GPU option for training). |
| **Testing performed** | [x] Yes [ ] No | `dsp/test_audio.py` executed to validate Librosa loading and MFCC shape; initial model training tested. |

- **Guide Suggestions/Recommendation:** Complete `evaluate_model.py` on the stratified 20% test split, build the Streamlit visualization tabs (`app.py`), and ensure training and inference share the exact same DSP extractor.

---

## Page 15: End Semester Project Log

- **Month No:** `04` *(approx. November/December 2026)*
- **Date:** `[Enter End-Sem Review Date]`

### Technical Progress
| Activity | Remark |
| :--- | :--- |
| **Requirement analysis** | Finalized; verified all functional requirements for local upload, probability scoring, and spectral visualization. |
| **Design** | Finalized; unified DSP feature pipeline (`128` Log-Mel Mean/Std/Max -> `384-D`) across training, evaluation, and Streamlit UI. |
| **Coding** | Completed `app.py` (3 interactive visualization tabs + diagnostics JSON), `models/encoder.py`, `train.py`, and `evaluate_model.py`. |
| **Dataset preparation** | Completed; 1,866 training clips (`data/real`, `data/fake`) and 374 held-out test clips (`data/test/real`, `data/test/fake`) verified. |
| **Model development** | Trained `AudioDeepfakeClassifier` (49,409 params, `BCELoss`, `Adam lr=1e-3`) and saved portable CPU weights (`deepfake_classifier_clean.pt`). |
| **Testing** | Completed functional testing of `.wav`/`.mp3`/`.flac` inference in Streamlit, temp-file deletion, and stratified evaluation pipeline. |
| **Documentation** | Completed `project_visualizations_breakdown.md`, IEEE research paper draft, and Student Project Log Book. |

### Quality Check
| Quality Parameter | Check | Evidence/Remarks |
| :--- | :--- | :--- |
| **Environment considered** | [x] Yes [ ] No [ ] N/A | Low-compute CPU inference minimizes power draw compared to cloud-hosted large audio transformers. |
| **Sustainability considered** | [x] Yes [ ] No [ ] N/A | Modular Python codebase (`dsp/features.py`, `models/encoder.py`) allows drop-in model updates and dataset retraining. |
| **Safety considered** | [x] Yes [ ] No [ ] N/A | Try-except error handling in `app.py` and `encoder.py` prevents raw stack traces or crashes on malformed inputs. |
| **Security considered** | [x] Yes [ ] No [ ] N/A | Local-only execution (`localhost`); `finally` block guarantees deletion of temporary audio files even if inference fails. |
| **Ethics considered** | [x] Yes [ ] No [ ] N/A | Transparent confidence scores (`Real %` / `Fake %`) and visual spectral evidence prevent blind reliance on black-box verdicts. |
| **Cost considered** | [x] Yes [ ] No [ ] N/A | ₹0 direct software/API cost; runs locally on standard student laptops without paid cloud inference endpoints. |
| **Testing performed** | [x] Yes [ ] No | Verified `app.py` UI tabs, `evaluate_model.py` metrics script, and `dsp/test_audio.py`. |

- **Guide Suggestions/Recommendation:** Clearly distinguish implemented features (Log-Mel 384-D + PyTorch MLP + 3 Streamlit plots) from scaffolded Phase-2 extensions (Ollama LLM reasoning in `llm/chain.py`, silence trimming in `dsp/preprocess.py`) in final report and viva.

---

## Page 16: Project Completion Log

- **Project Start Date:** `27/07/2026`
- **Project Completion Date:** `[Enter Completion Date, e.g., 07/12/2026]`

### Sustainability
- **Resource consumption:** Minimal RAM and CPU footprint; the trained MLP checkpoint (`deepfake_classifier_clean.pt`) is ~200 KB with only 49,409 trainable parameters, requiring no dedicated GPU during inference.
- **Energy efficiency:** High; avoids remote cloud GPU round-trips and heavy multi-million-parameter end-to-end encoders at runtime by using compact 10-second 16 kHz Log-Mel statistical vectors.
- **Scalability:** Modular separation of `dsp/features.py`, `models/encoder.py`, and `model_training/train.py` enables seamless scaling to larger datasets (e.g., ASVspoof) or additional classifier heads.
- **Reusability:** Released under the permissive MIT License; `extract_mel_features()` and `AudioDeepfakeClassifier` can be directly reused across CLI scripts, batch evaluators, or future REST/LLM pipelines.
- **Environmental impact:** Positive/low carbon footprint due to lightweight CPU-only local inference and elimination of continuous cloud server hosting.

### Maintenance Plan
| Component | Maintenance Activity | Frequency |
| :--- | :--- | :--- |
| **Python Dependencies (`requirements.txt`)** | Check compatibility and security patches for `librosa`, `torch`, `numpy`, `streamlit` | Quarterly / Per Release |
| **Classifier Weights (`models/*.pt`)** | Retrain and validate model on newly emerging TTS/voice-cloning generators | Semi-Annually |
| **DSP Feature Extractor (`dsp/features.py`)** | Verify sample rate, Mel band settings (`n_mels=128`), and `nan_to_num` edge cases | On Feature Update |
| **Training & Eval Scripts (`model_training/`)** | Audit dataset splits and `scikit-learn` evaluation metrics against new corpora | Per Training Cycle |
| **Streamlit Dashboard (`app.py`)** | Test file uploader formats (`.wav`, `.mp3`, `.flac`) and `matplotlib` rendering | Monthly / UI Update |
| **Temporary Storage Cleanup** | Audit `finally: os.remove(tmp_audio_path)` behavior across exception paths | Per Code Change |
| **Scaffolded Modules (`llm/`, `tests/`)** | Implement Phase-2 Ollama LLM explanation chain and automated `pytest` suite | Next Milestone |

### Security Check
| Check | Status | Evidence |
| :--- | :---: | :--- |
| Local-only audio inference (zero cloud upload) | [x] | `app.py` and `models/encoder.py` execute strictly on local CPU with no external API calls. |
| Ephemeral temporary file deletion | [x] | `app.py` uses `tempfile.NamedTemporaryFile(delete=False)` cleaned in `finally: os.remove(tmp_audio_path)`. |
| Evaluation temporary file cleanup | [x] | `model_training/evaluate_model.py` deletes `/tmp/test_audio_{i}.wav` via `os.remove(temp_path)` after each sample. |
| File extension restriction on upload | [x] | `st.file_uploader` restricts input types strictly to `["wav", "mp3", "flac"]`. |
| Safe model weight loading on CPU | [x] | `torch.load(weights_path, map_location="cpu")` loads only `state_dict` parameters. |
| Numerical & empty-file input sanitization | [x] | `dsp/features.py` handles zero-length audio and applies `np.nan_to_num` to prevent NaN/Inf propagation. |
| No hardcoded API keys or user credentials | [x] | Inspected repository files; zero external keys, tokens, or telemetry endpoints exist. |

---

## Page 17: Safety Check, Ethics & Privacy Log, and Cost Analysis

### Safety Check
| Check | Status | Evidence |
| :--- | :---: | :--- |
| Exception handling during UI inference | [x] | `app.py` wraps inference in `try...except Exception` and displays controlled `st.error(...)` alerts. |
| Feature extraction fault tolerance | [x] | `models/encoder.py` and `model_training/train.py` catch read errors and fall back to zero-padded `(384,)` vectors. |
| Bounded audio duration loading | [x] | `librosa.load(..., sr=16000, duration=10.0)` prevents memory exhaustion from excessively long audio files. |
| Deterministic evaluation mode | [x] | `model.eval()` and `torch.no_grad()` disable dropout randomness and gradient allocation during inference. |
| Visual confidence transparency | [x] | Dashboard displays both `Real %` and `Fake %` with confidence deltas to discourage blind over-reliance. |
| Open-source license compliance | [x] | Project uses MIT License (`LICENSE`) and open-source Python packages with documented dependencies. |

### Ethics & Privacy Log
| Question | Yes/No/N/A | Evidence/Justification |
| :--- | :--- | :--- |
| **Is user consent required?** | Yes | Users explicitly choose and upload local audio files into the Streamlit interface for analysis. |
| **Is personal data collected?** | No | The application does not collect user names, accounts, logs, IP addresses, or persistent voice profiles. |
| **Is sensitive data collected?** | No | Uploaded voice clips may contain biometric voice traits, so they are processed ephemerally in-session and immediately deleted (`os.remove`), never stored or transmitted. |
| **Is data anonymized?** | N/A | No user database or telemetry storage exists; training/testing uses anonymized public benchmark samples (`garystafford/deepfake-audio-detection`). |
| **Are copyright issues addressed?** | Yes | Uses public academic/open-source datasets and standard open-source libraries (`librosa`, `PyTorch`, `Streamlit`). |
| **Are software licenses documented?** | Yes | Repository includes an explicit `LICENSE` file (MIT License, Copyright 2026) and `requirements.txt`. |
| **Is plagiarism checked?** | Yes | Source code, visualizations, and documentation are original implementations; standard mathematical formulas and third-party libraries are properly cited. |

### Cost Analysis
| Component | Estimated Cost | Actual Cost |
| :--- | :---: | :---: |
| Development Hardware (Existing Personal Laptop) | ₹ 0 (Existing) | ₹ 0 |
| Cloud GPU Training (`notebooks/train_colab.ipynb` – Google Colab Free Tier) | ₹ 0 | ₹ 0 |
| Core Python Libraries (`PyTorch`, `librosa`, `soundfile`, `numpy`, `scipy`, `scikit-learn`) | ₹ 0 | ₹ 0 |
| Web Dashboard Framework (`Streamlit`, `Matplotlib`) | ₹ 0 | ₹ 0 |
| Dataset (`garystafford/deepfake-audio-detection` via HuggingFace) | ₹ 0 | ₹ 0 |
| Cloud Hosting / External Inference APIs (Eliminated via Local-First Design) | ₹ 0 | ₹ 0 |
| **Total** | **₹ 0** | **₹ 0** |

- **Cost-saving strategy:** Adopted a 100% open-source software stack, leveraged Google Colab's free GPU tier for offline PyTorch training (`notebooks/train_colab.ipynb`), and engineered an ultra-compact 49,409-parameter MLP classifier so inference runs entirely on local CPUs without paid cloud hosting or commercial API fees.

---

## Pages 18–19: Sustainable Development Goals (SDG) Contribution Log — Detailed SDG Mapping

> Only **5 directly relevant SDGs** (**SDG 4, SDG 7, SDG 9, SDG 12, SDG 16**) are claimed, following the instruction: *"Students should not claim all 17 SDGs."*

| SDG | Environment | Sustainability | Safety | Security | Ethics | Cost |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SDG 1 – No Poverty** | Not claimed (N/A) | N/A | N/A | N/A | N/A | N/A |
| **SDG 2 – Zero Hunger** | Not claimed (N/A) | N/A | N/A | N/A | N/A | N/A |
| **SDG 3 – Good Health & Well-being** | Not claimed (N/A) | N/A | N/A | N/A | N/A | N/A |
| **SDG 4 – Quality Education** | Low-resource digital learning tool; zero paper/hardware waste. | Open-source code & `project_visualizations_breakdown.md` aid student/researcher learning. | Safe sandboxed demonstration of audio DSP without external network risks. | Offline execution protects student/lab voice samples during demos. | Promotes transparent AI education via visual Mean/Std/Max & spectrogram plots. | ₹0 cost enables free adoption in academic labs. |
| **SDG 5 – Gender Equality** | Not claimed (N/A) | N/A | N/A | N/A | N/A | N/A |
| **SDG 6 – Clean Water & Sanitation** | Not claimed (N/A) | N/A | N/A | N/A | N/A | N/A |
| **SDG 7 – Affordable & Clean Energy** | Reduces compute energy by avoiding large cloud GPU inference servers. | 49,409-parameter MLP executes efficiently on standard CPUs. | Bounded 10 s audio loading avoids hardware thermal/memory overload. | Local execution avoids energy-heavy continuous network polling. | Promotes responsible, energy-frugal AI ("Green AI") design. | Zero cloud compute billing for end users. |
| **SDG 8 – Decent Work & Economic Growth** | Not claimed (N/A) | N/A | N/A | N/A | N/A | N/A |
| **SDG 9 – Industry, Innovation & Infrastructure** | Minimal local footprint replaces heavy cloud ML pipelines. | Modular `dsp/` + `models/` architecture supports long-term upgrades. | Robust exception handling & NaN sanitization ensure reliable tooling. | Local-first architecture protects organizational voice communications. | Combines quantitative scoring with interpretable spectral visualizations. | Eliminates commercial API lock-in for startups/forensics teams. |
| **SDG 10 – Reduced Inequalities** | Not claimed (N/A) | N/A | N/A | N/A | N/A | N/A |
| **SDG 11 – Sustainable Cities & Communities** | Not claimed (N/A) | N/A | N/A | N/A | N/A | N/A |
| **SDG 12 – Responsible Consumption & Production** | Eliminates redundant cloud data storage via ephemeral temp files. | Reuses compact 384-D acoustic summaries and lightweight `.pt` weights (~200 KB). | Prevents silent data corruption via bounded input validation. | Immediate `os.remove` cleanup prevents residual disk bloat or leakage. | Transparently audits implemented vs. unimplemented system capabilities. | Maximizes utility on existing consumer hardware without upgrades. |
| **SDG 13 – Climate Action** | Not claimed (N/A) | N/A | N/A | N/A | N/A | N/A |
| **SDG 14 – Life Below Water** | Not claimed (N/A) | N/A | N/A | N/A | N/A | N/A |
| **SDG 15 – Life on Land** | Not claimed (N/A) | N/A | N/A | N/A | N/A | N/A |
| **SDG 16 – Peace, Justice & Strong Institutions** | Local digital forensics avoids centralized surveillance data centers. | Open-source anti-spoofing tools strengthen long-term media verification. | Protects citizens and organizations against voice-cloning fraud and impersonation. | Zero-cloud ingestion safeguards sensitive evidentiary/whistleblower audio. | Visual spectral evidence + confidence margins support accountable forensic review. | Free verification access for journalists, educators, and investigators. |
| **SDG 17 – Partnerships for the Goals** | Not claimed (N/A) | N/A | N/A | N/A | N/A | N/A |

---

## Page 20: SDG Performance Matrix

*(Rating Scale: `1 = Very Low`, `2 = Low`, `3 = Moderate`, `4 = High`, `5 = Very High`; non-claimed SDGs rated `1` across dimensions to reflect non-applicability.)*

| SDG | Environment | Sustainability | Safety | Security | Ethics | Cost | Overall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SDG 1 – No Poverty** | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| **SDG 2 – Zero Hunger** | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| **SDG 3 – Good Health & Well-being** | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| **SDG 4 – Quality Education** | 3 | 4 | 4 | 4 | 5 | 5 | 4 |
| **SDG 5 – Gender Equality** | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| **SDG 6 – Clean Water & Sanitation** | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| **SDG 7 – Affordable & Clean Energy** | 4 | 4 | 3 | 3 | 4 | 5 | 4 |
| **SDG 8 – Decent Work & Economic Growth** | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| **SDG 9 – Industry, Innovation & Infrastructure** | 4 | 5 | 4 | 5 | 4 | 5 | 5 |
| **SDG 10 – Reduced Inequalities** | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| **SDG 11 – Sustainable Cities & Communities** | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| **SDG 12 – Responsible Consumption & Production** | 4 | 4 | 4 | 4 | 4 | 5 | 4 |
| **SDG 13 – Climate Action** | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| **SDG 14 – Life Below Water** | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| **SDG 15 – Life on Land** | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| **SDG 16 – Peace, Justice & Strong Institutions** | 3 | 4 | 5 | 5 | 5 | 5 | 5 |
| **SDG 17 – Partnerships for the Goals** | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

---

## Page 21: SDG Claim Performance Matrix & Conclusion

### SDG Claim Performance Matrix *(Claimed SDGs Only — 5 of 17)*

| SDG | Environment | Sustainability | Safety | Security | Ethics | Cost | Overall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SDG 9 – Industry, Innovation & Infrastructure** | 4 | 5 | 4 | 5 | 4 | 5 | 5 |
| **SDG 16 – Peace, Justice & Strong Institutions** | 3 | 4 | 5 | 5 | 5 | 5 | 5 |
| **SDG 4 – Quality Education** | 3 | 4 | 4 | 4 | 5 | 5 | 4 |
| **SDG 7 – Affordable & Clean Energy** | 4 | 4 | 3 | 3 | 4 | 5 | 4 |
| **SDG 12 – Responsible Consumption & Production** | 4 | 4 | 4 | 4 | 4 | 5 | 4 |

### Conclusion
**ResistAudio-LLM** successfully demonstrates a practical, local-first audio deepfake detection and acoustic analysis pipeline engineered with privacy, interpretability, and computational frugality as core design principles. By converting 16 kHz audio into a compact 384-dimensional Log-Mel summary representation (`[128 Mean, 128 Std, 128 Max]`) via `dsp/features.py` and classifying it with a lightweight 49,409-parameter PyTorch MLP in `models/encoder.py`, the system achieves zero-cost CPU inference without sending sensitive voice recordings to external cloud APIs. Through the interactive Streamlit dashboard in `app.py`, analysts receive both quantitative authenticity/deepfake probability scores and visual forensic evidence (probability breakdown, 384-D feature curves, and 128-band Log-Mel spectrograms) alongside automatic temporary-file cleanup. Aligned primarily with **SDG 9**, **SDG 16**, **SDG 4**, **SDG 7**, and **SDG 12**, the project establishes an accessible, privacy-preserving foundation for combating synthetic speech fraud, with future extensions planned for local Ollama LLM explanation generation, automated unit testing, and cross-corpus benchmarking on datasets such as ASVspoof.

