# 🎙️ ResistAudio-LLM | Comprehensive Visualization Breakdown & PPT Guide

This document provides a detailed breakdown of all audio visualisations, feature extraction algorithms, and neural network input representations used in the **ResistAudio-LLM** Deepfake Detection project.

---

## 1. 🔍 Detailed Technical Breakdown: 384-Dimensional Log-Mel Feature Vector

Our deepfake classification architecture (`AudioDeepfakeClassifier`) accepts a fixed-length **384-dimensional vector** representing the acoustic signature of an audio clip. Here is the step-by-step mathematical and algorithmic derivation:

```
Raw Audio Signal y(t) [16kHz] 
   └──> Short-Time Fourier Transform (STFT)
          └──> Mel Filterbank (128 Bands)
                 └──> Log-Mel Spectrogram L(f_mel, t) [Shape: 128 x T]
                        ├──> Temporal Mean μ (128) ──┐
                        ├──> Temporal Std  σ (128) ──┼──> Concatenate ──> 384-D Vector x
                        └──> Temporal Max  m (128) ──┘
```

### Step-by-Step Derivation

1. **Audio Loading & Resampling**:
   - Audio signal $y(t)$ is loaded at a normalized sampling rate $f_s = 16,000\text{ Hz}$ for up to $10.0\text{ seconds}$ ($N = 160,000$ discrete samples).

2. **Mel Filterbank Projection (128 Mel Bands)**:
   - The linear frequency spectrum (0 to 8000 Hz) is mapped to the human auditory **Mel Scale**:
     $$M(f) = 2595 \cdot \log_{10}\left(1 + \frac{f}{700}\right)$$
   - $128$ triangular Mel filters aggregate raw STFT energy into perceptual frequency bins, producing Mel Spectrogram matrix $S \in \mathbb{R}^{128 \times T}$.

3. **Power-to-Decibel Conversion (Log-Mel)**:
   - Applies logarithmic dynamic range compression:
     $$L(i, t) = 10 \cdot \log_{10}\left(\frac{S(i, t)}{\max(S)}\right)$$
     yielding Log-Mel Spectrogram matrix $L \in \mathbb{R}^{128 \times T}$ where $i \in \{1, \dots, 128\}$ is the Mel band index and $t \in \{1, \dots, T\}$ is time frame.

4. **Temporal Summarization (Mean, Std, Max)**:
   - To make the input fixed-size regardless of audio duration $T$, three statistical metrics are computed along time axis ($t$):
     - **Mean Vector ($\boldsymbol{\mu} \in \mathbb{R}^{128}$)**: Captures average energy distribution across frequencies.
       $$\mu_i = \frac{1}{T} \sum_{t=1}^{T} L(i, t)$$
     - **Standard Deviation Vector ($\boldsymbol{\sigma} \in \mathbb{R}^{128}$)**: Captures dynamic variation and temporal energy fluctuation.
       $$\sigma_i = \sqrt{\frac{1}{T} \sum_{t=1}^{T} \left(L(i, t) - \mu_i\right)^2}$$
     - **Maximum Vector ($\mathbf{m} \in \mathbb{R}^{128}$)**: Captures peak vocal intensity per Mel band.
       $$m_i = \max_{1 \le t \le T} L(i, t)$$

5. **384-D Feature Concatenation**:
   - The three 128-element vectors are concatenated:
     $$\mathbf{x} = [\mu_1, \dots, \mu_{128} \,;\, \sigma_1, \dots, \sigma_{128} \,;\, m_1, \dots, m_{128}]^T \in \mathbb{R}^{384}$$
   - **Indices 0–127**: Mean spectral envelope.
   - **Indices 128–255**: Temporal standard deviation.
   - **Indices 256–383**: Peak spectral energy envelope.

---

## 2. 📊 Breakdown of Implemented Visualizations in Code

Below are the **3 visualizations currently implemented and active** in the project's dashboard (`app.py`).

---

### Visualization 1: Score Distribution Bar Chart (Real vs. Fake Likelihood)

- **Status**: ✅ **Currently Implemented** (in `app.py`, Tab 1)
- **X-axis**: Classification Probability Percentage ($0\%$ to $100\%$).
- **Y-axis**: Audio Categories (`Real / Bonafide`, `Fake / Synthetic`).
- **Colors / Intensity**:
  - 🟢 **Emerald Green (`#2ecc71`)**: Represents dominant **Real / Bonafide** confidence.
  - 🔴 **Crimson Red (`#e74c3c`)**: Represents dominant **Fake / Synthetic** confidence.
  - 🔘 **Grey (`#95a5a6`)**: Represents low/non-predicted category percentage.
- **Observed Patterns in Real vs. Deepfake Audio**:
  - **Real Voice**: High Authentic score ($>70\%$), low Deepfake score ($<30\%$).
  - **Deepfake Voice**: High Synthetic score ($>70\%$), low Authentic score ($<30\%$).
- **Why It Is Useful for Deepfake Detection**:
  Provides non-technical users and forensic evaluators an instant, readable decision margin and confidence percentage.
- **Short PPT Explanation (2–3 lines)**:
  > A dual-bar horizontal chart displaying the network's classification probabilities for Real vs. Synthetic audio. It highlights the model's confidence margin with color-coded thresholding for immediate visual verification.

---

### Visualization 2: 384-Dimensional Acoustic Feature Vector Plot

- **Status**: ✅ **Currently Implemented** (in `app.py`, Tab 2)
- **X-axis**: Vector Dimension Index ($0$ to $383$).
- **Y-axis**: Acoustic Feature Magnitude in decibels ($\text{dB}$).
- **Colors / Intensity**:
  - 🔵 **Blue Line**: Dimensions $0–127$ ($\text{Log-Mel Mean} \, \boldsymbol{\mu}$).
  - 🟠 **Orange Line**: Dimensions $128–255$ ($\text{Log-Mel Std} \, \boldsymbol{\sigma}$).
  - 🟣 **Purple Line**: Dimensions $256–383$ ($\text{Log-Mel Max} \, \mathbf{m}$).
- **Observed Patterns in Real vs. Deepfake Audio**:
  - **Real Voice**: Smooth, natural spectral energy decline across higher frequencies; natural fluctuation in standard deviation ($\sigma$) due to dynamic human breath and pitch variations.
  - **Deepfake Voice**: Unnatural spikes, over-smoothed flat zones in $\sigma$, spectral cutoff (sharp energy collapse above 16kHz/24kHz due to vocoder upsampling artifacts), and unnatural uniform energy across high mel bands.
- **Why It Is Useful for Deepfake Detection**:
  Converts variable time-domain audio into a static 384-point acoustic fingerprint. Exposes neural text-to-speech (TTS) and voice conversion (VC) compression/vocoder anomalies.
- **Short PPT Explanation (2–3 lines)**:
  > A tri-color line chart plotting the 384 summary features ($\text{Mean}$, $\text{Std}$, $\text{Max}$) derived from 128 Mel frequency bands. It reveals unnatural energy cutoffs and dynamic range compression typical of synthetic speech vocoders.

---

### Visualization 3: Log-Mel Acoustic Spectrogram

- **Status**: ✅ **Currently Implemented** (in `app.py`, Tab 3)
- **X-axis**: Time in seconds ($0.0\text{ s}$ to $10.0\text{ s}$).
- **Y-axis**: Log-scaled Mel Frequency in Hertz ($\text{Hz}$) across 128 Mel bands ($0\text{ Hz}$ to $8000\text{ Hz}$).
- **Colors / Intensity**: Energy level in decibels ($\text{dB}$) mapped using the `Viridis` color palette (dark purple/blue = quiet/silence, bright yellow/green = high energy vocal formants).
- **Observed Patterns in Real vs. Deepfake Audio**:
  - **Real Voice**: Continuous pitch contours (harmonics), natural formant transitions, realistic background noise floor, soft high-frequency energy rolloff.
  - **Deepfake Voice**: Horizontal robotic streaks (vocoder buzzing), phase artifacts, abrupt spectral drop-offs at higher frequencies, over-smoothed formant transitions.
- **Why It Is Useful for Deepfake Detection**:
  Visualizes time-frequency energy distribution. Neural audio generators often struggle to replicate high-frequency vocal harmonics and natural micro-pauses.
- **Short PPT Explanation (2–3 lines)**:
  > A 2D time-frequency energy heatmap using log-scaled Mel filterbanks. It exposes vocoder phase artifacts, artificial harmonic ringing, and missing high-frequency vocal details in synthetic audio.

---

## 3. ⚠️ Visualizations Not Currently Implemented in Codebase

To ensure absolute accuracy for your presentation, the following visualizations are **not currently generated in the dashboard**:

| Visualization | Current Status in Codebase | Notes |
| :--- | :--- | :--- |
| **Raw Time-Domain Waveform** | ⚠️ Not Currently Implemented | Audio playback widget (`st.audio`) is used instead of a waveform graph plot. |
| **Confusion Matrix Heatmap** | ⚠️ Not Currently Implemented in UI | Matrix values are printed in CLI text format by `model_training/evaluate_model.py`. |
| **ROC-AUC & Precision-Recall Curves** | ⚠️ Not Currently Implemented | Evaluation script prints text metrics (`Accuracy`, `F1`, `Recall`, `Precision`). |
| **t-SNE / UMAP Latent Embeddings** | ⚠️ Not Currently Implemented | Dimensionality reduction clustering plots are not in the current pipeline. |

---

## 4. 🖼️ PPT-Ready Presentation Slide Outline

Here is a recommended slide structure for your PPT:

### Slide 1: Feature Extraction Pipeline — 384-D Acoustic Vector
- **Slide Title**: *Acoustic Feature Extraction: From Audio to 384-D Vector*
- **Key Points**:
  - Audio resampled to 16 kHz & converted to 128-band Log-Mel Spectrogram.
  - Time-axis collapsed into 3 complementary statistical metrics: **Mean** ($\mu$), **Std** ($\sigma$), **Max** ($m$).
  - Produces a robust 384-element acoustic signature ($\mathbf{x} \in \mathbb{R}^{384}$) fed directly into PyTorch classifier.

### Slide 2: Log-Mel Spectrogram Analysis
- **Slide Title**: *Log-Mel Spectrogram: Time-Frequency Forensics*
- **Key Points**:
  - **X-axis**: Time ($\text{seconds}$) | **Y-axis**: Frequency ($\text{Mel Hz}$) | **Colors**: Power ($\text{dB}$).
  - Identifies vocoder synthesis artifacts, high-frequency spectral cutoffs, and unnatural harmonic buzzing.
  - Serves as the primary 2D representation for acoustic feature extraction.

### Slide 3: 384-Dimensional Acoustic Feature Plot
- **Slide Title**: *384-D Feature Representation: Exposing Vocoder Anomalies*
- **Key Points**:
  - **X-axis**: Vector Index ($0–383$) | **Y-axis**: Feature Intensity ($\text{dB}$).
  - Plots 3 distinct curves: Mean spectral power, dynamic variance (std), and peak power (max).
  - Highlights synthetic audio traits: compressed dynamic range, unnatural std spikes, and spectral truncation.

### Slide 4: Real vs. Synthetic Score Breakdown
- **Slide Title**: *Classification Decision & Authenticity Scoring*
- **Key Points**:
  - **Authenticity Score**: Probability ($P_{\text{Real}} = 1 - P_{\text{Fake}}$) that voice is genuine human.
  - Dual-bar probability chart provides intuitive decision margin for forensic evaluation.
  - Color-coded indicators ensure rapid visual verification (Green = Bonafide, Red = Deepfake).
