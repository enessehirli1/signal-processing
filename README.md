# Signal Processing Projects: Activity Recognition & Voice Commands

Two real-time signal classification systems built end to end, from raw sensor/audio data to live inference:

| Project | Input | Best result | Real-time |
|---|---|---|---|
| [**Human Activity Recognition**](#-human-activity-recognition-imu) | 6-axis IMU (ESP32, serial) | **95.6 %** accuracy (BiLSTM + attention) | ✅ live ESP32 stream |
| [**Cascaded Voice Commands**](#-cascaded-voice-command-recognition-tr--en) | Microphone audio, 16 kHz | **95.1 % TR / 94.2 % EN** accuracy, < 0.7 s response | ✅ live microphone |

---

## 🏃 Human Activity Recognition (IMU)

Classifies **6 activities** (biceps curl, dumbbell shoulder shrug, front raise, lateral raise, sitting, walking) from a 3-axis gyroscope + 3-axis accelerometer, and compares classic ML against deep learning on both accuracy **and** inference cost.

**Pipeline**
1. **Preprocessing:** cleaning, `StandardScaler`, sliding windows of 50 samples with 50 % overlap → 12,268 windows (70/15/15 split)
2. **Classic ML:** 54 statistical features per window (9 stats × 6 channels), Random Forest / XGBoost / AdaBoost tuned with `GridSearchCV`
3. **Deep learning (PyTorch):**
   - **BiLSTM:** 3 stacked bidirectional layers + self-attention, residual connections, layer norm
   - **1D CNN:** ResNet-style residual blocks + Squeeze-and-Excitation attention + multi-scale kernels
   - label smoothing, gradient clipping, early stopping, augmentation (scaling, noise, time shift)
4. **Real-time inference:** reads IMU samples from an **ESP32 over serial**, runs a sliding window and prints predictions with confidence and latency
5. **PyQt5 GUI:** model selection, CSV upload, batch prediction, metrics dashboard with confusion matrix

**Results (test set, 1,841 windows)**

| Model | Accuracy | Macro-F1 | Latency |
|---|---|---|---|
| BiLSTM + attention | **95.60 %** | **0.956** | 7.2 ms |
| ResNet-style 1D CNN | 95.06 % | 0.951 | 6.5 ms |
| XGBoost | 94.46 % | 0.945 | **0.48 ms** |
| Random Forest | 92.72 % | 0.928 | 27.3 ms |
| AdaBoost | 82.29 % | 0.827 | 15.1 ms |

**Takeaway:** deep models win on accuracy, but XGBoost gets within ~1 % at **~15× lower latency**, which makes it the better choice for edge devices. Front raise vs. lateral raise is the hardest pair because the arm motion is so similar.

| Script | Purpose |
|---|---|
| `01_eda.py` | Exploratory data analysis |
| `02_preprocessing.py` | Cleaning, normalization, windowing, feature extraction |
| `03_traditional_ml.py` | RF / XGBoost / AdaBoost training and evaluation |
| `04_deep_learning.py` | BiLSTM and 1D CNN training |
| `05_model_comparison.py` | Accuracy vs. efficiency comparison of all models |
| `06_gui.py` | PyQt5 desktop app |
| `07_realtime.py` | Live inference from ESP32 (`--port COM8 --model LSTM`) |

---

## 🎙️ Cascaded Voice Command Recognition (TR / EN)

An **offline, bilingual** voice command recognizer with **66 Turkish and 69 English commands**, built as a two-stage cascade:

```
audio (16 kHz) → band-pass 100–6000 Hz → Stage 1: 1 s windows, 0.1 s hop → MFCC/MEL → Random Forest
                                       → Stage 2: drop silence, weighted voting (frequency × probability) → command + confidence
```

- **Class balancing:** SMOTE on command classes, silence class downsampled
- **Stage 1 models compared:** Random Forest, KNN, MLP on MFCC vs. MEL features
- **Stage 2** turns noisy window-level predictions (~50–60 % accuracy) into reliable file-level decisions (**~95 %**)
- **Live microphone mode:** energy-based voice activity detection, non-blocking audio stream, no push-to-talk

**Results (held-out test files, stratified 80/20)**

| | Turkish | English |
|---|---|---|
| Accuracy | **95.10 %** | **94.20 %** |
| Macro-F1 | 0.95 | 0.94 |
| Avg. response time | 0.689 s | 0.675 s |

| Script | Purpose |
|---|---|
| `06_crop_and_pad.py` | Segment extraction with silence padding *(course-provided)* |
| `08_train_test.py` | Feature extraction, SMOTE, model training and reporting |
| `09_testfromrecord.py` | Playback inference with Stage 2 *(course-provided, extended)* |
| `10_word_level_analysis.py` | Word-level prediction statistics |
| `11_mic_realtime.py` | Live microphone recognition |
| `12_evaluate_cascaded_system.py` | End-to-end accuracy and response-time evaluation |

---

## ⚙️ Setup

```bash
pip install -r requirements.txt
```

Datasets and trained models are **not included** in this repository. Scripts expect data paths to be configured at the top of each file.

## 👥 Team

Developed with Ezgi Çoban as part of a university signal processing course.
