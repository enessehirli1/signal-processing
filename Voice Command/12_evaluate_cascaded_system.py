# -*- coding: utf-8 -*-

"""
11 - Cascaded System Evaluation with Response Time Measurement

Goal:
- Properly evaluate the complete 2-stage cascaded system
- Measure TR_accuracy, EN_accuracy
- Measure TR_response_time, EN_response_time
- Calculate ranking score: (TR_acc * EN_acc) / (TR_time * EN_time)
- Use mandatory protocol: seed=47, 80/20 split, stratified

Response Time Definition:
- Time from audio start to Stage 2 final decision output
- Averaged over all test samples
"""

import os
import glob
import time
import json
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import joblib
from scipy.signal import butter, filtfilt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from collections import defaultdict, Counter
import warnings

warnings.filterwarnings("ignore")

"""
Configuration
"""
MODELS_SEARCH_DIR = "reports"
DATA_FOLDER_TR = "Noisy_16kHz_Padded_Segments_TR"
DATA_FOLDER_EN = "Noisy_16kHz_Padded_Segments_EN"

REQUEST_WINDOW_SEC = 1.0
REQUEST_FEATURE = None  # Let system pick best
REQUEST_HOP_SEC = 0.1

# Mandatory evaluation protocol
RANDOM_STATE = 47
TEST_SIZE = 0.20

# Stage 2 parameters (must match training setup)
PAD_SIL_SEC = 1.5
MID_MIN_COVER_RATIO = 0.5

# Stage 2 aggregation
AGGREGATION_WINDOW_SEC = 2.0
MIN_COMMAND_CONFIDENCE = 0.3
SILENCE_THRESHOLD_RATIO = 0.7

# Bandpass
BP_FMIN = 100.0
BP_FMAX = 6000.0
BP_ORDER = 6

# Output
RESULTS_DIR = "evaluation_results"


def butter_bandpass_filter(y, sr, fmin=BP_FMIN, fmax=BP_FMAX, order=BP_ORDER):
    """Apply bandpass filter"""
    nyq = 0.5 * sr
    b, a = butter(order, [fmin / nyq, fmax / nyq], btype="band")
    return filtfilt(b, a, y).astype(np.float32)


def mel_features_from_window(w, sr, n_fft, hop_len_feat, n_mels, fmin, fmax):
    """Extract MEL features"""
    S = librosa.feature.melspectrogram(
        y=w, sr=sr, n_fft=n_fft, hop_length=hop_len_feat,
        n_mels=n_mels, fmin=fmin, fmax=fmax, power=2.0, center=False
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    return S_db.flatten().astype(np.float32)


def mfcc_features_from_window(w, sr, n_fft, hop_len_feat, n_mfcc):
    """Extract MFCC features"""
    mfcc = librosa.feature.mfcc(
        y=w, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft,
        hop_length=hop_len_feat, center=False
    )
    return mfcc.flatten().astype(np.float32)


def pick_model_path(models_root, lang, window_sec, feature=None):
    """Select best model"""
    win_tag = f"_win{window_sec:.1f}_"
    lang_tag = f"best_{lang}_"
    feature_tag = f"feat-{feature}" if feature else None
    
    candidates = []
    for p in glob.glob(os.path.join(models_root, "**", "*.joblib"), recursive=True):
        bn = os.path.basename(p)
        if (lang_tag in bn) and (win_tag in bn):
            if feature_tag and (feature_tag not in bn):
                continue
            candidates.append(p)
    
    if not candidates:
        return None
    candidates.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    return candidates[0]


def load_bundle(model_path):
    """Load model bundle"""
    b = joblib.load(model_path)
    if "pipeline" not in b:
        raise ValueError("Invalid model bundle")
    return b


def discover_class_dirs(root):
    """Find class directories"""
    out = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.isdir(d):
            base = os.path.basename(d)
            if base.isdigit():
                out.append((int(base), d))
    return out


def filename_matches_language(basename, lang_code):
    """Check if filename matches language"""
    if lang_code == "TR":
        return basename.startswith("TR_")
    if lang_code == "EN":
        return basename.startswith("EN_")
    return True


def overlap_ratio(a_start, a_end, b_start, b_end):
    """Calculate overlap ratio"""
    left = max(a_start, b_start)
    right = min(a_end, b_end)
    inter = max(0.0, right - left)
    return inter / max(1e-9, (a_end - a_start))


def get_true_label_for_file(wav_path, file_duration_sec):
    """
    Get true label from parent folder and determine which parts are command vs silence.
    Returns (true_class, middle_start, middle_end) where middle region contains the command.
    """
    parent = os.path.basename(os.path.dirname(wav_path))
    true_class = int(parent) if parent.isdigit() else None
    
    if true_class is None:
        return None, None, None
    
    mid_start = PAD_SIL_SEC
    mid_end = max(PAD_SIL_SEC, file_duration_sec - PAD_SIL_SEC)
    
    return true_class, mid_start, mid_end


def window_iter_full(y, win_len, hop_len):
    """Generate windows"""
    L = len(y)
    start = 0
    while start < L:
        end = start + win_len
        if end <= L:
            w = y[start:end]
        else:
            w = np.zeros(win_len, dtype=np.float32)
            seg = y[start:]
            w[:len(seg)] = seg
        yield start, end, w
        start += hop_len


class Stage2Aggregator:
    """Stage 2 NLP-based aggregation"""
    
    def __init__(self, window_sec, min_confidence, silence_threshold, label_map):
        self.window_sec = window_sec
        self.min_confidence = min_confidence
        self.silence_threshold = silence_threshold
        self.label_map = label_map
        self.predictions = []
        
    def add_prediction(self, timestamp, pred_class, pred_prob):
        """Add Stage 1 prediction"""
        self.predictions.append((timestamp, pred_class, pred_prob))
        
        cutoff_time = timestamp - self.window_sec
        self.predictions = [(t, c, p) for t, c, p in self.predictions if t >= cutoff_time]
    
    def get_final_command(self):
        """Apply Stage 2 decision logic with TF-IDF-like weighting"""
        if not self.predictions:
            return 0, 0.0
        
        all_preds = [c for _, c, _ in self.predictions]
        silence_count = sum(1 for c in all_preds if c == 0)
        silence_ratio = silence_count / len(all_preds)
        
        if silence_ratio >= self.silence_threshold:
            return 0, 1.0
        
        command_preds = [(c, p) for _, c, p in self.predictions if c != 0]
        
        if not command_preds:
            return 0, 1.0
        
        # Weighted voting: frequency * average probability
        class_scores = defaultdict(lambda: {'count': 0, 'prob_sum': 0.0})
        
        for cmd, prob in command_preds:
            class_scores[cmd]['count'] += 1
            class_scores[cmd]['prob_sum'] += prob
        
        weighted_scores = {}
        for cmd, stats in class_scores.items():
            avg_prob = stats['prob_sum'] / stats['count']
            frequency_weight = stats['count'] / len(command_preds)
            weighted_scores[cmd] = frequency_weight * avg_prob
        
        if not weighted_scores:
            return 0, 1.0
        
        best_cmd = max(weighted_scores.items(), key=lambda x: x[1])
        final_class = best_cmd[0]
        final_confidence = best_cmd[1]
        
        if final_confidence < self.min_confidence:
            return 0, final_confidence
        
        return final_class, final_confidence


def evaluate_file_with_cascaded_system(wav_path, bundle, hop_sec):
    """
    Evaluate single file with full cascaded system.
    Returns (true_label, predicted_label, response_time)
    
    Response time = time when Stage 2 first outputs the final command
    """
    pipeline = bundle["pipeline"]
    feature_type = bundle.get("feature_type", "MEL").upper()
    label_map = bundle.get("label_map", {})
    sr = int(bundle.get("sr", 16000))
    
    window_sec = float(bundle.get("window_sec", 1.0))
    win_samples = int(window_sec * sr)
    hop_samples = int(hop_sec * sr)
    
    n_fft = int(bundle.get("n_fft", 1024))
    hop_len_feat = int(bundle.get("hop_len_feat", n_fft // 2))
    n_mels = int(bundle.get("n_mels", 20))
    n_mfcc = int(bundle.get("n_mfcc", 20))
    fmin_mel = int(bundle.get("fmin_mel", 100))
    fmax_mel = int(bundle.get("fmax_mel", 6000))
    
    # Load audio
    y, _ = librosa.load(wav_path, sr=sr)
    duration = len(y) / sr
    
    # Get true label
    true_class, mid_start, mid_end = get_true_label_for_file(wav_path, duration)
    
    if true_class is None:
        return None, None, None
    
    # Apply filter
    y_filtered = butter_bandpass_filter(y, sr)
    
    # Initialize Stage 2
    stage2 = Stage2Aggregator(
        window_sec=AGGREGATION_WINDOW_SEC,
        min_confidence=MIN_COMMAND_CONFIDENCE,
        silence_threshold=SILENCE_THRESHOLD_RATIO,
        label_map=label_map
    )
    
    # Process windows
    start_time = time.time()
    response_time = None
    final_prediction = 0
    
    for start, end, w in window_iter_full(y_filtered, win_samples, hop_samples):
        current_time = start / sr
        
        # Extract features
        if feature_type == "MEL":
            fv = mel_features_from_window(w, sr, n_fft, hop_len_feat, n_mels, fmin_mel, fmax_mel)
        else:
            fv = mfcc_features_from_window(w, sr, n_fft, hop_len_feat, n_mfcc)
        
        X = fv.reshape(1, -1)
        
        # Stage 1 prediction
        if hasattr(pipeline, "predict_proba"):
            proba = pipeline.predict_proba(X)[0]
            pred = int(np.argmax(proba))
            prob = float(np.max(proba))
        else:
            pred = int(pipeline.predict(X)[0])
            prob = 1.0
        
        # Add to Stage 2
        stage2.add_prediction(current_time, pred, prob)
        
        # Get Stage 2 decision
        stage2_class, stage2_conf = stage2.get_final_command()
        
        # Record response time when first non-silence command is detected
        if response_time is None and stage2_class != 0:
            response_time = time.time() - start_time
            final_prediction = stage2_class
            break
    
    # If no command detected, use end of file time
    if response_time is None:
        response_time = time.time() - start_time
        final_prediction = stage2.get_final_command()[0]
    
    return true_class, final_prediction, response_time


def collect_test_files(data_folder, lang_code):
    """Collect all test files"""
    class_dirs = discover_class_dirs(data_folder)
    
    all_files = []
    for seg_label, seg_dir in class_dirs:
        wavs = sorted(glob.glob(os.path.join(seg_dir, "*.wav")))
        for wp in wavs:
            if filename_matches_language(os.path.basename(wp), lang_code):
                all_files.append((wp, seg_label))
    
    return all_files


def evaluate_language(lang_code, data_folder):
    """
    Evaluate complete cascaded system for one language.
    Returns (accuracy, avg_response_time, metrics_dict)
    """
    print(f"\n{'='*60}")
    print(f"EVALUATING {lang_code} CASCADED SYSTEM")
    print(f"{'='*60}\n")
    
    # Load model
    model_path = pick_model_path(MODELS_SEARCH_DIR, lang_code, REQUEST_WINDOW_SEC, REQUEST_FEATURE)
    
    if model_path is None:
        raise FileNotFoundError(f"No model found for {lang_code}")
    
    print(f"Model: {model_path}")
    bundle = load_bundle(model_path)
    
    print(f"Feature: {bundle.get('feature_type', '?')}")
    print(f"Window: {bundle.get('window_sec', '?')}s\n")
    
    # Collect files
    all_files = collect_test_files(data_folder, lang_code)
    print(f"Total files found: {len(all_files)}")
    
    # Split train/test with stratified sampling
    file_paths = [f[0] for f in all_files]
    labels = [f[1] for f in all_files]
    
    _, test_files, _, test_labels = train_test_split(
        file_paths, labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels
    )
    
    print(f"Test set size: {len(test_files)} files\n")
    
    # Evaluate each test file
    true_labels = []
    pred_labels = []
    response_times = []
    
    print("Processing test files...")
    for i, (wav_path, true_label) in enumerate(zip(test_files, test_labels), 1):
        true_cls, pred_cls, resp_time = evaluate_file_with_cascaded_system(
            wav_path, bundle, hop_sec=REQUEST_HOP_SEC
        )
        
        if true_cls is not None:
            true_labels.append(true_cls)
            pred_labels.append(pred_cls)
            response_times.append(resp_time)
        
        if i % 10 == 0:
            print(f"  Processed {i}/{len(test_files)} files...")
    
    # Calculate metrics
    accuracy = accuracy_score(true_labels, pred_labels)
    avg_response_time = np.mean(response_times)
    
    print(f"\n{'='*60}")
    print(f"RESULTS FOR {lang_code}")
    print(f"{'='*60}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Average Response Time: {avg_response_time:.4f} seconds")
    print(f"Test samples: {len(true_labels)}")
    
    # Classification report
    report = classification_report(true_labels, pred_labels, zero_division=0)
    print(f"\nClassification Report:\n{report}")
    
    # Confusion matrix
    cm = confusion_matrix(true_labels, pred_labels)
    
    metrics = {
        "language": lang_code,
        "accuracy": float(accuracy),
        "avg_response_time": float(avg_response_time),
        "test_samples": len(true_labels),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "model_path": model_path,
        "feature_type": bundle.get("feature_type", "?"),
        "classification_report": report,
        "confusion_matrix": cm.tolist()
    }
    
    return accuracy, avg_response_time, metrics


def main():
    """Main evaluation routine"""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    print(f"\n{'#'*60}")
    print("CASCADED VOICE COMMAND SYSTEM - MANDATORY EVALUATION")
    print(f"{'#'*60}")
    print(f"Random seed: {RANDOM_STATE}")
    print(f"Train/Test split: {int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)}")
    print(f"Stratified: Yes")
    print(f"Stage 2 aggregation window: {AGGREGATION_WINDOW_SEC}s")
    print(f"{'#'*60}\n")
    
    # Evaluate TR
    tr_acc, tr_time, tr_metrics = evaluate_language("TR", DATA_FOLDER_TR)
    
    # Evaluate EN
    en_acc, en_time, en_metrics = evaluate_language("EN", DATA_FOLDER_EN)
    
    # Calculate ranking score
    ranking_score = (tr_acc * en_acc) / (tr_time * en_time)
    
    print(f"\n{'='*60}")
    print("FINAL RANKING SCORE")
    print(f"{'='*60}")
    print(f"TR Accuracy: {tr_acc:.4f}")
    print(f"EN Accuracy: {en_acc:.4f}")
    print(f"TR Response Time: {tr_time:.4f}s")
    print(f"EN Response Time: {en_time:.4f}s")
    print(f"\nRanking Score = (TR_acc × EN_acc) / (TR_time × EN_time)")
    print(f"Ranking Score = ({tr_acc:.4f} × {en_acc:.4f}) / ({tr_time:.4f} × {en_time:.4f})")
    print(f"Ranking Score = {ranking_score:.6f}")
    print(f"{'='*60}\n")
    
    # Save results
    final_results = {
        "evaluation_protocol": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "stratified": True
        },
        "TR": tr_metrics,
        "EN": en_metrics,
        "ranking_score": {
            "TR_accuracy": float(tr_acc),
            "EN_accuracy": float(en_acc),
            "TR_response_time": float(tr_time),
            "EN_response_time": float(en_time),
            "score": float(ranking_score)
        }
    }
    
    results_path = os.path.join(RESULTS_DIR, "cascaded_system_evaluation.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(final_results, f, ensure_ascii=False, indent=2)
    
    print(f"Results saved to: {results_path}")
    
    # Save summary CSV
    summary_df = pd.DataFrame([
        {
            "Language": "TR",
            "Accuracy": tr_acc,
            "Response_Time_sec": tr_time,
            "Test_Samples": tr_metrics["test_samples"]
        },
        {
            "Language": "EN",
            "Accuracy": en_acc,
            "Response_Time_sec": en_time,
            "Test_Samples": en_metrics["test_samples"]
        }
    ])
    
    summary_path = os.path.join(RESULTS_DIR, "evaluation_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Summary saved to: {summary_path}\n")


if __name__ == "__main__":
    main()