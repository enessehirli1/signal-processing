# -*- coding: utf-8 -*-

"""
09 - Playback Inference with Cascaded Stage 2 (Updated)

This script demonstrates proper 2-stage cascaded inference:
- Stage 1: Sliding-window ML predictions
- Stage 2: NLP-based aggregation with TF-IDF-like weighting

Key improvements over original:
- Proper Stage 2 implementation with temporal aggregation
- Weighted voting (frequency × probability)
- Configurable aggregation window
- Clear separation between Stage 1 and Stage 2 outputs
"""

import os
import glob
import time
import numpy as np
import librosa
import sounddevice as sd
import joblib
from scipy.signal import butter, filtfilt
from collections import defaultdict

"""
Configuration
"""
DATA_FOLDER_TR = "Noisy_16kHz_Padded_Segments_TR"
DATA_FOLDER_EN = "Noisy_16kHz_Padded_Segments_EN"

LANGUAGE = "EN"  # "TR" or "EN"
TEST_FILENAME = r"1\EN_201805074_001_1.wav"

MODELS_SEARCH_DIR = "reports"
REQUEST_WINDOW_SEC = 1.0
REQUEST_FEATURE = None  # None, "MEL", or "MFCC"
REQUEST_HOP_SEC = 0.1

# Stage 2 settings
AGGREGATION_WINDOW_SEC = 2.0  # Aggregate last N seconds of predictions
MIN_COMMAND_CONFIDENCE = 0.3  # Minimum confidence to output command
SILENCE_THRESHOLD_RATIO = 0.7  # If >70% silence in window, output silence

# Display settings
PRINT_EVERY_N = 1
PRINT_STAGE1 = True  # Show Stage 1 window predictions
PRINT_STAGE2 = True  # Show Stage 2 final decisions

# Ground truth settings
PRINT_GT = True
TRUE_LABEL_FROM_FOLDER = True
TRUE_LABEL_OVERRIDE = None
PAD_SIL_SEC = 1.5
MID_MIN_COVER_RATIO = 0.5

# Bandpass filter
BP_FMIN = 100.0
BP_FMAX = 6000.0
BP_ORDER = 6


# Build WAV path
if LANGUAGE == "TR":
    base_folder = DATA_FOLDER_TR
else:
    base_folder = DATA_FOLDER_EN
WAV_PATH = os.path.join(base_folder, TEST_FILENAME)


def butter_bandpass_filter(y, sr, fmin=BP_FMIN, fmax=BP_FMAX, order=BP_ORDER):
    """Apply Butterworth bandpass filter"""
    nyq = 0.5 * sr
    b, a = butter(order, [fmin / nyq, fmax / nyq], btype="band")
    return filtfilt(b, a, y).astype(np.float32)


def window_iter_full(y, win_len, hop_len):
    """Generate windows with zero-padding for last window"""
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


def overlap_ratio(a_start, a_end, b_start, b_end):
    """Calculate overlap ratio"""
    left = max(a_start, b_start)
    right = min(a_end, b_end)
    inter = max(0.0, right - left)
    return inter / max(1e-9, (a_end - a_start))


def gt_label_for_window(start_sec, end_sec, file_duration_sec, true_class_label):
    """Ground truth label for window (padded segment rule)"""
    mid_start = PAD_SIL_SEC
    mid_end = max(PAD_SIL_SEC, file_duration_sec - PAD_SIL_SEC)
    r_mid = overlap_ratio(start_sec, end_sec, mid_start, mid_end)
    return int(true_class_label) if r_mid >= MID_MIN_COVER_RATIO else 0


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


def infer_true_label_from_path(wav_path):
    """Infer true label from parent folder"""
    parent = os.path.basename(os.path.dirname(wav_path))
    return int(parent) if parent.isdigit() else None


def pick_model_path(models_root, lang, window_sec, feature=None):
    """Select newest matching model"""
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
        raise ValueError("Invalid model bundle - missing pipeline")
    return b


class Stage2Aggregator:
    """
    Stage 2: NLP-based Decision Module
    
    Implements:
    - Temporal aggregation over a sliding window
    - Silence removal
    - Weighted voting using TF-IDF-inspired approach:
      * Term Frequency: how often a command appears
      * Inverse Document Frequency: average prediction confidence
    - Configurable thresholds
    """
    
    def __init__(self, window_sec, min_confidence, silence_threshold, label_map):
        self.window_sec = window_sec
        self.min_confidence = min_confidence
        self.silence_threshold = silence_threshold
        self.label_map = label_map
        
        # Rolling buffer: (timestamp, prediction, probability)
        self.predictions = []
        self.last_output = None
        
    def add_prediction(self, timestamp, pred_class, pred_prob):
        """Add Stage 1 prediction to buffer"""
        self.predictions.append((timestamp, pred_class, pred_prob))
        
        # Keep only recent predictions within aggregation window
        cutoff_time = timestamp - self.window_sec
        self.predictions = [(t, c, p) for t, c, p in self.predictions if t >= cutoff_time]
    
    def get_final_command(self):
        """
        Apply Stage 2 aggregation logic.
        
        Algorithm:
        1. Check silence ratio in current window
        2. If mostly silence, output silence (0)
        3. Otherwise, apply weighted voting:
           - For each command class: score = frequency × avg_probability
           - Select command with highest score
        4. Apply confidence threshold
        
        Returns: (final_class, confidence, text_label)
        """
        if not self.predictions:
            return 0, 0.0, "No predictions"
        
        # Calculate silence ratio
        all_preds = [c for _, c, _ in self.predictions]
        silence_count = sum(1 for c in all_preds if c == 0)
        silence_ratio = silence_count / len(all_preds)
        
        # If mostly silence, output silence
        if silence_ratio >= self.silence_threshold:
            return 0, 1.0, self.label_map.get(0, "silence")
        
        # Filter non-silence predictions
        command_preds = [(c, p) for _, c, p in self.predictions if c != 0]
        
        if not command_preds:
            return 0, 1.0, self.label_map.get(0, "silence")
        
        # Weighted voting: TF-IDF inspired
        # TF = frequency, IDF = average probability
        class_scores = defaultdict(lambda: {'count': 0, 'prob_sum': 0.0})
        
        for cmd, prob in command_preds:
            class_scores[cmd]['count'] += 1
            class_scores[cmd]['prob_sum'] += prob
        
        # Calculate weighted scores
        weighted_scores = {}
        for cmd, stats in class_scores.items():
            avg_prob = stats['prob_sum'] / stats['count']  # "IDF" component
            frequency_weight = stats['count'] / len(command_preds)  # "TF" component
            weighted_scores[cmd] = frequency_weight * avg_prob
        
        if not weighted_scores:
            return 0, 1.0, self.label_map.get(0, "silence")
        
        # Select command with highest weighted score
        best_cmd = max(weighted_scores.items(), key=lambda x: x[1])
        final_class = best_cmd[0]
        final_confidence = best_cmd[1]
        
        # Apply confidence threshold
        if final_confidence < self.min_confidence:
            return 0, final_confidence, f"Low confidence ({final_confidence:.2f})"
        
        final_text = self.label_map.get(final_class, f"class_{final_class}")
        return final_class, final_confidence, final_text


if __name__ == "__main__":
    """
    Main playback inference with proper 2-stage cascade
    """
    
    # Validate input
    if not os.path.exists(WAV_PATH):
        raise FileNotFoundError(f"WAV file not found: {WAV_PATH}")
    
    # Load model
    model_path = pick_model_path(MODELS_SEARCH_DIR, LANGUAGE, REQUEST_WINDOW_SEC, REQUEST_FEATURE)
    if model_path is None:
        raise FileNotFoundError(
            f"No matching model found.\n"
            f"Search: {MODELS_SEARCH_DIR}\n"
            f"Requested: lang={LANGUAGE}, window={REQUEST_WINDOW_SEC}s"
        )
    
    bundle = load_bundle(model_path)
    pipeline = bundle["pipeline"]
    feature_type = bundle.get("feature_type", "MEL").upper()
    label_map = bundle.get("label_map", {})
    sr = int(bundle.get("sr", 16000))
    
    window_sec = float(bundle.get("window_sec", REQUEST_WINDOW_SEC))
    hop_sec = float(REQUEST_HOP_SEC)
    win_len = int(window_sec * sr)
    hop_len = int(hop_sec * sr)
    
    # Feature parameters
    n_fft = int(bundle.get("n_fft", 1024))
    hop_len_feat = int(bundle.get("hop_len_feat", n_fft // 2))
    n_mels = int(bundle.get("n_mels", 20))
    n_mfcc = int(bundle.get("n_mfcc", 20))
    fmin_mel = int(bundle.get("fmin_mel", 100))
    fmax_mel = int(bundle.get("fmax_mel", 6000))
    
    # Ground truth
    true_label = None
    if PRINT_GT:
        if TRUE_LABEL_FROM_FOLDER:
            true_label = infer_true_label_from_path(WAV_PATH)
            if true_label is None:
                raise ValueError("Cannot infer ground truth from folder")
        else:
            if TRUE_LABEL_OVERRIDE is None:
                raise ValueError("TRUE_LABEL_OVERRIDE not set")
            true_label = int(TRUE_LABEL_OVERRIDE)
    
    # Print configuration
    print(f"\n{'='*70}")
    print("PLAYBACK INFERENCE - CASCADED SYSTEM")
    print(f"{'='*70}")
    print(f"Model: {os.path.basename(model_path)}")
    print(f"Language: {bundle.get('language', '?')}")
    print(f"Feature: {feature_type}")
    print(f"Window: {window_sec}s | Hop: {hop_sec}s | SR: {sr} Hz")
    print(f"\nStage 2 Configuration:")
    print(f"  Aggregation window: {AGGREGATION_WINDOW_SEC}s")
    print(f"  Min confidence: {MIN_COMMAND_CONFIDENCE}")
    print(f"  Silence threshold: {SILENCE_THRESHOLD_RATIO}")
    
    if PRINT_GT:
        print(f"\nGround Truth: class {true_label} ({label_map.get(true_label, '?')})")
    
    print(f"{'='*70}\n")
    
    # Load audio
    y, _ = librosa.load(WAV_PATH, sr=sr)
    dur = len(y) / sr
    print(f"Audio: {WAV_PATH}")
    print(f"Duration: {dur:.2f}s\n")
    
    # Apply filter
    y_f = butter_bandpass_filter(y, sr)
    
    # Initialize Stage 2
    stage2 = Stage2Aggregator(
        window_sec=AGGREGATION_WINDOW_SEC,
        min_confidence=MIN_COMMAND_CONFIDENCE,
        silence_threshold=SILENCE_THRESHOLD_RATIO,
        label_map=label_map
    )
    
    # Start playback
    sd.stop()
    sd.play(y, sr, blocking=False)
    t0 = time.time()
    
    print("Starting inference...\n")
    if PRINT_STAGE1:
        print("Stage 1 (Window Predictions):")
        print("-" * 70)
    
    step = 0
    all_stage1_preds = []
    last_stage2_output = None

    first_command_output = None
    first_command_time = None
        
    for start, end, w in window_iter_full(y_f, win_len, hop_len):
        step += 1
        
        # Synchronize with playback
        center_time = ((start + end) / 2) / sr
        while time.time() - t0 < center_time:
            time.sleep(0.001)
        
        # Extract features
        if feature_type == "MEL":
            fv = mel_features_from_window(w, sr, n_fft, hop_len_feat, n_mels, fmin_mel, fmax_mel)
        else:
            fv = mfcc_features_from_window(w, sr, n_fft, hop_len_feat, n_mfcc)
        
        X_win = fv.reshape(1, -1)
        
        # Stage 1: Window prediction
        if hasattr(pipeline, "predict_proba"):
            proba = pipeline.predict_proba(X_win)[0]
            pred = int(np.argmax(proba))
            prob = float(np.max(proba))
        else:
            pred = int(pipeline.predict(X_win)[0])
            prob = 1.0
        
        all_stage1_preds.append(pred)
        
        # Add to Stage 2
        stage2.add_prediction(center_time, pred, prob)
        
        # Print Stage 1 (optional)
        if PRINT_STAGE1 and (step % PRINT_EVERY_N == 0):
            pred_text = label_map.get(pred, f"class_{pred}")
            
            if PRINT_GT:
                start_sec = start / sr
                end_sec = end / sr
                gt = gt_label_for_window(start_sec, end_sec, dur, true_label)
                gt_text = label_map.get(gt, f"class_{gt}")
                match = "✓" if pred == gt else "✗"
                print(f"  t={center_time:5.2f}s | GT={gt:2d} ({gt_text:12s}) | "
                      f"PRED={pred:2d} ({pred_text:12s}) | p={prob:.2f} {match}")
            else:
                print(f"  t={center_time:5.2f}s | PRED={pred:2d} ({pred_text:12s}) | p={prob:.2f}")
        
        # Stage 2: Get aggregated decision
        stage2_class, stage2_conf, stage2_text = stage2.get_final_command()

        if first_command_output is None and stage2_class != 0:
            first_command_output = stage2_class
            first_command_time = center_time
        
        # Print Stage 2 when decision changes
        if PRINT_STAGE2 and stage2_class != last_stage2_output:
            if stage2_class != 0:
                print(f"\n{'*'*70}")
                print(f"*** STAGE 2 OUTPUT at t={center_time:.2f}s ***")
                print(f"    Final Command: {stage2_text}")
                print(f"    Confidence: {stage2_conf:.3f}")
                if PRINT_GT:
                    match_s2 = "✓ CORRECT" if stage2_class == true_label else "✗ INCORRECT"
                    print(f"    Ground Truth: {label_map.get(true_label, '?')}")
                    print(f"    Result: {match_s2}")
                print(f"{'*'*70}\n")
            last_stage2_output = stage2_class
    
    sd.wait()
    
    # Final summary
    print(f"\n{'='*70}")
    print("FINAL SUMMARY")
    print(f"{'='*70}")
    
    # Stage 1 statistics
    non_silence_s1 = [p for p in all_stage1_preds if p != 0]
    if non_silence_s1:
        from collections import Counter
        counts = Counter(non_silence_s1)
        most_common = counts.most_common(1)[0]
        s1_decision = most_common[0]
        s1_text = label_map.get(s1_decision, f"class_{s1_decision}")
        print(f"\nStage 1 Simple Majority: {s1_text} ({most_common[1]} votes)")
    
    # Stage 2 final decision
    if first_command_output is not None:
        final_class = first_command_output
        final_conf = stage2.get_final_command()[1]
        final_text = label_map.get(final_class, f"class_{final_class}")
        print(f"\nStage 2 First Command Output: {final_text} (at t={first_command_time:.2f}s)")
    else:
        final_class, final_conf, final_text = stage2.get_final_command()
        print(f"\nStage 2 Final Decision: {final_text}")

    print(f"Stage 2 Confidence: {final_conf:.3f}")