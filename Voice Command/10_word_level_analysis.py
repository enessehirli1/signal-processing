# -*- coding: utf-8 -*-

"""
10 - Word-Level Analysis from Model Predictions

Goal:
- Load trained model (from 08)
- Process all audio files in dataset
- For each file:
  * Run windowed inference (like 09)
  * Aggregate predictions
  * Extract word-level statistics (frequency + confidence)
- Generate Excel report with columns:
  * filename, language, ground_truth, word1_freq, word1_prob, word2_freq, ...

Output:
- word_analysis_TR.xlsx
- word_analysis_EN.xlsx
- word_analysis_combined.xlsx
"""

import os
import glob
import warnings
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import joblib
from scipy.signal import butter, filtfilt
from collections import defaultdict, Counter

warnings.filterwarnings("ignore")

"""
Configuration
"""
DATA_FOLDER_TR = "Noisy_16kHz_Padded_Segments_TR"
DATA_FOLDER_EN = "Noisy_16kHz_Padded_Segments_EN"

TR_COMMANDS_XLSX = "TR_Commands.xlsx"
EN_COMMANDS_XLSX = "EN_Commands.xlsx"

MODELS_SEARCH_DIR = "reports"
OUTPUT_DIR = "word_analysis_results"

# Processing parameters
REQUEST_WINDOW_SEC = 1.0
REQUEST_HOP_SEC = 0.1
REQUEST_FEATURE = None  # None = auto-detect from model

# Aggregation settings (Stage 2 logic)
AGGREGATION_WINDOW_SEC = 2.0
MIN_COMMAND_CONFIDENCE = 0.3
SILENCE_THRESHOLD_RATIO = 0.7

# Ground truth settings
PAD_SIL_SEC = 1.5
MID_MIN_COVER_RATIO = 0.5

# Bandpass filter
BP_FMIN = 100.0
BP_FMAX = 6000.0
BP_ORDER = 6

# Progress
VERBOSE = True


def ensure_dir(p):
    """Create directory if not exists"""
    os.makedirs(p, exist_ok=True)


def butter_bandpass_filter(y, sr, fmin=BP_FMIN, fmax=BP_FMAX, order=BP_ORDER):
    """Apply Butterworth bandpass filter"""
    nyq = 0.5 * sr
    b, a = butter(order, [fmin / nyq, fmax / nyq], btype="band")
    return filtfilt(b, a, y).astype(np.float32)


def window_iter_full(y, win_len, hop_len):
    """Generate windows with zero-padding"""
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
    """Ground truth label for window"""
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
        raise ValueError("Invalid model bundle")
    return b


def load_label_map_from_xlsx(xlsx_path):
    """Load label map from Excel"""
    label_map = {}
    if not os.path.exists(xlsx_path):
        print(f"Warning: {xlsx_path} not found")
        return label_map
    
    df = pd.read_excel(xlsx_path)
    col_id = df.columns[0]
    col_cmd = df.columns[1]
    
    for _, row in df.iterrows():
        try:
            idx = int(row[col_id])
            txt = str(row[col_cmd]).strip()
            label_map[idx] = txt
        except Exception:
            continue
    
    return label_map


def tokenize_command(command_text):
    """Split command into words (lowercase, strip)"""
    if not command_text or command_text in ["silence", "sessizlik"]:
        return []
    
    # Simple tokenization - adjust if needed for Turkish characters
    words = command_text.lower().strip().split()
    return [w.strip() for w in words if w.strip()]


def infer_true_label_from_path(wav_path):
    """Infer true label from parent folder"""
    parent = os.path.basename(os.path.dirname(wav_path))
    return int(parent) if parent.isdigit() else None


class Stage2Aggregator:
    """Stage 2: Temporal aggregation with weighted voting"""
    
    def __init__(self, window_sec, min_confidence, silence_threshold):
        self.window_sec = window_sec
        self.min_confidence = min_confidence
        self.silence_threshold = silence_threshold
        self.predictions = []
    
    def add_prediction(self, timestamp, pred_class, pred_prob):
        """Add Stage 1 prediction"""
        self.predictions.append((timestamp, pred_class, pred_prob))
    
    def get_all_predictions_with_confidence(self):
        """
        Return aggregated predictions as dict:
        {class_id: {'count': N, 'avg_prob': P}}
        """
        if not self.predictions:
            return {}
        
        # Count and sum probabilities per class
        class_stats = defaultdict(lambda: {'count': 0, 'prob_sum': 0.0})
        
        for _, pred_class, pred_prob in self.predictions:
            class_stats[pred_class]['count'] += 1
            class_stats[pred_class]['prob_sum'] += pred_prob
        
        # Calculate averages
        result = {}
        for cls, stats in class_stats.items():
            result[cls] = {
                'count': stats['count'],
                'avg_prob': stats['prob_sum'] / stats['count']
            }
        
        return result
    
    def get_final_command(self):
        """Apply Stage 2 logic and return final decision"""
        if not self.predictions:
            return 0, 0.0
        
        all_preds = [c for _, c, _ in self.predictions]
        silence_count = sum(1 for c in all_preds if c == 0)
        silence_ratio = silence_count / len(all_preds)
        
        if silence_ratio >= self.silence_threshold:
            return 0, 1.0
        
        # Weighted voting
        command_preds = [(c, p) for _, c, p in self.predictions if c != 0]
        if not command_preds:
            return 0, 1.0
        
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


def process_audio_file(wav_path, bundle, label_map, true_label=None):
    """
    Process single audio file and extract word-level statistics.
    
    Returns:
    {
        'filename': str,
        'ground_truth_label': int,
        'ground_truth_text': str,
        'predicted_label': int,
        'predicted_text': str,
        'predicted_confidence': float,
        'word_stats': {word: {'freq': int, 'avg_prob': float}},
        'all_predictions': {class_id: {'count': int, 'avg_prob': float}}
    }
    """
    pipeline = bundle["pipeline"]
    feature_type = bundle.get("feature_type", "MEL").upper()
    sr = int(bundle.get("sr", 16000))
    
    window_sec = float(bundle.get("window_sec", REQUEST_WINDOW_SEC))
    hop_sec = float(REQUEST_HOP_SEC)
    win_len = int(window_sec * sr)
    hop_len = int(hop_sec * sr)
    
    n_fft = int(bundle.get("n_fft", 1024))
    hop_len_feat = int(bundle.get("hop_len_feat", n_fft // 2))
    n_mels = int(bundle.get("n_mels", 20))
    n_mfcc = int(bundle.get("n_mfcc", 20))
    fmin_mel = int(bundle.get("fmin_mel", 100))
    fmax_mel = int(bundle.get("fmax_mel", 6000))
    
    # Load audio
    y, _ = librosa.load(wav_path, sr=sr)
    y_f = butter_bandpass_filter(y, sr)
    dur = len(y_f) / sr
    
    # Stage 2 aggregator
    stage2 = Stage2Aggregator(
        window_sec=AGGREGATION_WINDOW_SEC,
        min_confidence=MIN_COMMAND_CONFIDENCE,
        silence_threshold=SILENCE_THRESHOLD_RATIO
    )
    
    # Process all windows
    for start, end, w in window_iter_full(y_f, win_len, hop_len):
        center_time = ((start + end) / 2) / sr
        
        # Extract features
        if feature_type == "MEL":
            fv = mel_features_from_window(w, sr, n_fft, hop_len_feat, n_mels, fmin_mel, fmax_mel)
        else:
            fv = mfcc_features_from_window(w, sr, n_fft, hop_len_feat, n_mfcc)
        
        X_win = fv.reshape(1, -1)
        
        # Predict
        if hasattr(pipeline, "predict_proba"):
            proba = pipeline.predict_proba(X_win)[0]
            pred = int(np.argmax(proba))
            prob = float(np.max(proba))
        else:
            pred = int(pipeline.predict(X_win)[0])
            prob = 1.0
        
        stage2.add_prediction(center_time, pred, prob)
    
    # Get final prediction
    final_class, final_conf = stage2.get_final_command()
    final_text = label_map.get(final_class, f"class_{final_class}")
    
    # Get all predictions with confidence
    all_preds = stage2.get_all_predictions_with_confidence()
    
    # Extract word-level statistics
    word_stats = defaultdict(lambda: {'freq': 0, 'prob_sum': 0.0, 'count': 0})
    
    for cls_id, stats in all_preds.items():
        if cls_id == 0:  # Skip silence
            continue
        
        cmd_text = label_map.get(cls_id, "")
        words = tokenize_command(cmd_text)
        
        for word in words:
            word_stats[word]['freq'] += stats['count']
            word_stats[word]['prob_sum'] += stats['avg_prob'] * stats['count']
            word_stats[word]['count'] += stats['count']
    
    # Calculate average probabilities
    word_stats_final = {}
    for word, stats in word_stats.items():
        word_stats_final[word] = {
            'freq': stats['freq'],
            'avg_prob': stats['prob_sum'] / stats['count'] if stats['count'] > 0 else 0.0
        }
    
    # Ground truth
    gt_label = true_label if true_label is not None else infer_true_label_from_path(wav_path)
    gt_text = label_map.get(gt_label, "") if gt_label is not None else ""
    
    return {
        'filename': os.path.basename(wav_path),
        'ground_truth_label': gt_label,
        'ground_truth_text': gt_text,
        'predicted_label': final_class,
        'predicted_text': final_text,
        'predicted_confidence': final_conf,
        'word_stats': word_stats_final,
        'all_predictions': all_preds
    }


def discover_class_dirs(root):
    """Find class subdirectories"""
    out = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.isdir(d):
            base = os.path.basename(d)
            if base.isdigit():
                out.append((int(base), d))
    return out


def process_language_dataset(lang_code, data_folder, commands_xlsx, models_dir):
    """
    Process entire dataset for one language.
    
    Returns: DataFrame with columns:
    - filename
    - language
    - ground_truth_label
    - ground_truth_text
    - predicted_label
    - predicted_text
    - predicted_confidence
    - word1_freq, word1_prob, word2_freq, word2_prob, ...
    """
    print(f"\n{'='*70}")
    print(f"Processing {lang_code} dataset")
    print(f"{'='*70}")
    
    # Load model
    model_path = pick_model_path(models_dir, lang_code, REQUEST_WINDOW_SEC, REQUEST_FEATURE)
    if model_path is None:
        print(f"ERROR: No model found for {lang_code}")
        return None
    
    print(f"Model: {os.path.basename(model_path)}")
    bundle = load_bundle(model_path)
    
    # Load label map
    label_map = load_label_map_from_xlsx(commands_xlsx)
    if 0 not in label_map:
        label_map[0] = "silence" if lang_code == "EN" else "sessizlik"
    
    print(f"Label map: {len(label_map)} classes")
    
    # Discover audio files
    class_dirs = discover_class_dirs(data_folder)
    if not class_dirs:
        print(f"ERROR: No class folders found in {data_folder}")
        return None
    
    all_wav_files = []
    for label_int, label_dir in class_dirs:
        wavs = sorted(glob.glob(os.path.join(label_dir, "*.wav")))
        for w in wavs:
            all_wav_files.append((w, label_int))
    
    print(f"Found {len(all_wav_files)} audio files")
    
    if len(all_wav_files) == 0:
        print("ERROR: No wav files found")
        return None
    
    # Process all files
    results = []
    
    for idx, (wav_path, true_label) in enumerate(all_wav_files):
        if VERBOSE and (idx % 10 == 0):
            print(f"Processing {idx+1}/{len(all_wav_files)}: {os.path.basename(wav_path)}")
        
        try:
            result = process_audio_file(wav_path, bundle, label_map, true_label)
            result['language'] = lang_code
            results.append(result)
        except Exception as e:
            print(f"  ERROR processing {os.path.basename(wav_path)}: {e}")
            continue
    
    if not results:
        print("ERROR: No results generated")
        return None
    
    # Build DataFrame
    # First collect all unique words
    all_words = set()
    for r in results:
        all_words.update(r['word_stats'].keys())
    
    all_words = sorted(list(all_words))
    print(f"Total unique words: {len(all_words)}")
    
    # Build rows
    rows = []
    for r in results:
        row = {
            'filename': r['filename'],
            'language': r['language'],
            'ground_truth_label': r['ground_truth_label'],
            'ground_truth_text': r['ground_truth_text'],
            'predicted_label': r['predicted_label'],
            'predicted_text': r['predicted_text'],
            'predicted_confidence': r['predicted_confidence']
        }
        
        # Add word columns
        for word in all_words:
            if word in r['word_stats']:
                row[f'{word}_freq'] = r['word_stats'][word]['freq']
                row[f'{word}_prob'] = r['word_stats'][word]['avg_prob']
            else:
                row[f'{word}_freq'] = 0
                row[f'{word}_prob'] = 0.0
        
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Calculate accuracy
    correct = (df['ground_truth_label'] == df['predicted_label']).sum()
    total = len(df)
    accuracy = correct / total if total > 0 else 0.0
    
    print(f"\nResults:")
    print(f"  Total files: {total}")
    print(f"  Correct predictions: {correct}")
    print(f"  Accuracy: {accuracy:.2%}")
    print(f"  Unique words: {len(all_words)}")
    
    return df


if __name__ == "__main__":
    """
    Main execution
    """
    
    ensure_dir(OUTPUT_DIR)
    
    print(f"Word-Level Analysis")
    print(f"{'='*70}")
    print(f"Configuration:")
    print(f"  TR data: {DATA_FOLDER_TR}")
    print(f"  EN data: {DATA_FOLDER_EN}")
    print(f"  Models: {MODELS_SEARCH_DIR}")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  Window: {REQUEST_WINDOW_SEC}s, Hop: {REQUEST_HOP_SEC}s")
    print(f"  Aggregation: {AGGREGATION_WINDOW_SEC}s")
    
    all_dfs = []
    
    # Process Turkish
    if os.path.exists(DATA_FOLDER_TR):
        df_tr = process_language_dataset("TR", DATA_FOLDER_TR, TR_COMMANDS_XLSX, MODELS_SEARCH_DIR)
        if df_tr is not None:
            output_path_tr = os.path.join(OUTPUT_DIR, "word_analysis_TR.xlsx")
            df_tr.to_excel(output_path_tr, index=False, engine='openpyxl')
            print(f"\nSaved: {output_path_tr}")
            all_dfs.append(df_tr)
    else:
        print(f"\nSkipping TR: folder not found")
    
    # Process English
    if os.path.exists(DATA_FOLDER_EN):
        df_en = process_language_dataset("EN", DATA_FOLDER_EN, EN_COMMANDS_XLSX, MODELS_SEARCH_DIR)
        if df_en is not None:
            output_path_en = os.path.join(OUTPUT_DIR, "word_analysis_EN.xlsx")
            df_en.to_excel(output_path_en, index=False, engine='openpyxl')
            print(f"\nSaved: {output_path_en}")
            all_dfs.append(df_en)
    else:
        print(f"\nSkipping EN: folder not found")
    
    # Combined output
    if all_dfs:
        # For combined, we need to align columns
        # Get all columns from both
        all_cols = set()
        for df in all_dfs:
            all_cols.update(df.columns)
        
        # Reindex each df to have all columns
        aligned_dfs = []
        for df in all_dfs:
            missing_cols = all_cols - set(df.columns)
            for col in missing_cols:
                if col.endswith('_freq'):
                    df[col] = 0
                elif col.endswith('_prob'):
                    df[col] = 0.0
                else:
                    df[col] = None
            aligned_dfs.append(df)
        
        df_combined = pd.concat(aligned_dfs, axis=0, ignore_index=True)
        
        # Sort columns nicely
        base_cols = ['filename', 'language', 'ground_truth_label', 'ground_truth_text',
                     'predicted_label', 'predicted_text', 'predicted_confidence']
        word_cols = sorted([c for c in df_combined.columns if c not in base_cols])
        df_combined = df_combined[base_cols + word_cols]
        
        output_path_combined = os.path.join(OUTPUT_DIR, "word_analysis_combined.xlsx")
        df_combined.to_excel(output_path_combined, index=False, engine='openpyxl')
        print(f"\nSaved combined: {output_path_combined}")
    
    print(f"\n{'='*70}")
    print("Analysis complete!")
    print(f"Results saved in: {OUTPUT_DIR}")