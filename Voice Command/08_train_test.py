# -*- coding: utf-8 -*-

"""
08 - Train/Test (TR/EN) Tutorial Script

Goal
- Build a windowed dataset from padded command segments (TR/EN).
- Extract features (MEL and MFCC).
- Apply class balancing:
  * SMOTE is applied only to non-silence classes (y != 0).
  * After SMOTE, command classes become balanced at Nmax.
  * Silence (y == 0) is downsampled to Nmax.
- Train and evaluate multiple classic ML classifiers:
  * MLP(100, 50, 20), RandomForest, KNN
- Save full reporting under: reports/run_YYYYMMDD_HHMMSS/

Notes
- SMOTE requires: pip install imbalanced-learn
- This file is written in a tutorial-friendly style:
  * Explanations are provided via triple-quoted strings.
  * Console outputs are concise, clear, and C1 English.
"""

import os
import glob
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from scipy.signal import butter, filtfilt

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from imblearn.over_sampling import SMOTE
import joblib

warnings.filterwarnings("ignore")


"""
Configuration
- DATA_FOLDER: a directory containing class subfolders as digits, e.g., DATA_FOLDER/12/*.wav
- TR_COMMANDS_XLSX / EN_COMMANDS_XLSX: label-id mappings (id -> text)
- Windowing:
  * WINDOW_SEC: window duration used to generate training examples
  * HOP_SEC: hop duration between consecutive windows
- Padding policy for "dynamic padded segments":
  * PAD_SIL_SEC: silence padding at both beginning/end
  * MID_MIN_COVER_RATIO: minimum overlap ratio of a window with the "middle" region
    to label it as the command; otherwise label it as silence (0).
"""
DATA_FOLDER_TR = "Noisy_16kHz_Padded_Segments_TR"
DATA_FOLDER_EN = "Noisy_16kHz_Padded_Segments_EN"

TR_COMMANDS_XLSX = "TR_Commands.xlsx"
EN_COMMANDS_XLSX = "EN_Commands.xlsx"

TARGET_SR = 16000
WINDOW_SEC = 1.0
HOP_SEC = 0.1
WINDOW_SAMPLES = int(WINDOW_SEC * TARGET_SR)
HOP_SAMPLES = int(HOP_SEC * TARGET_SR)

PAD_SIL_SEC = 1.5
MID_MIN_COVER_RATIO = 0.5


"""
Feature extraction parameters
Important practical note:
- You mentioned your feature length is 900 (MEL/MFCC -> 900).
- With N_MELS = 20 (or N_MFCC = 20), that implies 45 frames: 20 * 45 = 900.
- This is fully determined by the (window_sec, n_fft, hop_len_feat, center=False) combination.
"""
N_FFT = 1024
HOP_LEN_FEAT = N_FFT // 2

N_MELS = 20
FMIN_MEL = 100
FMAX_MEL = 6000

N_MFCC = 20


"""
Bandpass filter parameters (commonly used for speech/command pipelines)
If you used a similar filter during earlier experiments, keep it consistent.
"""
BP_FMIN = 100.0
BP_FMAX = 6000.0
BP_ORDER = 6


"""
Train/Test split parameters
"""
TEST_SIZE = 0.20
RANDOM_STATE = 47


"""
Reporting
- All artifacts are stored under reports/run_YYYYMMDD_HHMMSS/
- If SHORT_FILENAMES=True, the saved model filename becomes compact.
- If SAVE_PER_FEATURE_BEST=True:
  * Besides the per-language best (MEL vs MFCC), save best MEL and best MFCC bundles as well.
"""
REPORTS_ROOT = "reports"
RUN_ID = datetime.now().strftime("run_%Y%m%d_%H%M%S")
RUN_DIR = os.path.join(REPORTS_ROOT, RUN_ID)

SHORT_FILENAMES = False
SAVE_PER_FEATURE_BEST = True


def to_jsonable(obj):
    """
    Convert numpy objects and containers to JSON-serializable Python primitives.
    """
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    return obj


def write_json(path, obj):
    """
    Write a JSON file (UTF-8) with safe conversion for numpy types.
    """
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, ensure_ascii=False, indent=2)


def write_text(path, text):
    """
    Write plain text (UTF-8).
    """
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def ensure_dir(p):
    """
    Create a directory if it does not exist.
    """
    os.makedirs(p, exist_ok=True)


def butter_bandpass_filter(y, sr, fmin=BP_FMIN, fmax=BP_FMAX, order=BP_ORDER):
    """
    Apply a Butterworth bandpass filter.
    """
    nyq = 0.5 * sr
    b, a = butter(order, [fmin / nyq, fmax / nyq], btype="band")
    return filtfilt(b, a, y).astype(np.float32)


def window_iter(y, win_len=WINDOW_SAMPLES, hop_len=HOP_SAMPLES):
    """
    Yield windows (start, end, w) over signal y.
    The last window is zero-padded so that feature dimensionality stays constant.
    """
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
    """
    Compute overlap length ratio between [a_start,a_end] and [b_start,b_end], normalized by len([a_start,a_end]).
    """
    left = max(a_start, b_start)
    right = min(a_end, b_end)
    inter = max(0.0, right - left)
    return inter / max(1e-9, (a_end - a_start))


def compute_target_label_for_window(start_sec, end_sec, file_duration_sec, segment_label):
    """
    Label policy for padded segments:
    - Define the middle region that excludes PAD_SIL_SEC at the start and end.
    - If the current window overlaps the middle region sufficiently, label it as the segment label.
    - Otherwise label it as 0 (silence).
    """
    mid_start = PAD_SIL_SEC
    mid_end = max(PAD_SIL_SEC, file_duration_sec - PAD_SIL_SEC)
    r_mid = overlap_ratio(start_sec, end_sec, mid_start, mid_end)
    return int(segment_label) if r_mid >= MID_MIN_COVER_RATIO else 0


def mel_features_from_window(w, sr):
    """
    Compute a flattened MEL-spectrogram (dB) feature vector from a single window.
    """
    S = librosa.feature.melspectrogram(
        y=w,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LEN_FEAT,
        n_mels=N_MELS,
        fmin=FMIN_MEL,
        fmax=FMAX_MEL,
        power=2.0,
        center=False
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    return S_db.flatten().astype(np.float32)


def mfcc_features_from_window(w, sr):
    """
    Compute a flattened MFCC feature vector from a single window.
    """
    mfcc = librosa.feature.mfcc(
        y=w,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LEN_FEAT,
        center=False
    )
    return mfcc.flatten().astype(np.float32)


def discover_class_dirs(root):
    """
    Detect class subdirectories of the form root/<digit_label>/.
    Returns a list of (label_int, directory_path).
    """
    out = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.isdir(d):
            base = os.path.basename(d)
            if base.isdigit():
                out.append((int(base), d))
    return out


def filename_matches_language(basename, lang_code):
    """
    A simple filename convention:
    - TR files start with 'TR_'
    - EN files start with 'EN_'
    If your naming scheme differs, adjust this function accordingly.
    """
    if lang_code == "TR":
        return basename.startswith("TR_")
    if lang_code == "EN":
        return basename.startswith("EN_")
    return True


def load_label_map_from_xlsx(xlsx_path, silence_text):
    """
    Load a label map (id -> command text) from an Excel file.
    The first column is assumed to be the numeric label id.
    The second column is assumed to be the command text.
    Label 0 is reserved for silence.
    """
    label_map = {0: silence_text}
    if not os.path.exists(xlsx_path):
        print(f"Warning: command mapping file not found: {xlsx_path}")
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

    if 0 not in label_map:
        label_map[0] = silence_text
    return label_map


def safe_name(s):
    """
    Convert a string into a filesystem-safe token (letters/digits/_-.).
    """
    return "".join([c if c.isalnum() or c in "_-." else "_" for c in str(s)])


def balance_smote_cmd_downsample_silence(X, y, random_state=RANDOM_STATE):
    """
    Balancing strategy (tutorial-friendly and robust):
    1) Split samples into silence (y==0) and commands (y!=0).
    2) Apply SMOTE only to command classes (y!=0), if feasible.
       - SMOTE requires enough samples per class to build neighbors.
    3) After SMOTE:
       - command classes become equal at Nmax
       - silence is downsampled to Nmax (never upsampled)

    Returns:
    - X_bal, y_bal: balanced dataset
    - info: a dictionary with balancing diagnostics
    """
    rng = np.random.default_rng(random_state)

    idx_sil = np.where(y == 0)[0]
    idx_cmd = np.where(y != 0)[0]

    if len(idx_cmd) == 0:
        return X, y, {"note": "No command classes found (only silence)."}

    X_cmd = X[idx_cmd]
    y_cmd = y[idx_cmd]

    cmd_classes, cmd_counts = np.unique(y_cmd, return_counts=True)
    cmd_count_map = dict(zip([int(c) for c in cmd_classes], [int(n) for n in cmd_counts]))
    min_cmd = int(np.min(cmd_counts))

    info = {
        "cmd_counts_before": cmd_count_map,
        "silence_count_before": int(len(idx_sil))
    }

    """
    If a command class has fewer than 2 samples, SMOTE is unsafe.
    In that case, we skip SMOTE and only downsample silence to Nmax.
    """
    if min_cmd < 2:
        target_n = int(np.max(cmd_counts))
        info["smote_applied"] = False
        info["reason"] = "At least one command class has <2 samples."
        info["target_nmax"] = target_n

        if len(idx_sil) > target_n:
            idx_sil_keep = rng.choice(idx_sil, size=target_n, replace=False)
        else:
            idx_sil_keep = idx_sil

        idx_keep = np.concatenate([idx_cmd, idx_sil_keep])
        rng.shuffle(idx_keep)
        Xb, yb = X[idx_keep], y[idx_keep]

        classes_final, counts_final = np.unique(yb, return_counts=True)
        info["final_counts"] = dict(zip([int(c) for c in classes_final], [int(n) for n in counts_final]))
        return Xb, yb, info

    """
    SMOTE neighbor count must be smaller than the smallest class count.
    """
    k_neighbors = min(5, min_cmd - 1)
    sm = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
    X_cmd_sm, y_cmd_sm = sm.fit_resample(X_cmd, y_cmd)

    info["smote_applied"] = True
    info["k_neighbors"] = int(k_neighbors)

    cmd_classes_sm, cmd_counts_sm = np.unique(y_cmd_sm, return_counts=True)
    target_n = int(np.max(cmd_counts_sm))
    info["target_nmax"] = target_n
    info["cmd_counts_after_smote"] = dict(zip([int(c) for c in cmd_classes_sm], [int(n) for n in cmd_counts_sm]))

    """
    Downsample silence to match Nmax (do not upsample silence).
    """
    if len(idx_sil) > target_n:
        idx_sil_keep = rng.choice(idx_sil, size=target_n, replace=False)
    else:
        idx_sil_keep = idx_sil
        info["silence_note"] = "Silence count is below Nmax; silence is not upsampled."

    X_sil_keep = X[idx_sil_keep]
    y_sil_keep = y[idx_sil_keep]

    X_bal = np.vstack([X_cmd_sm, X_sil_keep])
    y_bal = np.concatenate([y_cmd_sm, y_sil_keep])

    perm = rng.permutation(len(y_bal))
    X_bal = X_bal[perm]
    y_bal = y_bal[perm]

    classes_final, counts_final = np.unique(y_bal, return_counts=True)
    info["final_counts"] = dict(zip([int(c) for c in classes_final], [int(n) for n in counts_final]))

    return X_bal, y_bal, info


def save_confusion_artifacts(cm, labels_sorted, out_dir, prefix):
    """
    Save confusion matrix in two formats:
    - CSV table
    - PNG image
    """
    ensure_dir(out_dir)

    df_cm = pd.DataFrame(
        cm,
        index=[f"T{int(l)}" for l in labels_sorted],
        columns=[f"P{int(l)}" for l in labels_sorted]
    )
    csv_path = os.path.join(out_dir, f"{prefix}_confusion_matrix.csv")
    df_cm.to_csv(csv_path, encoding="utf-8-sig")

    png_path = os.path.join(out_dir, f"{prefix}_confusion_matrix.png")
    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(range(len(labels_sorted)), [int(l) for l in labels_sorted], rotation=90)
    plt.yticks(range(len(labels_sorted)), [int(l) for l in labels_sorted])
    plt.tight_layout()
    plt.savefig(png_path, dpi=200)
    plt.close()

    return csv_path, png_path


def build_dataset_for_language(lang_code):
    """
    Build windowed dataset for a given language:
    - Search class folders under DATA_FOLDER (digit folders).
    - Filter files by naming convention (TR_ / EN_).
    - Resample to TARGET_SR, apply bandpass, then slide windows.
    - For each window:
      * Derive target label using padded-segment policy.
      * Extract MEL and MFCC features.
      * Keep only windows consistent with the first observed feature dimension.
    Returns:
    - X_mel, X_mfcc, y, label_map
    """
    # --- DEĞİŞİKLİK BAŞLANGICI ---
    # Hangi dilde işlem yapılıyorsa o klasörü seç
    if lang_code == "TR":
        current_data_folder = DATA_FOLDER_TR
    else:
        current_data_folder = DATA_FOLDER_EN
        
    if not os.path.exists(current_data_folder):
        raise SystemExit(f"Error: DATA_FOLDER not found: {current_data_folder}")

    # discover_class_dirs artık dinamik seçilen klasöre bakacak
    class_dirs = discover_class_dirs(current_data_folder)
    
    # Hata mesajını da güncelleyelim
    if not class_dirs:
        raise SystemExit(f"Error: no class folders found under: {current_data_folder}/<label>/")
    # --- DEĞİŞİKLİK BİTİŞİ ---

    if lang_code == "TR":
        label_map = load_label_map_from_xlsx(TR_COMMANDS_XLSX, "sessizlik")
    else:
        label_map = load_label_map_from_xlsx(EN_COMMANDS_XLSX, "silence")

    X_mel_list, X_mfcc_list, y_list = [], [], []
    expected_mel, expected_mfcc = None, None
    file_count, win_count = 0, 0

    print(f"\nBuilding dataset: language={lang_code}, folder={current_data_folder}") # Burayı da güncel değişkenle print ettirin
    for seg_label, seg_dir in class_dirs:
        wavs = sorted(glob.glob(os.path.join(seg_dir, "*.wav")))
        if not wavs:
            continue

        for wp in wavs:
            bn = os.path.basename(wp)
            if not filename_matches_language(bn, lang_code):
                continue

            try:
                audio, sr = sf.read(wp)
                if audio.ndim > 1:
                    audio = np.mean(audio, axis=1)

                if sr != TARGET_SR:
                    audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
                    sr = TARGET_SR
                else:
                    audio = audio.astype(np.float32)

                audio_f = butter_bandpass_filter(audio, sr)
                dur_sec = len(audio_f) / sr
                file_count += 1

                for s, e, w in window_iter(audio_f):
                    start_sec = s / sr
                    end_sec = e / sr
                    target = compute_target_label_for_window(start_sec, end_sec, dur_sec, seg_label)

                    fv_mel = mel_features_from_window(w, sr)
                    fv_mfcc = mfcc_features_from_window(w, sr)

                    if expected_mel is None:
                        expected_mel = fv_mel.size
                        expected_mfcc = fv_mfcc.size

                    if fv_mel.size != expected_mel or fv_mfcc.size != expected_mfcc:
                        continue

                    X_mel_list.append(fv_mel)
                    X_mfcc_list.append(fv_mfcc)
                    y_list.append(int(target))
                    win_count += 1

            except Exception as ex:
                print(f"Warning: failed to process {bn}: {ex}")

    if win_count == 0:
        print(f"Warning: no valid windows were produced for language={lang_code}.")
        return None, None, None, label_map

    X_mel = np.asarray(X_mel_list, dtype=np.float32)
    X_mfcc = np.asarray(X_mfcc_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int32)

    uniq = sorted(list(np.unique(y)))
    print(f"Dataset ready: language={lang_code}, files={file_count}, windows={win_count}")
    print(f"Shapes: MEL={X_mel.shape}, MFCC={X_mfcc.shape}, classes={uniq}")

    return X_mel, X_mfcc, y, label_map


def get_models():
    """
    Define the candidate models (classic ML baselines):
    - MLP: a compact feedforward classifier
    - RandomForest: strong baseline for tabular features
    - KNN: distance-based nonparametric model
    """
    return {
        "MLP_100-50-20_relu": MLPClassifier(
            hidden_layer_sizes=(100, 50, 20),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            learning_rate_init=1e-3,
            max_iter=300,
            random_state=RANDOM_STATE,
            early_stopping=True,
            n_iter_no_change=10,
            verbose=False
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=400,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight=None
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=7,
            weights="distance",
            metric="minkowski"
        )
    }


def train_and_eval_with_reports(X, y, feature_name, lang_code, label_map, report_dir, balancing_info):
    """
    Train/evaluate each model and save per-model artifacts:
    - confusion matrix (CSV + PNG)
    - classification report (TXT)
    - metrics (JSON)
    Also writes a summary CSV sorted by macro-F1 then accuracy.

    Selection policy for best model:
    - maximize macro-F1
    - tie-break using accuracy
    """
    ensure_dir(report_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    models = get_models()
    results = []
    best_pipe = None
    best_row = None

    print(f"Training and evaluation: language={lang_code}, feature={feature_name}, models={len(models)}")

    for mname, mdl in models.items():
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", mdl)
        ])

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1m = f1_score(y_test, y_pred, average="macro", zero_division=0)
        f1w = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        labels_sorted = sorted(list(set(y_test) | set(y_pred)))
        cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
        rep_txt = classification_report(y_test, y_pred, zero_division=0)

        row = {
            "language": lang_code,
            "feature": feature_name,
            "model": mname,
            "accuracy": float(acc),
            "f1_macro": float(f1m),
            "f1_weighted": float(f1w),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "classes_in_test": [int(x) for x in labels_sorted],
            "balancing_info": balancing_info
        }
        results.append(row)

        trial_prefix = safe_name(f"{lang_code}_{feature_name}_{mname}")
        trial_dir = os.path.join(report_dir, trial_prefix)
        ensure_dir(trial_dir)

        save_confusion_artifacts(cm, labels_sorted, trial_dir, trial_prefix)
        write_text(os.path.join(trial_dir, f"{trial_prefix}_classification_report.txt"), rep_txt)
        write_json(os.path.join(trial_dir, f"{trial_prefix}_metrics.json"), row)

        print(f"  Model={mname:18s} | macro-F1={f1m:.4f} | acc={acc:.4f} | artifacts saved in: {trial_dir}")

        if (best_row is None) or (f1m > best_row["f1_macro"]) or (f1m == best_row["f1_macro"] and acc > best_row["accuracy"]):
            best_row = row
            best_pipe = pipe

    df = pd.DataFrame(results).sort_values(["f1_macro", "accuracy"], ascending=[False, False])
    df.to_csv(os.path.join(report_dir, f"summary_{lang_code}_{feature_name}.csv"), index=False, encoding="utf-8-sig")

    print(f"Summary saved: {os.path.join(report_dir, f'summary_{lang_code}_{feature_name}.csv')}")
    return best_pipe, best_row, df


def make_model_filename(lang, feature, model_name, f1m, acc, timestamp, short=False):
    """
    Create a descriptive stored model filename.

    Long naming includes:
    - language, feature, model
    - window/hop values
    - balancing policy
    - macro-F1 and accuracy
    - timestamp
    """
    if short:
        return f"best_{lang}_{feature}_{safe_name(model_name)}_{timestamp}.joblib"

    return (
        f"best_{lang}_feat-{feature}_mdl-{safe_name(model_name)}"
        f"_win{WINDOW_SEC:.1f}_hop{HOP_SEC:.1f}"
        f"_bal-SMOTEcmd_dsSilNmax"
        f"_f1m{f1m:.4f}_acc{acc:.4f}"
        f"_{timestamp}.joblib"
    )


if __name__ == "__main__":
    """
    Main execution routine:
    - create run directory
    - build datasets for TR and EN
    - for each language:
      * balance MEL and MFCC datasets
      * train and evaluate models
      * pick best feature (MEL vs MFCC) per language
      * save joblib bundles
      * optionally save best per feature
    - finally save an overall summary and selection JSON
    """
    ensure_dir(RUN_DIR)

    run_config = {
        "DATA_FOLDER_TR": DATA_FOLDER_TR, 
        "DATA_FOLDER_EN": DATA_FOLDER_EN,
        "TARGET_SR": TARGET_SR,
        "WINDOW_SEC": WINDOW_SEC,
        "HOP_SEC": HOP_SEC,
        "PAD_SIL_SEC": PAD_SIL_SEC,
        "MID_MIN_COVER_RATIO": MID_MIN_COVER_RATIO,
        "N_FFT": N_FFT,
        "HOP_LEN_FEAT": HOP_LEN_FEAT,
        "N_MELS": N_MELS,
        "FMIN_MEL": FMIN_MEL,
        "FMAX_MEL": FMAX_MEL,
        "N_MFCC": N_MFCC,
        "BP": {"fmin": BP_FMIN, "fmax": BP_FMAX, "order": BP_ORDER},
        "TEST_SIZE": TEST_SIZE,
        "RANDOM_STATE": RANDOM_STATE,
        "MODELS": list(get_models().keys()),
        "BALANCING": "SMOTE on non-silence classes, then downsample silence to Nmax",
        "SAVE_PER_FEATURE_BEST": SAVE_PER_FEATURE_BEST,
        "SHORT_FILENAMES": SHORT_FILENAMES
    }
    write_json(os.path.join(RUN_DIR, "run_config.json"), run_config)

    all_frames = []
    best_selected = {}
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"Run started. Reports directory: {RUN_DIR}")

    for lang in ["TR", "EN"]:
        X_mel, X_mfcc, y, label_map = build_dataset_for_language(lang)
        if X_mel is None:
            print(f"Info: language={lang} has no usable data. Skipping.")
            continue

        lang_dir = os.path.join(RUN_DIR, lang)
        ensure_dir(lang_dir)

        """
        MEL branch
        """
        print(f"\nBalancing dataset: language={lang}, feature=MEL")
        X_mel_bal, y_mel_bal, bal_info_mel = balance_smote_cmd_downsample_silence(X_mel, y, random_state=RANDOM_STATE)
        mel_dir = os.path.join(lang_dir, "MEL")
        ensure_dir(mel_dir)
        write_json(os.path.join(mel_dir, "balancing_info.json"), bal_info_mel)

        best_mel_pipe, best_mel_row, df_mel = train_and_eval_with_reports(
            X_mel_bal, y_mel_bal, "MEL", lang, label_map, mel_dir, bal_info_mel
        )
        all_frames.append(df_mel)

        """
        MFCC branch
        """
        print(f"\nBalancing dataset: language={lang}, feature=MFCC")
        X_mfcc_bal, y_mfcc_bal, bal_info_mfcc = balance_smote_cmd_downsample_silence(X_mfcc, y, random_state=RANDOM_STATE)
        mfcc_dir = os.path.join(lang_dir, "MFCC")
        ensure_dir(mfcc_dir)
        write_json(os.path.join(mfcc_dir, "balancing_info.json"), bal_info_mfcc)

        best_mfcc_pipe, best_mfcc_row, df_mfcc = train_and_eval_with_reports(
            X_mfcc_bal, y_mfcc_bal, "MFCC", lang, label_map, mfcc_dir, bal_info_mfcc
        )
        all_frames.append(df_mfcc)

        """
        Compare best MEL vs best MFCC (primary objective: macro-F1, tie-break: accuracy)
        """
        if (best_mel_row["f1_macro"] > best_mfcc_row["f1_macro"]) or \
           (best_mel_row["f1_macro"] == best_mfcc_row["f1_macro"] and best_mel_row["accuracy"] >= best_mfcc_row["accuracy"]):
            best_feature = "MEL"
            best_pipe = best_mel_pipe
            best_row = best_mel_row
        else:
            best_feature = "MFCC"
            best_pipe = best_mfcc_pipe
            best_row = best_mfcc_row

        bundle = {
            "pipeline": best_pipe,
            "feature_type": best_feature,
            "language": lang,
            "label_map": label_map,
            "sr": TARGET_SR,
            "window_sec": WINDOW_SEC,
            "hop_sec": HOP_SEC,
            "n_fft": N_FFT,
            "hop_len_feat": HOP_LEN_FEAT,
            "n_mels": N_MELS,
            "n_mfcc": N_MFCC,
            "fmin_mel": FMIN_MEL,
            "fmax_mel": FMAX_MEL,
            "balancing": "SMOTE(non-silence) + downsample(silence to Nmax)",
            "best_metrics": {
                "f1_macro": best_row["f1_macro"],
                "accuracy": best_row["accuracy"],
                "model": best_row["model"],
                "feature": best_row["feature"]
            },
            "run_dir": RUN_DIR,
            "run_id": RUN_ID
        }

        model_filename = make_model_filename(
            lang=lang,
            feature=best_feature,
            model_name=best_row["model"],
            f1m=best_row["f1_macro"],
            acc=best_row["accuracy"],
            timestamp=timestamp,
            short=SHORT_FILENAMES
        )
        model_path = os.path.join(RUN_DIR, model_filename)
        joblib.dump(bundle, model_path)

        print(f"\nBest model saved for language={lang}:")
        print(f"  feature={best_feature}, model={best_row['model']}, macro-F1={best_row['f1_macro']:.4f}, acc={best_row['accuracy']:.4f}")
        print(f"  path={model_path}")

        best_selected[lang] = {
            "best_feature": best_feature,
            "best_model": best_row["model"],
            "f1_macro": best_row["f1_macro"],
            "accuracy": best_row["accuracy"],
            "model_path": model_path
        }

        """
        Optionally save best-per-feature bundles (useful for controlled ablation comparisons)
        """
        if SAVE_PER_FEATURE_BEST:
            per_feature_dir = os.path.join(RUN_DIR, "per_feature")
            ensure_dir(per_feature_dir)

            mel_name = make_model_filename(
                lang, "MEL", best_mel_row["model"], best_mel_row["f1_macro"], best_mel_row["accuracy"], timestamp, short=SHORT_FILENAMES
            )
            mel_path = os.path.join(per_feature_dir, mel_name)
            joblib.dump(
                {**bundle,
                 "pipeline": best_mel_pipe,
                 "feature_type": "MEL",
                 "best_metrics": {"f1_macro": best_mel_row["f1_macro"], "accuracy": best_mel_row["accuracy"], "model": best_mel_row["model"], "feature": "MEL"}},
                mel_path
            )

            mfcc_name = make_model_filename(
                lang, "MFCC", best_mfcc_row["model"], best_mfcc_row["f1_macro"], best_mfcc_row["accuracy"], timestamp, short=SHORT_FILENAMES
            )
            mfcc_path = os.path.join(per_feature_dir, mfcc_name)
            joblib.dump(
                {**bundle,
                 "pipeline": best_mfcc_pipe,
                 "feature_type": "MFCC",
                 "best_metrics": {"f1_macro": best_mfcc_row["f1_macro"], "accuracy": best_mfcc_row["accuracy"], "model": best_mfcc_row["model"], "feature": "MFCC"}},
                mfcc_path
            )

            print(f"Per-feature bundles saved: MEL -> {mel_path}")
            print(f"Per-feature bundles saved: MFCC -> {mfcc_path}")

    if all_frames:
        df_all = pd.concat(all_frames, axis=0).reset_index(drop=True)
        summary_path = os.path.join(RUN_DIR, "summary_all_models.csv")
        df_all.to_csv(summary_path, index=False, encoding="utf-8-sig")
        print(f"\nOverall summary saved: {summary_path}")

    write_json(os.path.join(RUN_DIR, "best_selected.json"), best_selected)
    print(f"Selection file saved: {os.path.join(RUN_DIR, 'best_selected.json')}")
    print("Run complete.")