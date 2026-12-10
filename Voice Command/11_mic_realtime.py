# -*- coding: utf-8 -*-

"""
Real-Time Microphone Inference - Cascaded Voice Command System

This script captures live audio from microphone and performs real-time
voice command recognition using the trained cascaded system.

Strategy:
1. Continuously listen to microphone
2. Detect voice activity (energy-based)
3. When voice detected:
   - Capture audio segment
   - Add 1.5s silence padding (from natural silence buffer)
   - Add light noise augmentation
   - Process with cascaded system (Stage 1 + Stage 2)
   - Output final command

Key Features:
- Voice Activity Detection (VAD)
- Rolling silence buffer for natural padding
- Real-time processing with minimal latency
- Support for both TR and EN models
"""

import os
import glob
import time
import numpy as np
import sounddevice as sd
import librosa
import joblib
from scipy.signal import butter, filtfilt
from collections import defaultdict, deque
import warnings

warnings.filterwarnings("ignore")

"""
Configuration
"""
MODELS_SEARCH_DIR = "reports"
LANGUAGE = "EN"  # "TR" or "EN"

# Audio parameters
TARGET_SR = 16000
CHANNELS = 1
BLOCKSIZE = int(0.15 * TARGET_SR)  # 100ms blocks

# Voice Activity Detection (VAD)
VAD_ENERGY_THRESHOLD = 0.003  # Even more sensitive
VAD_MIN_DURATION_SEC = 0.5  # Minimum voice duration to consider (increased)
VAD_MAX_DURATION_SEC = 4.0  # Maximum recording duration
VAD_SILENCE_DURATION_SEC = 0.8  # Silence after voice to stop recording (faster response)

# Padding parameters (Reduced for real-time)
PAD_SIL_SEC = 1.0  # Reduced from 1.5 to get more command windows
SILENCE_CHUNK_SEC = 0.1

# Noise augmentation (DISABLED for real-time to match evaluation)
APPLY_NOISE = False  # Dataset already has noise, no need to add more
NOISE_STD_RANGE = (0.001, 0.005)

# Processing parameters (matching training)
REQUEST_WINDOW_SEC = 1.0
REQUEST_HOP_SEC = 0.1

# Stage 2 parameters (Adjusted for real-time microphone)
AGGREGATION_WINDOW_SEC = 3.0  # Longer window to capture full command
MIN_COMMAND_CONFIDENCE = 0.01  # Very low threshold for microphone
SILENCE_THRESHOLD_RATIO = 0.90  # 85% silence needed to output silence

# Bandpass filter
BP_FMIN = 100.0
BP_FMAX = 6000.0
BP_ORDER = 6

# Display
VERBOSE = True
DEBUG_MODE = True  # Show detailed predictions


def butter_bandpass_filter(y, sr, fmin=BP_FMIN, fmax=BP_FMAX, order=BP_ORDER):
    """Apply Butterworth bandpass filter"""
    nyq = 0.5 * sr
    b, a = butter(order, [fmin / nyq, fmax / nyq], btype="band")
    return filtfilt(b, a, y).astype(np.float32)


def calculate_energy(audio_block):
    """Calculate RMS energy of audio block"""
    return np.sqrt(np.mean(audio_block ** 2))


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


class Stage2Aggregator:
    """Stage 2: NLP-based Decision Module"""
    
    def __init__(self, window_sec, min_confidence, silence_threshold, label_map):
        self.window_sec = window_sec
        self.min_confidence = min_confidence
        self.silence_threshold = silence_threshold
        self.label_map = label_map
        self.predictions = []
        
    def add_prediction(self, timestamp, pred_class, pred_prob):
        """Add Stage 1 prediction to buffer"""
        self.predictions.append((timestamp, pred_class, pred_prob))
        
        cutoff_time = timestamp - self.window_sec
        self.predictions = [(t, c, p) for t, c, p in self.predictions if t >= cutoff_time]
    
    def get_final_command(self):
        """Apply Stage 2 aggregation logic - FREQUENCY FIRST"""
        if not self.predictions:
            return 0, 0.0, "No predictions"
        
        all_preds = [c for _, c, _ in self.predictions]
        silence_count = sum(1 for c in all_preds if c == 0)
        silence_ratio = silence_count / len(all_preds)
        
        if DEBUG_MODE:
            print(f"[DEBUG Stage2] Total windows: {len(all_preds)}, Silence: {silence_count}, Ratio: {silence_ratio:.2f}, Threshold: {self.silence_threshold}")
        
        if silence_ratio >= self.silence_threshold:
            return 0, 1.0, self.label_map.get(0, "silence")
        
        command_preds = [(c, p) for _, c, p in self.predictions if c != 0]
        
        if not command_preds:
            return 0, 1.0, self.label_map.get(0, "silence")
        
        # FREQUENCY-FIRST voting: Most predicted command wins
        class_scores = defaultdict(lambda: {'count': 0, 'prob_sum': 0.0})
        
        for cmd, prob in command_preds:
            class_scores[cmd]['count'] += 1
            class_scores[cmd]['prob_sum'] += prob
        
        if not class_scores:
            return 0, 1.0, self.label_map.get(0, "silence")
        
        # Select command with HIGHEST FREQUENCY (most predictions)
        # If tie, use average probability as tiebreaker
        scored_commands = []
        for cmd, stats in class_scores.items():
            avg_prob = stats['prob_sum'] / stats['count']
            scored_commands.append((cmd, stats['count'], avg_prob))
        
        # Sort: primary=frequency (high->low), secondary=probability (high->low)
        scored_commands.sort(key=lambda x: (x[1], x[2]), reverse=True)
        
        final_class = scored_commands[0][0]
        final_count = scored_commands[0][1]
        final_avg_prob = scored_commands[0][2]
        
        # Calculate confidence as normalized frequency
        final_confidence = final_count / len(command_preds)
        
        if DEBUG_MODE:
            print(f"[DEBUG Stage2] Best command: {final_class} ({self.label_map.get(final_class, '?')}), "
                f"freq={final_count}, avg_prob={final_avg_prob:.3f}, confidence={final_confidence:.3f}, threshold={self.min_confidence}")
        
        if final_confidence < self.min_confidence:
            return 0, final_confidence, f"Low confidence ({final_confidence:.2f})"
        
        final_text = self.label_map.get(final_class, f"class_{final_class}")
        return final_class, final_confidence, final_text
    
    def reset(self):
        """Clear prediction buffer"""
        self.predictions = []


class SilenceBuffer:
    """
    Maintains a rolling buffer of recent silence chunks for natural padding.
    Similar to script 06's dynamic silence pad generation.
    """
    
    def __init__(self, max_duration_sec, sr, chunk_sec=SILENCE_CHUNK_SEC):
        self.max_samples = int(max_duration_sec * sr)
        self.chunk_samples = int(chunk_sec * sr)
        self.sr = sr
        self.buffer = deque(maxlen=self.max_samples)
        
    def add_silence_block(self, audio_block):
        """Add silence samples to buffer"""
        for sample in audio_block:
            self.buffer.append(sample)
    
    def get_pad(self, pad_samples):
        """Generate padding from buffered silence"""
        if len(self.buffer) < self.chunk_samples:
            # Not enough silence, use zeros
            return np.zeros(pad_samples, dtype=np.float32)
        
        # Build pad from random chunks
        available = np.array(list(self.buffer), dtype=np.float32)
        num_chunks = int(np.ceil(pad_samples / self.chunk_samples))
        max_start = max(0, len(available) - self.chunk_samples)
        
        chunks = []
        for _ in range(num_chunks):
            start_idx = np.random.randint(0, max_start + 1)
            chunk = available[start_idx:start_idx + self.chunk_samples]
            chunks.append(chunk)
        
        pad = np.concatenate(chunks)[:pad_samples]
        return pad.astype(np.float32)


class RealTimeVoiceCommandRecognizer:
    """
    Real-time voice command recognizer with VAD and cascaded processing.
    """
    
    def __init__(self, model_bundle, language):
        self.bundle = model_bundle
        self.language = language
        self.pipeline = model_bundle["pipeline"]
        self.label_map = model_bundle.get("label_map", {})
        self.feature_type = model_bundle.get("feature_type", "MEL").upper()
        
        # Audio parameters
        self.sr = int(model_bundle.get("sr", TARGET_SR))
        self.window_sec = float(model_bundle.get("window_sec", REQUEST_WINDOW_SEC))
        self.hop_sec = REQUEST_HOP_SEC
        self.win_samples = int(self.window_sec * self.sr)
        self.hop_samples = int(self.hop_sec * self.sr)
        
        # Feature parameters
        self.n_fft = int(model_bundle.get("n_fft", 1024))
        self.hop_len_feat = int(model_bundle.get("hop_len_feat", self.n_fft // 2))
        self.n_mels = int(model_bundle.get("n_mels", 20))
        self.n_mfcc = int(model_bundle.get("n_mfcc", 20))
        self.fmin_mel = int(model_bundle.get("fmin_mel", 100))
        self.fmax_mel = int(model_bundle.get("fmax_mel", 6000))
        
        # Padding
        self.pad_samples = int(PAD_SIL_SEC * self.sr)
        
        # Silence buffer
        self.silence_buffer = SilenceBuffer(max_duration_sec=5.0, sr=self.sr)
        
        # Stage 2
        self.stage2 = Stage2Aggregator(
            window_sec=AGGREGATION_WINDOW_SEC,
            min_confidence=MIN_COMMAND_CONFIDENCE,
            silence_threshold=SILENCE_THRESHOLD_RATIO,
            label_map=self.label_map
        )
        
        # State
        self.is_recording = False
        self.recorded_audio = []
        self.silence_counter = 0
        self.max_silence_blocks = int(VAD_SILENCE_DURATION_SEC / (BLOCKSIZE / self.sr))
        
        print(f"\nRecognizer initialized:")
        print(f"  Language: {language}")
        print(f"  Feature: {self.feature_type}")
        print(f"  Sample rate: {self.sr} Hz")
        print(f"  Window: {self.window_sec}s, Hop: {self.hop_sec}s")
        
    def process_audio_segment(self, audio_segment):
        """
        Process captured audio segment through cascaded system.
        Returns (predicted_class, confidence, command_text, response_time)
        
        FREQUENCY-BASED: Selects most predicted command from Stage 1
        """
        start_time = time.time()
        
        if DEBUG_MODE:
            print(f"\n[DEBUG] Processing audio: {len(audio_segment)/self.sr:.2f}s")
            print(f"[DEBUG] Raw max amplitude: {np.max(np.abs(audio_segment)):.4f}")
            print(f"[DEBUG] Raw RMS energy: {np.sqrt(np.mean(audio_segment**2)):.4f}")
        
        # Normalize to match dataset RMS
        rms = np.sqrt(np.mean(audio_segment ** 2))
        target_rms = 0.03
        
        if rms > 1e-6:
            audio_segment = audio_segment * (target_rms / rms)
            audio_segment = np.clip(audio_segment, -1.0, 1.0).astype(np.float32)
        
        if DEBUG_MODE:
            print(f"[DEBUG] After RMS normalization: {np.sqrt(np.mean(audio_segment**2)):.4f}")
            print(f"[DEBUG] Max amplitude: {np.max(np.abs(audio_segment)):.4f}")
        
        # Apply bandpass filter
        audio_filtered = butter_bandpass_filter(audio_segment, self.sr)
        audio_processed = audio_filtered
        
        # Add padding
        front_pad = self.silence_buffer.get_pad(self.pad_samples)
        back_pad = self.silence_buffer.get_pad(self.pad_samples)
        padded_audio = np.concatenate([front_pad, audio_processed, back_pad])
        
        if DEBUG_MODE:
            print(f"[DEBUG] After padding: {len(padded_audio)/self.sr:.2f}s")
        
        # Reset Stage 2
        self.stage2.reset()
        
        # Collect all Stage 1 predictions
        all_stage1_preds = []
        
        # Process with sliding windows
        for start, end, w in window_iter_full(padded_audio, self.win_samples, self.hop_samples):
            current_time = start / self.sr
            
            # Extract features
            if self.feature_type == "MEL":
                fv = mel_features_from_window(
                    w, self.sr, self.n_fft, self.hop_len_feat, 
                    self.n_mels, self.fmin_mel, self.fmax_mel
                )
            else:
                fv = mfcc_features_from_window(
                    w, self.sr, self.n_fft, self.hop_len_feat, self.n_mfcc
                )
            
            X = fv.reshape(1, -1)
            
            # Stage 1 prediction
            if hasattr(self.pipeline, "predict_proba"):
                proba = self.pipeline.predict_proba(X)[0]
                pred = int(np.argmax(proba))
                prob = float(np.max(proba))
            else:
                pred = int(self.pipeline.predict(X)[0])
                prob = 1.0
            
            all_stage1_preds.append((pred, prob))
            
            # Add to Stage 2 (for debug display only)
            self.stage2.add_prediction(current_time, pred, prob)
        
        # Debug: Show Stage 1 predictions
        if DEBUG_MODE:
            from collections import Counter
            pred_counts = Counter([p[0] for p in all_stage1_preds])
            print(f"[DEBUG] Stage 1 predictions: {dict(pred_counts)}")
            non_silence = [(p, prob) for p, prob in all_stage1_preds if p != 0]
            if non_silence:
                avg_prob = np.mean([prob for _, prob in non_silence])
                print(f"[DEBUG] Non-silence windows: {len(non_silence)}, Avg prob: {avg_prob:.3f}")
                top_preds = Counter([p for p, _ in non_silence]).most_common(3)
                print(f"[DEBUG] Top predictions: {[(self.label_map.get(c, f'c{c}'), n) for c, n in top_preds]}")
        
        # === FREQUENCY-BASED FINAL DECISION ===
        from collections import Counter
        non_silence_preds = [p for p, _ in all_stage1_preds if p != 0]
        
        if non_silence_preds:
            # Select most frequent command
            pred_counts = Counter(non_silence_preds)
            most_common = pred_counts.most_common(1)[0]
            final_class = most_common[0]
            final_freq = most_common[1]
            
            # Calculate confidence as frequency ratio
            final_conf = final_freq / len(non_silence_preds)
            
            # Calculate response time (when we first saw this command)
            first_occurrence_time = None
            for i, (pred, _) in enumerate(all_stage1_preds):
                if pred == final_class:
                    first_occurrence_time = i * self.hop_sec
                    break
            
            response_time = first_occurrence_time if first_occurrence_time else (time.time() - start_time)
            final_text = self.label_map.get(final_class, f"class_{final_class}")
            
            if DEBUG_MODE:
                print(f"[DEBUG] Frequency-based final: {final_text} (freq={final_freq}/{len(non_silence_preds)}, conf={final_conf:.3f})")
        else:
            # No commands detected
            final_class = 0
            final_conf = 0.0
            final_text = self.label_map.get(0, "silence")
            response_time = time.time() - start_time
            
            if DEBUG_MODE:
                print(f"[DEBUG] No commands detected (all silence)")
        
        return final_class, final_conf, final_text, response_time
    
    def audio_callback(self, indata, frames, time_info, status):
        """Callback for audio stream"""
        if status:
            print(f"Audio status: {status}")
        
        audio_block = indata[:, 0].copy()
        energy = calculate_energy(audio_block)
        
        # Voice Activity Detection
        is_voice = energy > VAD_ENERGY_THRESHOLD
        
        if is_voice:
            if not self.is_recording:
                # Start recording
                self.is_recording = True
                self.recorded_audio = []
                self.silence_counter = 0
                if VERBOSE:
                    print("\n[VAD] Voice detected - recording started...")
            
            self.recorded_audio.append(audio_block)
            self.silence_counter = 0
            
            # Check max duration
            duration = len(self.recorded_audio) * BLOCKSIZE / self.sr
            if duration >= VAD_MAX_DURATION_SEC:
                if VERBOSE:
                    print(f"[VAD] Max duration reached ({duration:.2f}s)")
                self.process_and_output()
        
        else:
            # Silence detected
            if self.is_recording:
                # Don't add silence blocks during recording (trim edges)
                self.silence_counter += 1
                
                # Check if enough silence to stop
                if self.silence_counter >= self.max_silence_blocks:
                    duration = len(self.recorded_audio) * BLOCKSIZE / self.sr
                    if duration >= VAD_MIN_DURATION_SEC:
                        if VERBOSE:
                            print(f"[VAD] Recording completed ({duration:.2f}s)")
                        self.process_and_output()
                    else:
                        if VERBOSE:
                            print(f"[VAD] Too short, discarded ({duration:.2f}s)")
                        self.is_recording = False
                        self.recorded_audio = []
            else:
                # Accumulate silence for padding
                self.silence_buffer.add_silence_block(audio_block)
    
    def process_and_output(self):
        """Process recorded audio and output result"""
        self.is_recording = False
        
        if not self.recorded_audio:
            return
        
        # Concatenate recorded blocks
        audio_segment = np.concatenate(self.recorded_audio).astype(np.float32)
        self.recorded_audio = []
        
        if VERBOSE:
            duration = len(audio_segment) / self.sr
            energy = calculate_energy(audio_segment)
            print(f"[Processing] Duration: {duration:.2f}s, Energy: {energy:.4f}")
        
        # Process
        pred_class, confidence, command_text, resp_time = self.process_audio_segment(audio_segment)
        
        # Output
        if pred_class != 0:
            print(f"\n{'='*60}")
            print(f"*** COMMAND DETECTED ***")
            print(f"  Language: {self.language}")
            print(f"  Command: {command_text}")
            print(f"  Class ID: {pred_class}")
            print(f"  Confidence: {confidence:.3f}")
            print(f"  Response time: {resp_time:.3f}s")
            print(f"{'='*60}\n")
        else:
            if VERBOSE:
                print(f"[Result] Silence or low confidence (conf={confidence:.3f})")
        
        print("Listening...")


def main():
    """Main real-time inference routine"""
    
    print(f"\n{'#'*60}")
    print("REAL-TIME VOICE COMMAND RECOGNITION")
    print(f"{'#'*60}\n")
    
    # Load model
    if LANGUAGE == "TR":
        model_path = "reports\\run_20251230_000741\\best_TR_feat-MEL_mdl-RandomForest_win1.0_hop0.1_bal-SMOTEcmd_dsSilNmax_f1m0.5213_acc0.5321_20251230_000741.joblib"

    else:
        model_path = "reports\\run_20251230_000741\\best_EN_feat-MEL_mdl-RandomForest_win1.0_hop0.1_bal-SMOTEcmd_dsSilNmax_f1m0.5983_acc0.6067_20251230_000741.joblib"

    
    print(f"Loading model: {os.path.basename(model_path)}")
    bundle = load_bundle(model_path)
    
    # Initialize recognizer
    recognizer = RealTimeVoiceCommandRecognizer(bundle, LANGUAGE)
    
    print(f"\n{'='*60}")
    print("SYSTEM READY")
    print(f"{'='*60}")
    print(f"Language: {LANGUAGE}")
    print(f"VAD threshold: {VAD_ENERGY_THRESHOLD}")
    print(f"Min duration: {VAD_MIN_DURATION_SEC}s")
    print(f"Max duration: {VAD_MAX_DURATION_SEC}s")
    print(f"Silence timeout: {VAD_SILENCE_DURATION_SEC}s")
    print(f"\nPress Ctrl+C to stop\n")
    print("Listening...")
    
    # Start audio stream
    try:
        with sd.InputStream(
            samplerate=TARGET_SR,
            channels=CHANNELS,
            blocksize=BLOCKSIZE,
            callback=recognizer.audio_callback
        ):
            while True:
                time.sleep(0.1)
                
    except KeyboardInterrupt:
        print("\n\nStopping...")
    
    print("Done.")


if __name__ == "__main__":
    main()