"""
HAR Project - Phase 2: Data Preprocessing
=====================================================
This script performs data preprocessing for the Human Activity Recognition project.

To be done:
1. Data loading and cleaning
2. Normalization/Standardization
3. Creating a sliding window
4. Feature extraction (statistical features)
5. Train/Validation/Test split
6. Saving data
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import pickle
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("HAR PROJECT - PHASE 2: DATA PREPROCESSING")
print("=" * 80)

# CONFIGURATION PARAMETERS

class Config:
    """Preprocessing configuration"""
    # Folder paths
    DATA_FOLDER = "data/raw"
    PROCESSED_FOLDER = "data/processed"
    
    # Window parameters
    WINDOW_SIZE = 50  # How many samples in each window?
    OVERLAP = 0.5     # %50 overlap
    
    # Split ratios
    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    
    # Random seed
    RANDOM_STATE = 42
    
    # Sensör cols
    SENSOR_COLS = ['gyro_x', 'gyro_y', 'gyro_z', 'accel_x', 'accel_y', 'accel_z']

config = Config()

# Create Folder
Path(config.PROCESSED_FOLDER).mkdir(parents=True, exist_ok=True)

print(f"\n📁 Configuration:")
print(f"  Window Size: {config.WINDOW_SIZE}")
print(f"  Overlap: {config.OVERLAP * 100:.0f}%")
print(f"  Train/Val/Test: {config.TRAIN_RATIO*100:.0f}%/{config.VAL_RATIO*100:.0f}%/{config.TEST_RATIO*100:.0f}%")

# 1. Data Loading

def load_all_data(data_folder):
    """Upload and merge all CSV files."""
    print("\n" + "=" * 80)
    print("1. DATA UPLOAD")
    print("=" * 80)
    
    data_path = Path(data_folder)
    all_files = list(data_path.glob("*.csv"))
    
    print(f"\n📂 {len(all_files)} CSV file found")
    
    dataframes = []
    for file in tqdm(all_files, desc="Files are uploading"):
        df = pd.read_csv(file)
        dataframes.append(df)
    
    combined_df = pd.concat(dataframes, ignore_index=True)
    
    # Extract activity name
    combined_df['Activity'] = combined_df['Label'].apply(
        lambda x: '_'.join(x.split('_')[:-1])
    )
    
    # Convert sensor columns to floats
    for col in config.SENSOR_COLS:
        combined_df[col] = pd.to_numeric(combined_df[col], errors='coerce')
    
    # Clear NaN values
    combined_df = combined_df.dropna()
    
    print(f"\n✓ Toplam {len(combined_df):,} row loaded")
    print(f"✓ {combined_df['Activity'].nunique()} different activity")
    
    return combined_df

df = load_all_data(config.DATA_FOLDER)

# Activity distribution
print("\n📊 Activity distribution:")
activity_counts = df['Activity'].value_counts()
for activity, count in activity_counts.items():
    print(f"  {activity:30s}: {count:7,} (%{count/len(df)*100:.1f})")

# 2. NORMALIZATION

print("\n" + "=" * 80)
print("2. NORMALIZATION (StandardScaler)")
print("=" * 80)

# Create and fit scalers
scaler = StandardScaler()
df[config.SENSOR_COLS] = scaler.fit_transform(df[config.SENSOR_COLS])

print("\n✓ Data normalized (mean=0, std=1)")
print(f"\nNormalized data statistics:")
print(df[config.SENSOR_COLS].describe())

# Save Scaler (required for inference)
scaler_path = Path(config.PROCESSED_FOLDER) / 'scaler.pkl'
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)
print(f"\n✓ Scaler saved: {scaler_path}")


# 3. CREATING SLIDING WINDOW AND FEATURE EXTRACTION

print("\n" + "=" * 80)
print("3. SLIDING WINDOW AND FEATURE EXTRACTION")
print("=" * 80)

def extract_features(window_data):
    """
    Extracts statistical properties from a window

    Args:
        window_data: DataFrame (window_size x 6)

    Returns:
        dict: Feature dictionary
    """
    features = {}
    
    for col in config.SENSOR_COLS:
        values = window_data[col].values
        
        # Statistical features
        features[f'{col}_mean'] = np.mean(values)
        features[f'{col}_std'] = np.std(values)
        features[f'{col}_min'] = np.min(values)
        features[f'{col}_max'] = np.max(values)
        features[f'{col}_median'] = np.median(values)
        features[f'{col}_range'] = np.max(values) - np.min(values)
        
        # Additional features
        features[f'{col}_q25'] = np.percentile(values, 25)
        features[f'{col}_q75'] = np.percentile(values, 75)
        features[f'{col}_iqr'] = features[f'{col}_q75'] - features[f'{col}_q25']
        
    return features


def create_windows(df, window_size, overlap):
    """
    Create dataset with sliding window
    
    Args:
        df: Input DataFrame
        window_size: Window size
        overlap: Overlap ratio (0-1)
    
    Returns:
        features_df: Feature DataFrame
        labels: Label array
    """
    step_size = int(window_size * (1 - overlap))
    
    all_features = []
    all_labels = []
    
    # Create a separate window for each activity
    for activity in df['Activity'].unique():
        activity_df = df[df['Activity'] == activity].reset_index(drop=True)
        
        # Sliding window
        for start_idx in range(0, len(activity_df) - window_size + 1, step_size):
            end_idx = start_idx + window_size
            window = activity_df.iloc[start_idx:end_idx]
            
            # Feature extraction
            features = extract_features(window[config.SENSOR_COLS])
            all_features.append(features)
            all_labels.append(activity)
    
    # Convert to DataFrame
    features_df = pd.DataFrame(all_features)
    labels = np.array(all_labels)
    
    return features_df, labels


print(f"\n🔄 Window is being created...")
print(f"  Window size: {config.WINDOW_SIZE}")
print(f"  Step size: {int(config.WINDOW_SIZE * (1 - config.OVERLAP))}")
print(f"  Overlap: {config.OVERLAP * 100:.0f}%")

X, y = create_windows(df, config.WINDOW_SIZE, config.OVERLAP)

print(f"\n✓ {len(X):,} window created")
print(f"✓ {X.shape[1]} feature extracted")
print(f"\nFeature list (top 10):")
for i, col in enumerate(X.columns[:10], 1):
    print(f"  {i:2d}. {col}")
print(f"  ... ({X.shape[1] - 10} more feature)")

# Activity distribution per window
print(f"\n📊 Activity distribution per window:")
unique, counts = np.unique(y, return_counts=True)
for activity, count in zip(unique, counts):
    print(f"  {activity:30s}: {count:7,} (%{count/len(y)*100:.1f})")



# 4. LABEL ENCODING

print("\n" + "=" * 80)
print("4. LABEL ENCODING")
print("=" * 80)

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\n✓ Labels have been encoded.:")
for i, activity in enumerate(label_encoder.classes_):
    print(f"  {activity:30s} → {i}")

# Save Label encoder
encoder_path = Path(config.PROCESSED_FOLDER) / 'label_encoder.pkl'
with open(encoder_path, 'wb') as f:
    pickle.dump(label_encoder, f)
print(f"\n✓ Label encoder saved: {encoder_path}")



# 5. TRAIN/VALIDATION/TEST SPLIT

print("\n" + "=" * 80)
print("5. TRAIN/VALIDATION/TEST SPLIT")
print("=" * 80)

# First, separate the train and temp (val + test) sessions.
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y_encoded,
    test_size=(config.VAL_RATIO + config.TEST_RATIO),
    random_state=config.RANDOM_STATE,
    stratify=y_encoded
)

# Allocate Temp to val and test.
val_ratio_adjusted = config.VAL_RATIO / (config.VAL_RATIO + config.TEST_RATIO)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=(1 - val_ratio_adjusted),
    random_state=config.RANDOM_STATE,
    stratify=y_temp
)

print(f"\n✓ Data splitted:")
print(f"  Training:   {len(X_train):7,} samples ({len(X_train)/len(X)*100:.1f}%)")
print(f"  Validation: {len(X_val):7,} samples ({len(X_val)/len(X)*100:.1f}%)")
print(f"  Test:       {len(X_test):7,} samples ({len(X_test)/len(X)*100:.1f}%)")

# Check class assignments in each split
def print_class_distribution(y, label_encoder, title):
    """Print class distribution"""
    print(f"\n{title}:")
    unique, counts = np.unique(y, return_counts=True)
    for label_idx, count in zip(unique, counts):
        activity = label_encoder.classes_[label_idx]
        print(f"  {activity:30s}: {count:5,} (%{count/len(y)*100:.1f})")

print_class_distribution(y_train, label_encoder, "Training Set")
print_class_distribution(y_val, label_encoder, "Validation Set")
print_class_distribution(y_test, label_encoder, "Test Set")



# 6. DATA SAVING

print("\n" + "=" * 80)
print("6. DATA SAVING")
print("=" * 80)

# Save in NumPy format (for ML models)
np.save(Path(config.PROCESSED_FOLDER) / 'X_train.npy', X_train.values)
np.save(Path(config.PROCESSED_FOLDER) / 'X_val.npy', X_val.values)
np.save(Path(config.PROCESSED_FOLDER) / 'X_test.npy', X_test.values)
np.save(Path(config.PROCESSED_FOLDER) / 'y_train.npy', y_train)
np.save(Path(config.PROCESSED_FOLDER) / 'y_val.npy', y_val)
np.save(Path(config.PROCESSED_FOLDER) / 'y_test.npy', y_test)

print("\n✓ NumPy files saved:")
print(f"  {config.PROCESSED_FOLDER}/X_train.npy")
print(f"  {config.PROCESSED_FOLDER}/X_val.npy")
print(f"  {config.PROCESSED_FOLDER}/X_test.npy")
print(f"  {config.PROCESSED_FOLDER}/y_train.npy")
print(f"  {config.PROCESSED_FOLDER}/y_val.npy")
print(f"  {config.PROCESSED_FOLDER}/y_test.npy")

# Also save in CSV format (for review)
train_df = X_train.copy()
train_df['label'] = label_encoder.inverse_transform(y_train)
train_df.to_csv(Path(config.PROCESSED_FOLDER) / 'train.csv', index=False)

val_df = X_val.copy()
val_df['label'] = label_encoder.inverse_transform(y_val)
val_df.to_csv(Path(config.PROCESSED_FOLDER) / 'val.csv', index=False)

test_df = X_test.copy()
test_df['label'] = label_encoder.inverse_transform(y_test)
test_df.to_csv(Path(config.PROCESSED_FOLDER) / 'test.csv', index=False)

print("\n✓ CSV files saved:")
print(f"  {config.PROCESSED_FOLDER}/train.csv")
print(f"  {config.PROCESSED_FOLDER}/val.csv")
print(f"  {config.PROCESSED_FOLDER}/test.csv")

# Save feature names
feature_names = X.columns.tolist()
with open(Path(config.PROCESSED_FOLDER) / 'feature_names.json', 'w') as f:
    json.dump(feature_names, f, indent=2)

print(f"\n✓ Feature names saved: {config.PROCESSED_FOLDER}/feature_names.json")



# 7. GENERATE SEQUENCE DATA FOR DEEP LEARNING

print("\n" + "=" * 80)
print("7. Sequence Data for Deep Learning")
print("=" * 80)

def create_sequences(df, window_size, overlap):
    """
    Generate 3D sequence data for LSTM and CNN.
    Shape: (n_samples, window_size, n_features)
    """
    step_size = int(window_size * (1 - overlap))
    
    sequences = []
    labels = []
    
    for activity in df['Activity'].unique():
        activity_df = df[df['Activity'] == activity].reset_index(drop=True)
        
        for start_idx in range(0, len(activity_df) - window_size + 1, step_size):
            end_idx = start_idx + window_size
            window = activity_df.iloc[start_idx:end_idx][config.SENSOR_COLS].values
            
            sequences.append(window)
            labels.append(activity)
    
    return np.array(sequences), np.array(labels)

print("\n🔄 Sequence data are being created...")
X_seq, y_seq = create_sequences(df, config.WINDOW_SIZE, config.OVERLAP)

print(f"\n✓ Sequence shape: {X_seq.shape}")
print(f"  Samples: {X_seq.shape[0]}")
print(f"  Time steps: {X_seq.shape[1]}")
print(f"  Features: {X_seq.shape[2]}")

# Encode labels
y_seq_encoded = label_encoder.transform(y_seq)

# Train/Val/Test split
X_seq_train, X_seq_temp, y_seq_train, y_seq_temp = train_test_split(
    X_seq, y_seq_encoded,
    test_size=(config.VAL_RATIO + config.TEST_RATIO),
    random_state=config.RANDOM_STATE,
    stratify=y_seq_encoded
)

X_seq_val, X_seq_test, y_seq_val, y_seq_test = train_test_split(
    X_seq_temp, y_seq_temp,
    test_size=(1 - val_ratio_adjusted),
    random_state=config.RANDOM_STATE,
    stratify=y_seq_temp
)

# Save
np.save(Path(config.PROCESSED_FOLDER) / 'X_seq_train.npy', X_seq_train)
np.save(Path(config.PROCESSED_FOLDER) / 'X_seq_val.npy', X_seq_val)
np.save(Path(config.PROCESSED_FOLDER) / 'X_seq_test.npy', X_seq_test)
np.save(Path(config.PROCESSED_FOLDER) / 'y_seq_train.npy', y_seq_train)
np.save(Path(config.PROCESSED_FOLDER) / 'y_seq_val.npy', y_seq_val)
np.save(Path(config.PROCESSED_FOLDER) / 'y_seq_test.npy', y_seq_test)

print("\n✓ Sequence data saved:")
print(f"  {config.PROCESSED_FOLDER}/X_seq_train.npy (shape: {X_seq_train.shape})")
print(f"  {config.PROCESSED_FOLDER}/X_seq_val.npy (shape: {X_seq_val.shape})")
print(f"  {config.PROCESSED_FOLDER}/X_seq_test.npy (shape: {X_seq_test.shape})")



# 8. METAVERİ VE ÖZET

print("\n" + "=" * 80)
print("8. GENERATING METADATA")
print("=" * 80)

metadata = {
    'preprocessing_info': {
        'window_size': config.WINDOW_SIZE,
        'overlap': config.OVERLAP,
        'step_size': int(config.WINDOW_SIZE * (1 - config.OVERLAP)),
        'normalization': 'StandardScaler',
        'random_state': config.RANDOM_STATE
    },
    'data_splits': {
        'train': {
            'n_samples': len(X_train),
            'percentage': f"{len(X_train)/len(X)*100:.1f}%"
        },
        'validation': {
            'n_samples': len(X_val),
            'percentage': f"{len(X_val)/len(X)*100:.1f}%"
        },
        'test': {
            'n_samples': len(X_test),
            'percentage': f"{len(X_test)/len(X)*100:.1f}%"
        }
    },
    'features': {
        'n_features': X.shape[1],
        'feature_names': feature_names
    },
    'labels': {
        'n_classes': len(label_encoder.classes_),
        'class_names': label_encoder.classes_.tolist(),
        'encoding': {name: idx for idx, name in enumerate(label_encoder.classes_)}
    },
    'sequence_data': {
        'shape': list(X_seq.shape),
        'train_shape': list(X_seq_train.shape),
        'val_shape': list(X_seq_val.shape),
        'test_shape': list(X_seq_test.shape)
    }
}

# save as JSON
metadata_path = Path(config.PROCESSED_FOLDER) / 'metadata.json'
with open(metadata_path, 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"\n✓ Metadata saved: {metadata_path}")




# 9. ÖZET RAPOR

print("\n" + "=" * 80)
print("PREPROCESSING SUMMARY REPORT")
print("=" * 80)

report = f"""
HAR PROJECT - DATA PREPROCESSING REPORT
{'='*80}

1. PREPROCESSING PARAMETRERS
   - Window Size: {config.WINDOW_SIZE} samples
   - Overlap: {config.OVERLAP*100:.0f}%
   - Step Size: {int(config.WINDOW_SIZE * (1 - config.OVERLAP))} samples
   - Normalization: StandardScaler (mean=0, std=1)

2. DATA GENERATED
   Traditional ML (Feature Extraction):
   - Train:      {len(X_train):7,} samples ({len(X_train)/len(X)*100:.1f}%)
   - Validation: {len(X_val):7,} samples ({len(X_val)/len(X)*100:.1f}%)
   - Test:       {len(X_test):7,} samples ({len(X_test)/len(X)*100:.1f}%)
   - Features:   {X.shape[1]} (9 features per sensor × 6 sensors)

   Deep Learning (Sequences):
   - Train:      {X_seq_train.shape[0]:7,} sequences (shape: {X_seq_train.shape})
   - Validation: {X_seq_val.shape[0]:7,} sequences (shape: {X_seq_val.shape})
   - Test:       {X_seq_test.shape[0]:7,} sequences (shape: {X_seq_test.shape})

3. FEATURE EXTRACTION
   9 features per window × 6 sensors = 54 features:
   - mean, std, min, max, median
   - range, q25, q75, iqr

4. SAVED FILES
   Traditional ML:
   ✓ X_train.npy, y_train.npy
   ✓ X_val.npy, y_val.npy
   ✓ X_test.npy, y_test.npy
   ✓ train.csv, val.csv, test.csv

   Deep Learning:
   ✓ X_seq_train.npy, y_seq_train.npy
   ✓ X_seq_val.npy, y_seq_val.npy
   ✓ X_seq_test.npy, y_seq_test.npy

   Models & Metadata:
   ✓ scaler.pkl (StandardScaler)
   ✓ label_encoder.pkl (LabelEncoder)
   ✓ feature_names.json
   ✓ metadata.json

5. NEXT STEP: STAGE 3 - TRADITIONAL ML MODELS
   - Random Forest
   - XGBoost
   - AdaBoost

{'='*80}
Tarih: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

print(report)

# Save report
report_path = Path(config.PROCESSED_FOLDER) / 'preprocessing_report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(report)

print(f"✅ Report saved: {report_path}")

print("\n" + "=" * 80)
print("STAGE 2 COMPLETED ✅")
print("=" * 80)

print(f"\n📂 Created files ({config.PROCESSED_FOLDER}/):")
print("  📊 Numpy Files:")
print("     X_train.npy, X_val.npy, X_test.npy")
print("     y_train.npy, y_val.npy, y_test.npy")
print("     X_seq_train.npy, X_seq_val.npy, X_seq_test.npy")
print("     y_seq_train.npy, y_seq_val.npy, y_seq_test.npy")
print("  📄 CSV Files:")
print("     train.csv, val.csv, test.csv")
print("  🔧 Models:")
print("     scaler.pkl, label_encoder.pkl")
print("  📝 Metadata:")
print("     feature_names.json, metadata.json")
print("     preprocessing_report.txt")

print("\n🚀 Next step: STEP 3 - TRADITIONAL ML MODELS")
print("   (Random Forest, XGBoost, AdaBoost)")