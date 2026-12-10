"""
HAR Project - Phase 1: Data Analysis and Exploration (EDA)
===================================================
This notebook performs data analysis for the Human Activity Recognition project.

To-do list:
1. Data loading and overview
2. Statistical analysis
3. Activity distributions
4. Visualization of sensor signals
5. Correlation analysis
6. Data quality control
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Visualization settings
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

print("=" * 80)
print("HAR PROJECT - STAGE 1: DATA ANALYSIS AND EXPLORATION")
print("=" * 80)


# 1. DATA LOADING AND OVERVIEW

def load_all_activity_data(data_folder):
    """
        The activity loads and merges all CSV files.

        Args:
        data_folder (str): Path to the folder containing the CSV files

        Returns:
        pd.DataFrame: Merged dataset
    """
    data_path = Path(data_folder)
    all_files = list(data_path.glob("*.csv"))
    
    print(f"\n📁 The CSV files that were found: {len(all_files)}")
    
    dataframes = []
    file_info = []
    
    for file in all_files:
        df = pd.read_csv(file)
        dataframes.append(df)
        
        # Get the activity name from the Label column
        activity = df['Label'].iloc[0].split('_')[0:-1]  # Remove the last part (ID)
        activity_name = '_'.join(activity)
        
        file_info.append({
            'File': file.name,
            'Activity': activity_name,
            'Row Number': len(df),
            'Time (sec)': len(df) / 100  # 100 Hz 
        })
        
        print(f"  ✓ {file.name}: {len(df)} satır - {activity_name}")
    
    # Concat all datasets
    combined_df = pd.concat(dataframes, ignore_index=True)
    
    # Convert sensor columns to float (data type correction)
    sensor_columns = ['gyro_x', 'gyro_y', 'gyro_z', 'accel_x', 'accel_y', 'accel_z']
    for col in sensor_columns:
        combined_df[col] = pd.to_numeric(combined_df[col], errors='coerce')
    
    # Summary table
    info_df = pd.DataFrame(file_info)
    print("\n" + "=" * 80)
    print("Folder Summary Table:")
    print("=" * 80)
    print(info_df.to_string(index=False))
    print(f"\n📊 Total row number: {len(combined_df):,}")
    
    return combined_df, info_df


def extract_activity_name(label):
    """Extracts the activity name from the label (without the ID)."""
    parts = label.split('_')
    # Remove the last part because it's the ID.
    return '_'.join(parts[:-1])


# Data folder - LOCATION THE USER NEEDS TO CHANGE
DATA_FOLDER = "data/raw"  # Folder that contains csv files

print("\n🔍 Data laoding...")
try:
    df, file_info = load_all_activity_data(DATA_FOLDER)
    
    # Add activity column (clean version)
    df['Activity'] = df['Label'].apply(extract_activity_name)
    
except FileNotFoundError:
    print(f"\n❌ ERROR: '{DATA_FOLDER}' folder not found!")
    print("Please replace the DATA_FOLDER variable with the correct folder path.")
    print("\Example:")
    print('  DATA_FOLDER = "C:/Users/user/HAR_Project/data/raw"')
    raise

# Basic information
print("\n" + "=" * 80)
print("DATASET GENERAL INFORMATION")
print("=" * 80)
print(f"Total number of samples: {len(df):,}")
print(f"Number of features: {len(df.columns) - 2}")  # Excluding Label ve Activity 
print(f"Number of activities: {df['Activity'].nunique()}")
print(f"\Activities:")
for activity in sorted(df['Activity'].unique()):
    count = len(df[df['Activity'] == activity])
    percentage = (count / len(df)) * 100
    print(f"  • {activity}: {count:,} example (%{percentage:.1f})")

# first few lines
print("\n" + "=" * 80)
print("First 10 lines")
print("=" * 80)
print(df.head(10))

# # Data types and missing value checking
print("\n" + "=" * 80)
print("# Data types and missing value checking")
print("=" * 80)
print(df.info())
print(f"\nMissing value count:\n{df.isnull().sum()}")

# 2. STATISTICAL ANALYSIS

print("\n" + "=" * 80)
print("2. STATISTICAL SUMMARY")
print("=" * 80)

# Sensor Columns
sensor_cols = ['gyro_x', 'gyro_y', 'gyro_z', 'accel_x', 'accel_y', 'accel_z']

print("\nStatistics for all data:")
print(df[sensor_cols].describe())

# Separate statistics for each activity
print("\n" + "=" * 80)
print("STATISTICS BY ACTIVITY")
print("=" * 80)

for activity in sorted(df['Activity'].unique()):
    activity_df = df[df['Activity'] == activity]
    print(f"\n{'='*40}")
    print(f"📊 {activity}")
    print(f"{'='*40}")
    print(activity_df[sensor_cols].describe())


# 3. VISUALIZATION


print("\n" + "=" * 80)
print("VISUALS ARE BEING CREATED...")
print("=" * 80)

# 3.1 Activity Distribution
plt.figure(figsize=(12, 6))
activity_counts = df['Activity'].value_counts()
bars = plt.bar(range(len(activity_counts)), activity_counts.values)
plt.xticks(range(len(activity_counts)), activity_counts.index, rotation=45, ha='right')
plt.xlabel('Activity')
plt.ylabel('Number of Samples')
plt.title('Data Distribution by Activity')
plt.grid(axis='y', alpha=0.3)

# Write the values ​​on the bars
for i, (bar, count) in enumerate(zip(bars, activity_counts.values)):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
             f'{count}\n(%{count/len(df)*100:.1f})',
             ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('results/01_activity_distribution.png', dpi=300, bbox_inches='tight')
print("  ✓ Graphic saved: results/01_activity_distribution.png")
plt.show()

# 3.2 Time Series View of Sensor Signals
fig, axes = plt.subplots(3, 2, figsize=(15, 12))
fig.suptitle('Sensor Signals - Samples from Each Activity (First 200 samples)', 
             fontsize=14, fontweight='bold')

activities = sorted(df['Activity'].unique())
colors = plt.cm.tab10(np.linspace(0, 1, len(activities)))

for idx, sensor in enumerate(sensor_cols):
    row = idx // 2
    col = idx % 2
    ax = axes[row, col]
    
    for activity, color in zip(activities, colors):
        activity_data = df[df['Activity'] == activity][sensor].iloc[:200]
        ax.plot(activity_data, label=activity, alpha=0.7, linewidth=1.5, color=color)
    
    ax.set_title(sensor.upper(), fontweight='bold')
    ax.set_xlabel('Time (samples)')
    ax.set_ylabel('Value')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=8)

plt.tight_layout()
plt.savefig('results/02_sensor_signals_time_series.png', dpi=300, bbox_inches='tight')
print("  ✓ Graphic saved: results/02_sensor_signals_time_series.png")
plt.show()

# 3.3 Box Plot - Distribution of Sensor Values ​​(According to Activities)
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Distribution of Sensor Values ​​According to Activities', 
             fontsize=14, fontweight='bold')

for idx, sensor in enumerate(sensor_cols):
    row = idx // 3
    col = idx % 3
    ax = axes[row, col]
    
    # Box plot for each activity
    data_to_plot = [df[df['Activity'] == act][sensor].values 
                    for act in sorted(df['Activity'].unique())]
    
    bp = ax.boxplot(data_to_plot, labels=sorted(df['Activity'].unique()),
                    patch_artist=True, showfliers=False)
    
    # Coloring
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_title(sensor.upper(), fontweight='bold')
    ax.set_ylabel('Value')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/03_sensor_boxplots.png', dpi=300, bbox_inches='tight')
print("  ✓ Chart saved: results/03_sensor_boxplots.png")
plt.show()

# 3.4 Correlation Matrix
plt.figure(figsize=(10, 8))
correlation_matrix = df[sensor_cols].corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Sensor Characteristics Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('results/04_correlation_matrix.png', dpi=300, bbox_inches='tight')
print("  ✓ Chart saved: results/04_correlation_matrix.png")
plt.show()

# 3.5 Violin Plot - Detailed Distribution
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Detailed Distribution of Sensor Values ​​(Violin Plot)', 
             fontsize=14, fontweight='bold')

for idx, sensor in enumerate(sensor_cols):
    row = idx // 3
    col = idx % 3
    ax = axes[row, col]
    
    sns.violinplot(data=df, x='Activity', y=sensor, ax=ax, palette='husl')
    ax.set_title(sensor.upper(), fontweight='bold')
    ax.set_xlabel('')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/05_sensor_violin_plots.png', dpi=300, bbox_inches='tight')
print("  ✓ Graphic saved: results/05_sensor_violin_plots.png")
plt.show()

# 3.6 Detailed Signal View for Each Activity
n_activities = len(activities)
fig, axes = plt.subplots(n_activities, 1, figsize=(15, 3*n_activities))
if n_activities == 1:
    axes = [axes]

fig.suptitle('All Sensor Signals for Each Activity (First 300 samples)', 
             fontsize=14, fontweight='bold')

for idx, activity in enumerate(activities):
    ax = axes[idx]
    activity_data = df[df['Activity'] == activity].iloc[:300]
    
    for sensor in sensor_cols:
        ax.plot(activity_data[sensor].values, label=sensor, alpha=0.7, linewidth=1.5)
    
    ax.set_title(f'{activity}', fontweight='bold', fontsize=12)
    ax.set_xlabel('Time (samples)')
    ax.set_ylabel('Value')
    ax.legend(loc='upper right', ncol=6, fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/06_activity_detailed_signals.png', dpi=300, bbox_inches='tight')
print("  ✓ Chart Saved: results/06_activity_detailed_signals.png")
plt.show()


# 4. DATA QUALITY CONTROL AND ANALYSIS

print("\n" + "=" * 80)
print("DATA QUALITY ANALYSIS")
print("=" * 80)

# Outlier control (IQR method)
print("\n📊 Outlier Analysis (IQR method):")
print("-" * 80)

outlier_counts = {}
for sensor in sensor_cols:
    Q1 = df[sensor].quantile(0.25)
    Q3 = df[sensor].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[sensor] < lower_bound) | (df[sensor] > upper_bound)]
    outlier_counts[sensor] = len(outliers)
    
    print(f"{sensor:12s}: {len(outliers):6d} outlier (%{len(outliers)/len(df)*100:.2f})")

# Zero or fixed value check
print("\n📊 Zero/Constant Value Control:")
print("-" * 80)

for sensor in sensor_cols:
    zero_count = (df[sensor] == 0).sum()
    unique_count = df[sensor].nunique()
    
    print(f"{sensor:12s}: {zero_count:6d} zero value, {unique_count:6d} unique value")

# Sample imbalance per activity
print("\n📊 Class Inequality Analysis:")
print("-" * 80)

activity_counts = df['Activity'].value_counts()
min_samples = activity_counts.min()
max_samples = activity_counts.max()
imbalance_ratio = max_samples / min_samples

print(f"Minimum example: {min_samples}")
print(f"Most examples: {max_samples}")
print(f"Imbalance rate: {imbalance_ratio:.2f}")

if imbalance_ratio > 2:
    print("\n⚠️  WARNING: There is an imbalance between classes!")
    print("   Suggested solutions: SMOTE, class_weight, undersampling/oversampling")
else:
    print("\n✓ Classes are balanced.")

# 5. CREATE SUMMARY REPORT


print("\n" + "=" * 80)
print("SUMMARY REPORT")
print("=" * 80)

report = f"""
HAR PROJECT - DATA ANALYSIS REPORT
{'='*80}

1. DATASET GENERAL INFORMATION
   - Total number of samples: {len(df):,}
   - Number of features: {len(sensor_cols)}
   - Number of features: {df['Activity'].nunique()}
   - Missing value: {'None' if df.isnull().sum().sum() == 0 else 'Exists'}

2. ACTIVITY DISTRIBUTION
{activity_counts.to_string()}

3. SENSOR STATISTICS (All Data)
   Mean ± Std:
"""

for sensor in sensor_cols:
    mean_val = df[sensor].mean()
    std_val = df[sensor].std()
    report += f"   {sensor:12s}: {mean_val:8.3f} ± {std_val:.3f}\n"

report += f"""
4. DATA QUALITY
   - Outlier ratio (mean): {np.mean(list(outlier_counts.values()))/len(df)*100:.2f}%
   - Class Imbalance Ratio: {imbalance_ratio:.2f}
   - Data Quality: {'Good ✓' if imbalance_ratio < 2 else 'ATTENTION REQUIRED ⚠️'}

5. SUGGESTIONS
   ✓ Normalization/Standardization is necessary (different scales)
   ✓ Feature extraction can be done with sliding window
   ✓ {'Class balancing may be required' if imbalance_ratio > 2 else 'Classes are balanced'}
   ✓ Time-series augmentation could be considered

6. NEXT STEP: STAGE 2 - DATA PREPROCESSING
    - Normalization (StandardScaler or MinMaxScaler)
    - Creating a sliding window (window_size=50-100)
    - Feature extraction (mean, std, min, max, etc.)
    - Train/Val/Test split (70%/15%/15%)

{'='*80}
Report Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

print(report)

# Save report
Path('results').mkdir(exist_ok=True)
with open('results/00_eda_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print("\n✅ Report saved: results/00_eda_report.txt")

# 6. RECORD SUMMARIZED DATA

# Activity based summary
activity_summary = df.groupby('Activity')[sensor_cols].agg(['mean', 'std', 'min', 'max'])
activity_summary.to_csv('results/activity_statistics_summary.csv')
print("✅ Statistical summary recorded: results/activity_statistics_summary.csv")

print("\n" + "=" * 80)
print("STAGE 1 COMPLETE! ✅")
print("=" * 80)
print("\nCreated files:")
print("  📊 results/01_activity_distribution.png")
print("  📊 results/02_sensor_signals_time_series.png")
print("  📊 results/03_sensor_boxplots.png")
print("  📊 results/04_correlation_matrix.png")
print("  📊 results/05_sensor_violin_plots.png")
print("  📊 results/06_activity_detailed_signals.png")
print("  📄 results/00_eda_report.txt")
print("  📄 results/activity_statistics_summary.csv")

print("\n🚀 Next step: STEP 2 - DATA PREPROCESSING")
print("   We can continue when you're ready!")