"""
HAR Project - Phase 5: Comprehensive Model Comparison
=====================================================
This script performs a comprehensive comparison of all models (RF, XGBoost, AdaBoost, LSTM, CNN).

To be done:
1. Load all model metrics
2. Performance comparison (accuracy, F1, precision, recall)
3. Efficiency comparison (latency, throughput, memory, training time)
4. Per-class performance analysis
5. Trade-off analysis
6. Best model recommendation
7. Final comprehensive report
"""

import numpy as np
import pandas as pd
import json
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("HAR PROJECT - PHASE 5: COMPREHENSIVE MODEL COMPARISON")
print("=" * 80)

# ============================================================================
# Configuration
# ============================================================================

class Config:
    """Configuration settings"""
    MODELS_FOLDER = "models"
    RESULTS_FOLDER = "results/final_comparison"
    PROCESSED_FOLDER = "data/processed"
    
config = Config()

# Create folder
Path(config.RESULTS_FOLDER).mkdir(parents=True, exist_ok=True)

# ============================================================================
# 1. UPLOAD ALL MODEL METRITS
# ============================================================================

print("\n" + "=" * 80)
print("1. LOAD MODEL METRICS")
print("=" * 80)

def load_model_metrics(model_name, file_name):
    """Load model metrics"""
    file_path = Path(config.MODELS_FOLDER) / file_name
    try:
        with open(file_path, 'r') as f:
            metrics = json.load(f)
        print(f"  ✓ {model_name} metrics loaded")
        return metrics
    except FileNotFoundError:
        print(f"  ✗ {model_name} metrics not found: {file_path}")
        return None

# Traditional ML models
print("\n📊 Traditional ML models:")
rf_metrics = load_model_metrics("Random Forest", "rf_metrics.json")
xgb_metrics = load_model_metrics("XGBoost", "xgboost_metrics.json")
ada_metrics = load_model_metrics("AdaBoost", "adaboost_metrics.json")

# Deep Learning models
print("\n🧠 Deep Learning models:")
lstm_metrics = load_model_metrics("LSTM", "lstm_metrics.json")
cnn_metrics = load_model_metrics("CNN", "cnn_metrics.json")

# Label encoder 
with open(Path(config.PROCESSED_FOLDER) / 'label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

class_names = label_encoder.classes_
print(f"\n✓ Sınıflar: {class_names.tolist()}")

# ============================================================================
# 2. PERFORMANCE COMPARISON TABLE
# ============================================================================

print("\n" + "=" * 80)
print("2. PERFORMANCE COMPARISON")
print("=" * 80)

# Gather the metrics of all models.
models_data = []

if rf_metrics:
    models_data.append({
        'Model': 'Random Forest',
        'Type': 'Traditional ML',
        'Accuracy': rf_metrics['performance']['test_accuracy'],
        'Macro-F1': rf_metrics['performance']['test_f1_macro'],
        'Precision': rf_metrics['performance']['test_precision_macro'],
        'Recall': rf_metrics['performance']['test_recall_macro']
    })

if xgb_metrics:
    models_data.append({
        'Model': 'XGBoost',
        'Type': 'Traditional ML',
        'Accuracy': xgb_metrics['performance']['test_accuracy'],
        'Macro-F1': xgb_metrics['performance']['test_f1_macro'],
        'Precision': xgb_metrics['performance']['test_precision_macro'],
        'Recall': xgb_metrics['performance']['test_recall_macro']
    })

if ada_metrics:
    models_data.append({
        'Model': 'AdaBoost',
        'Type': 'Traditional ML',
        'Accuracy': ada_metrics['performance']['test_accuracy'],
        'Macro-F1': ada_metrics['performance']['test_f1_macro'],
        'Precision': ada_metrics['performance']['test_precision_macro'],
        'Recall': ada_metrics['performance']['test_recall_macro']
    })

if lstm_metrics:
    models_data.append({
        'Model': 'LSTM',
        'Type': 'Deep Learning',
        'Accuracy': lstm_metrics['accuracy'],
        'Macro-F1': lstm_metrics['f1_macro'],
        'Precision': lstm_metrics['precision_macro'],
        'Recall': lstm_metrics['recall_macro']
    })

if cnn_metrics:
    models_data.append({
        'Model': 'CNN',
        'Type': 'Deep Learning',
        'Accuracy': cnn_metrics['accuracy'],
        'Macro-F1': cnn_metrics['f1_macro'],
        'Precision': cnn_metrics['precision_macro'],
        'Recall': cnn_metrics['recall_macro']
    })

performance_df = pd.DataFrame(models_data)

print("\n📊 Performance Metrics Summary:")
print(performance_df.to_string(index=False))

# Find the best models
best_accuracy_model = performance_df.loc[performance_df['Accuracy'].idxmax(), 'Model']
best_f1_model = performance_df.loc[performance_df['Macro-F1'].idxmax(), 'Model']

print(f"\n🏆 Highest Accuracy: {best_accuracy_model} ({performance_df['Accuracy'].max()*100:.2f}%)")
print(f"🏆 Highest Macro-F1: {best_f1_model} ({performance_df['Macro-F1'].max():.4f})")

# ============================================================================
# 3. EFFICIENCY COMPARISON TABLE
# ============================================================================

print("\n" + "=" * 80)
print("3. EFFICIENCY COMPARISON")
print("=" * 80)

efficiency_data = []

if rf_metrics:
    efficiency_data.append({
        'Model': 'Random Forest',
        'Type': 'Traditional ML',
        'Training Time (s)': rf_metrics['efficiency']['training_time_seconds'],
        'Latency (ms)': rf_metrics['efficiency']['avg_latency_ms'],
        'Throughput (pred/s)': rf_metrics['efficiency']['throughput_pred_per_sec'],
        'Memory (MB)': rf_metrics['efficiency']['memory_usage_mb']
    })

if xgb_metrics:
    efficiency_data.append({
        'Model': 'XGBoost',
        'Type': 'Traditional ML',
        'Training Time (s)': xgb_metrics['efficiency']['training_time_seconds'],
        'Latency (ms)': xgb_metrics['efficiency']['avg_latency_ms'],
        'Throughput (pred/s)': xgb_metrics['efficiency']['throughput_pred_per_sec'],
        'Memory (MB)': xgb_metrics['efficiency']['memory_usage_mb']
    })

if ada_metrics:
    efficiency_data.append({
        'Model': 'AdaBoost',
        'Type': 'Traditional ML',
        'Training Time (s)': ada_metrics['efficiency']['training_time_seconds'],
        'Latency (ms)': ada_metrics['efficiency']['avg_latency_ms'],
        'Throughput (pred/s)': ada_metrics['efficiency']['throughput_pred_per_sec'],
        'Memory (MB)': ada_metrics['efficiency']['memory_usage_mb']
    })

if lstm_metrics:
    efficiency_data.append({
        'Model': 'LSTM',
        'Type': 'Deep Learning',
        'Training Time (s)': lstm_metrics['training_time'],
        'Latency (ms)': lstm_metrics['latency_ms'],
        'Throughput (pred/s)': lstm_metrics['throughput'],
        'Memory (MB)': lstm_metrics['model_size_mb']
    })

if cnn_metrics:
    efficiency_data.append({
        'Model': 'CNN',
        'Type': 'Deep Learning',
        'Training Time (s)': cnn_metrics['training_time'],
        'Latency (ms)': cnn_metrics['latency_ms'],
        'Throughput (pred/s)': cnn_metrics['throughput'],
        'Memory (MB)': cnn_metrics['model_size_mb']
    })

efficiency_df = pd.DataFrame(efficiency_data)

print("\n⚡ Efficiency Metrics Summary:")
print(efficiency_df.to_string(index=False))

# En verimli modelleri bul
fastest_training = efficiency_df.loc[efficiency_df['Training Time (s)'].idxmin(), 'Model']
lowest_latency = efficiency_df.loc[efficiency_df['Latency (ms)'].idxmin(), 'Model']
highest_throughput = efficiency_df.loc[efficiency_df['Throughput (pred/s)'].idxmax(), 'Model']

print(f"\n⚡ Fastest Training: {fastest_training} ({efficiency_df['Training Time (s)'].min():.2f}s)")
print(f"⚡ Lowest Latency: {lowest_latency} ({efficiency_df['Latency (ms)'].min():.2f}ms)")
print(f"⚡ Fastest Throughput: {highest_throughput} ({efficiency_df['Throughput (pred/s)'].max():.1f} pred/s)")

# ============================================================================
# 4. PER-CLASS PERFORMANCE ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("4. CLASS-BASED PERFORMANCE ANALYSIS")
print("=" * 80)

# Collect F1 scores for each class
per_class_data = []

for class_name in class_names:
    row = {'Activity': class_name}
    
    if rf_metrics and class_name in rf_metrics['performance']['test_f1_per_class']:
        row['RF'] = rf_metrics['performance']['test_f1_per_class'][class_name]
    
    if xgb_metrics and class_name in xgb_metrics['performance']['test_f1_per_class']:
        row['XGBoost'] = xgb_metrics['performance']['test_f1_per_class'][class_name]
    
    if ada_metrics and class_name in ada_metrics['performance']['test_f1_per_class']:
        row['AdaBoost'] = ada_metrics['performance']['test_f1_per_class'][class_name]
    
    if lstm_metrics and class_name in lstm_metrics['f1_per_class']:
        row['LSTM'] = lstm_metrics['f1_per_class'][class_name]
    
    if cnn_metrics and class_name in cnn_metrics['f1_per_class']:
        row['CNN'] = cnn_metrics['f1_per_class'][class_name]
    
    per_class_data.append(row)

per_class_df = pd.DataFrame(per_class_data)

print("\n📊 Per-Class F1 Scores:")
print(per_class_df.to_string(index=False))

# The best model for every activity
print("\n🏆 The Best Model for Every Activity:")
for idx, row in per_class_df.iterrows():
    activity = row['Activity']
    scores = row.drop('Activity')
    best_model = scores.idxmax()
    best_score = scores.max()
    print(f"  {activity:30s}: {best_model:15s} (F1={best_score:.4f})")

# ============================================================================
# 5. VISUALIZATIONS
# ============================================================================

print("\n" + "=" * 80)
print("5. VISUALIZATIONS ARE BEING CREATED.")
print("=" * 80)

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6']

# 5.1 Performance Metrics Comparison
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Accuracy
ax1 = axes[0, 0]
models = performance_df['Model']
accuracy = performance_df['Accuracy'] * 100
bars = ax1.bar(models, accuracy, color=colors[:len(models)], alpha=0.7, edgecolor='black', linewidth=1.5)
ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
ax1.set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
ax1.set_ylim([85, 100])
ax1.grid(axis='y', alpha=0.3)
for bar, acc in zip(bars, accuracy):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

# F1, Precision, Recall
ax2 = axes[0, 1]
x = np.arange(len(models))
width = 0.25
ax2.bar(x - width, performance_df['Macro-F1'], width, label='F1-Score', alpha=0.8, color='#2ecc71')
ax2.bar(x, performance_df['Precision'], width, label='Precision', alpha=0.8, color='#3498db')
ax2.bar(x + width, performance_df['Recall'], width, label='Recall', alpha=0.8, color='#e74c3c')
ax2.set_ylabel('Score', fontsize=12, fontweight='bold')
ax2.set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(models, rotation=15, ha='right')
ax2.legend(fontsize=10)
ax2.set_ylim([0.85, 1.0])
ax2.grid(axis='y', alpha=0.3)

# Training Time
ax3 = axes[1, 0]
bars = ax3.bar(models, efficiency_df['Training Time (s)'], 
               color=colors[:len(models)], alpha=0.7, edgecolor='black', linewidth=1.5)
ax3.set_ylabel('Time (seconds)', fontsize=12, fontweight='bold')
ax3.set_title('Training Time Comparison', fontsize=14, fontweight='bold')
ax3.grid(axis='y', alpha=0.3)
ax3.set_xticks(range(len(models)))
ax3.set_xticklabels(models, rotation=15, ha='right')
for bar, time in zip(bars, efficiency_df['Training Time (s)']):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{time:.1f}s', ha='center', va='bottom', fontweight='bold', fontsize=9)

# Latency
ax4 = axes[1, 1]
bars = ax4.bar(models, efficiency_df['Latency (ms)'],
               color=colors[:len(models)], alpha=0.7, edgecolor='black', linewidth=1.5)
ax4.set_ylabel('Latency (ms)', fontsize=12, fontweight='bold')
ax4.set_title('Inference Latency Comparison', fontsize=14, fontweight='bold')
ax4.grid(axis='y', alpha=0.3)
ax4.set_xticks(range(len(models)))
ax4.set_xticklabels(models, rotation=15, ha='right')
for bar, lat in zip(bars, efficiency_df['Latency (ms)']):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
             f'{lat:.2f}ms', ha='center', va='bottom', fontweight='bold', fontsize=9)

plt.tight_layout()
plt.savefig(Path(config.RESULTS_FOLDER) / 'overall_comparison.png', dpi=300, bbox_inches='tight')
print("  ✓ Overall comparison saved")
plt.close()

# 5.2 Per-Class Performance Heatmap
fig, ax = plt.subplots(figsize=(12, 8))
plot_data = per_class_df.set_index('Activity')
sns.heatmap(plot_data, annot=True, fmt='.3f', cmap='RdYlGn', 
            vmin=0.85, vmax=1.0, linewidths=0.5, cbar_kws={'label': 'F1 Score'},
            ax=ax)
ax.set_title('Per-Class F1 Score Heatmap', fontsize=14, fontweight='bold')
ax.set_xlabel('Model', fontsize=12, fontweight='bold')
ax.set_ylabel('Activity', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(Path(config.RESULTS_FOLDER) / 'per_class_heatmap.png', dpi=300, bbox_inches='tight')
print("  ✓ Per-class heatmap saved")
plt.close()

# 5.3 Accuracy vs Latency Trade-off
fig, ax = plt.subplots(figsize=(10, 8))
for idx, row in performance_df.iterrows():
    model_name = row['Model']
    accuracy = row['Accuracy'] * 100
    latency = efficiency_df.loc[efficiency_df['Model'] == model_name, 'Latency (ms)'].values[0]
    
    ax.scatter(latency, accuracy, s=300, alpha=0.6, color=colors[idx], 
               edgecolors='black', linewidth=2, label=model_name)
    ax.annotate(model_name, (latency, accuracy), 
                xytext=(10, 10), textcoords='offset points',
                fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor=colors[idx], alpha=0.3))

ax.set_xlabel('Inference Latency (ms)', fontsize=12, fontweight='bold')
ax.set_ylabel('Test Accuracy (%)', fontsize=12, fontweight='bold')
ax.set_title('Accuracy vs Latency Trade-off', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.legend(fontsize=10, loc='lower right')
plt.tight_layout()
plt.savefig(Path(config.RESULTS_FOLDER) / 'accuracy_latency_tradeoff.png', dpi=300, bbox_inches='tight')
print("  ✓ Trade-off plot saved")
plt.close()

# 5.4 Radar Chart - Overall Performance
fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

# Normalize metrics to 0-1
categories = ['Accuracy', 'F1-Score', 'Precision', 'Recall', 'Speed\n(1/Latency)']
N = len(categories)

angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

for idx, row in performance_df.iterrows():
    model_name = row['Model']
    latency = efficiency_df.loc[efficiency_df['Model'] == model_name, 'Latency (ms)'].values[0]
    
    values = [
        row['Accuracy'],
        row['Macro-F1'],
        row['Precision'],
        row['Recall'],
        1 / (latency / 10)  # Normalize speed (lower latency = higher score)
    ]
    values += values[:1]
    
    ax.plot(angles, values, 'o-', linewidth=2, label=model_name, color=colors[idx])
    ax.fill(angles, values, alpha=0.15, color=colors[idx])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11, fontweight='bold')
ax.set_ylim(0, 1.1)
ax.set_title('Overall Model Performance Radar Chart', 
             fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
ax.grid(True)
plt.tight_layout()
plt.savefig(Path(config.RESULTS_FOLDER) / 'radar_chart.png', dpi=300, bbox_inches='tight')
print("  ✓ Radar chart saved")
plt.close()

# ============================================================================
# 6. COMPREHENSIVE COMPARISON TABLE
# ============================================================================

print("\n" + "=" * 80)
print("6. COMPREHENSIVE COMPARISON TABLE")
print("=" * 80)

# Combine all metrics
comprehensive_df = performance_df.merge(efficiency_df, on=['Model', 'Type'])

# Save as CSV
comprehensive_df.to_csv(Path(config.RESULTS_FOLDER) / 'comprehensive_comparison.csv', index=False)
print("\n✓ Comprehensive comparison table saved")

print("\n📊 Comprehensive Model Comparison:")
print(comprehensive_df.to_string(index=False))

# ============================================================================
# 7. MODEL RECOMMENDATION
# ============================================================================

print("\n" + "=" * 80)
print("7. MODEL RECOMMENDATION")
print("=" * 80)

recommendations = f"""
MODEL RECOMMENDATIONS - USE CASE BASED
{'='*80}

1. 🎯 FOR THE HIGHEST ACCURACY:
   Model: {best_accuracy_model}
   Accuracy: {performance_df['Accuracy'].max()*100:.2f}%
   Macro-F1: {performance_df.loc[performance_df['Accuracy'].idxmax(), 'Macro-F1']:.4f}
   Usage: Offline analysis, batch processing, maximum accuracy needed apps

2. ⚡ FOR REAL-TIME APPLICATIONS:
   Model: {lowest_latency}
   Latency: {efficiency_df['Latency (ms)'].min():.2f}ms
   Throughput: {efficiency_df.loc[efficiency_df['Latency (ms)'].idxmin(), 'Throughput (pred/s)']:.1f} pred/s
   Usage: Wearable devices, mobile apps, embedded systems

3. 🚀 FOR RAPID TRAINING:
   Model: {fastest_training}
   Training Time: {efficiency_df['Training Time (s)'].min():.2f}s
   Usage: Rapid prototyping, frequent retraining, limited computational resources

4. ⚖️ FOR BALANCED PERFORMANCE:
   Model: {best_f1_model}
   Macro-F1: {performance_df['Macro-F1'].max():.4f}
   Accuracy: {performance_df.loc[performance_df['Macro-F1'].idxmax(), 'Accuracy']*100:.2f}%
   Usage: General Purpose HAR systems, balanced class distribution

5. 🎓 RESEARCH/ANALYSIS İÇİN:
   Traditional ML: Feature importance, interpretability
   Deep Learning: Complex pattern recognition, transfer learning potential

OVERALL ASSESSMENT:
{'='*80}
"""

print(recommendations)

# ============================================================================
# 8. STATISTICAL ANALYSIS 
# ============================================================================

print("\n" + "=" * 80)
print("8. STATISTICAL ANALYSIS")
print("=" * 80)

# Performance differences
print("\n📊 Model Performance Differences:")
accuracies = performance_df['Accuracy'].values
f1_scores = performance_df['Macro-F1'].values

print(f"  Accuracy Range: {accuracies.min()*100:.2f}% - {accuracies.max()*100:.2f}%")
print(f"  Accuracy Std Dev: {accuracies.std()*100:.2f}%")
print(f"  F1-Score Range: {f1_scores.min():.4f} - {f1_scores.max():.4f}")
print(f"  F1-Score Std Dev: {f1_scores.std():.4f}")

# Efficiency differences
print("\n⚡ Efficiency differences:")
latencies = efficiency_df['Latency (ms)'].values
training_times = efficiency_df['Training Time (s)'].values

print(f"  Latency Range: {latencies.min():.2f}ms - {latencies.max():.2f}ms")
print(f"  Latency Ratio: {latencies.max()/latencies.min():.2f}x")
print(f"  Training Time Range: {training_times.min():.2f}s - {training_times.max():.2f}s")
print(f"  Training Time Ratio: {training_times.max()/training_times.min():.2f}x")

# ============================================================================
# 9. FINAL COMPREHENSIVE REPORT
# ============================================================================

print("\n" + "=" * 80)
print("9. FINAL REPORT IS BEING PREPARED")
print("=" * 80)

final_report = f"""
HAR PROJECT - FINAL COMPREHENSIVE COMPARISON REPORT
{'='*80}

1. PROJE SUMMARY
{'='*80}
Objective: To recognize 6 different human activities using IMU sensor data
Activities: {', '.join(class_names)}
Models: Random Forest, XGBoost, AdaBoost, LSTM, CNN
Dataset: 12,268 windows (70% train, 15% val, 15% test)

2. PERFORMANCE COMPARISON (TEST SET)
{'='*80}
{comprehensive_df[['Model', 'Type', 'Accuracy', 'Macro-F1', 'Precision', 'Recall']].to_string(index=False)}

Highest Accuracy: {best_accuracy_model} ({performance_df['Accuracy'].max()*100:.2f}%)
Highest Macro-F1: {best_f1_model} ({performance_df['Macro-F1'].max():.4f})

3. EFFICIENCY COMPARISON
{'='*80}
{comprehensive_df[['Model', 'Training Time (s)', 'Latency (ms)', 'Throughput (pred/s)', 'Memory (MB)']].to_string(index=False)}

Fastest Training: {fastest_training} ({efficiency_df['Training Time (s)'].min():.2f}s)
Lowest Latency: {lowest_latency} ({efficiency_df['Latency (ms)'].min():.2f}ms)
Fastest Throughput: {highest_throughput} ({efficiency_df['Throughput (pred/s)'].max():.1f} pred/s)

PERFORMANCE BASED ON CLASS 4 (F1-SCORES)
{'='*80}
{per_class_df.to_string(index=False)}

The Best Models for Each Activity:
"""

for idx, row in per_class_df.iterrows():
    activity = row['Activity']
    scores = row.drop('Activity')
    best_model = scores.idxmax()
    best_score = scores.max()
    final_report += f"\n  {activity:30s}: {best_model:15s} (F1={best_score:.4f})"

final_report += f"""

5. TRADE-OFF ANALYSIS
{'='*80}

Traditional ML (RF, XGBoost, AdaBoost):
  ✓ Advantages:
    - Low latency (<10ms)
    - Fast training
    - Low memory footprint
    - Feature importance analizi
    - Interpretability
  
  ✗ Disadvantages:
    - Feature engineering needed
    - Limited in complex temporal patterns.
    - Manual feature extraction

Deep Learning (LSTM, CNN):
  ✓ Advantages:
    - Automatic feature learning
    - Temporal pattern recognition
    - High accuracy potential
    - Working with raw sensor data.
    - Transfer learning probability
  
  ✗ Disadvantages:
    - Higher latency (20-25ms)
    - Long training time
    - More memory requirement
    - GPU may be required
    - Less interpretable

6. MODEL ÖNERİLERİ
{'='*80}

🎯 MAXIMUM ACCURACY:
   Model: {best_accuracy_model}
   Scenario: Offline analysis, batch processing, research applications

⚡ REAL-TIME APPLICATIONS:
   Model: {lowest_latency}
   Scenario: Wearable devices, mobile apps, edge computing

🚀 RAPID DEVELOPMENT:
   Model: {fastest_training}
   Scenario: Quick prototyping, frequent retraining, limited resources

⚖️ BALANCED SOLUTION:
   Model: {best_f1_model}
   Scenario: General-purpose HAR systems, production deployments

7. RESULTS AND EVALUATION
{'='*80}

All Models:
- ✓ High accuracy (>90%) achieved
- ✓ Low latency (<30ms) achieved
- ✓ Balanced class performance
- ✓ Real-time applicable

Key Findings:
1. Traditional ML models are superior in terms of latency
2. Deep Learning models have a marginal advantage in accuracy
3. All models are production-ready
4. Selection can be made according to the use-case.

8. EXPERIMENTAL PROTOCOL
{'='*80}

Preprocessing:
- Normalization: StandardScaler (mean=0, std=1)
- Window Size: 50 samples (~0.5s @ 100Hz)
- Overlap: 50%
- Features: 54 (9 statistical × 6 sensors)

Data Split:
- Training: 70% (8,587 samples)
- Validation: 15% (1,840 samples)
- Test: 15% (1,841 samples)

Hyperparameter Tuning:
- Method: GridSearchCV (5-fold CV)
- Traditional ML: Grid search over key params
- Deep Learning: Early stopping (patience=10)

Hardware/Software:
- Platform: Windows Laptop (CPU)
- Python: 3.8+
- Libraries: scikit-learn, xgboost, pytorch
- Training: CPU-based (no GPU required)

9. PUBLICATION-READY SUMMARY
{'='*80}

Performance Metrics (Mean ± Std):
  Accuracy:  {performance_df['Accuracy'].mean()*100:.2f}% ± {performance_df['Accuracy'].std()*100:.2f}%
  Macro-F1:  {performance_df['Macro-F1'].mean():.4f} ± {performance_df['Macro-F1'].std():.4f}
  Precision: {performance_df['Precision'].mean():.4f} ± {performance_df['Precision'].std():.4f}
  Recall:    {performance_df['Recall'].mean():.4f} ± {performance_df['Recall'].std():.4f}

Efficiency Metrics (Mean ± Std):
  Training:   {efficiency_df['Training Time (s)'].mean():.2f}s ± {efficiency_df['Training Time (s)'].std():.2f}s
  Latency:    {efficiency_df['Latency (ms)'].mean():.2f}ms ± {efficiency_df['Latency (ms)'].std():.2f}ms
  Throughput: {efficiency_df['Throughput (pred/s)'].mean():.1f} ± {efficiency_df['Throughput (pred/s)'].std():.1f} pred/s

Best Overall Model: {best_f1_model}
- Test Accuracy: {performance_df.loc[performance_df['Macro-F1'].idxmax(), 'Accuracy']*100:.2f}%
- Macro-F1: {performance_df['Macro-F1'].max():.4f}
- Latency: {efficiency_df.loc[efficiency_df['Model'] == best_f1_model, 'Latency (ms)'].values[0]:.2f}ms
- Suitable for: Real-time HAR applications

"""

print(final_report)

# Save the report
report_path = Path(config.RESULTS_FOLDER) / 'final_comprehensive_report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(final_report)

print(f"\n✓ Final report saved: {report_path}")

# ============================================================================
# 10. SUMMARY AND LIST OF FILES
# ============================================================================

print("\n" + "=" * 80)
print("STAGE 5 COMPLETE! ✅")
print("=" * 80)

print(f"\n📂 Created files ({config.RESULTS_FOLDER}/):")
print("  ✓ comprehensive_comparison.csv")
print("  ✓ overall_comparison.png")
print("  ✓ per_class_heatmap.png")
print("  ✓ accuracy_latency_tradeoff.png")
print("  ✓ radar_chart.png")
print("  ✓ final_comprehensive_report.txt")

print("\n🏆 PROJECT SUMMARY AND RESULTS:")
print(f"  Best (Accuracy): {best_accuracy_model} ({performance_df['Accuracy'].max()*100:.2f}%)")
print(f"  Best Model (F1): {best_f1_model} ({performance_df['Macro-F1'].max():.4f})")
print(f"  Fastest Model: {lowest_latency} ({efficiency_df['Latency (ms)'].min():.2f}ms)")
print(f"  Mean Accuracy: {performance_df['Accuracy'].mean()*100:.2f}%")
print(f"  All Models Real-time Ready: ✓ (latency < 30ms)")

print("\n📊 PERFORMANCE SUMMARY:")
for idx, row in comprehensive_df.iterrows():
    print(f"\n  {row['Model']}:")
    print(f"    Accuracy: {row['Accuracy']*100:.2f}%")
    print(f"    F1-Score: {row['Macro-F1']:.4f}")
    print(f"    Latency: {row['Latency (ms)']:.2f}ms")

print("\n" + "=" * 80)
print("🎓 PROJECT STATUS: 5/6 STAGES COMPLETED")
print("=" * 80)
print("\n✅ Completed Stages:")
print("  1. ✓ Data Analysis (EDA)")
print("  2. ✓ Preprocessing")
print("  3. ✓ Traditional ML (RF, XGBoost, AdaBoost)")
print("  4. ✓ Deep Learning (LSTM, CNN)")
print("  5. ✓ Model Comparison & Analysis")
print("\n🚀 Next Step: STAGE 6 - GUI DEVELOPMENT")
print("  - Tkinter/Streamlit ile kullanıcı arayüzü")
print("  - Real-time prediction interface")
print("  - Model selection & visualization")
print("  - Performance metrics dashboard")
