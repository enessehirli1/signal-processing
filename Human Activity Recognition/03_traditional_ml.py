"""
HAR Project - Phase 3: Traditional ML Models
================================================
This script trains and evaluates Random Forest, XGBoost, and AdaBoost models.

To be done:
1. Data loading
2. Random Forest training and tuning
3. XGBoost training and tuning
4. AdaBoost training and tuning
5. Performance evaluation (accuracy, F1, precision, recall)
6. Efficiency analysis (latency, memory, training time)
7. Comparison and visualization
"""

import numpy as np
import pandas as pd
import pickle
import json
import time
import psutil
import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import GridSearchCV
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("HAR PROJECT - PHASE 3: TRADITIONAL ML MODELS")
print("=" * 80)

# ============================================================================
# YAPLANDIRMA
# ============================================================================

class Config:
    """Configuration settings"""
    PROCESSED_FOLDER = "data/processed"
    MODELS_FOLDER = "models"
    RESULTS_FOLDER = "results/traditional_ml"
    RANDOM_STATE = 42
    
config = Config()

# Create folders
Path(config.MODELS_FOLDER).mkdir(parents=True, exist_ok=True)
Path(config.RESULTS_FOLDER).mkdir(parents=True, exist_ok=True)

# ============================================================================
# 1. DATA LOADING
# ============================================================================

print("\n" + "=" * 80)
print("1. DATA LOADING")
print("=" * 80)

# Load NumPy data
X_train = np.load(Path(config.PROCESSED_FOLDER) / 'X_train.npy')
X_val = np.load(Path(config.PROCESSED_FOLDER) / 'X_val.npy')
X_test = np.load(Path(config.PROCESSED_FOLDER) / 'X_test.npy')
y_train = np.load(Path(config.PROCESSED_FOLDER) / 'y_train.npy')
y_val = np.load(Path(config.PROCESSED_FOLDER) / 'y_val.npy')
y_test = np.load(Path(config.PROCESSED_FOLDER) / 'y_test.npy')

# Install Label encoder
with open(Path(config.PROCESSED_FOLDER) / 'label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

# Install Label encoder
with open(Path(config.PROCESSED_FOLDER) / 'feature_names.json', 'r') as f:
    feature_names = json.load(f)

print(f"\n✓ Data loaded:")
print(f"  Training:   {X_train.shape}")
print(f"  Validation: {X_val.shape}")
print(f"  Test:       {X_test.shape}")
print(f"  Features:   {X_train.shape[1]}")
print(f"  Classes:    {len(label_encoder.classes_)}")
print(f"\nCLASSES: {label_encoder.classes_.tolist()}")




# 2. HELPER FUNCTIONS

def get_memory_usage():
    """Returns current memory usage in MB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024  # MB


def evaluate_model(model, X_train, X_val, X_test, y_train, y_val, y_test, 
                   model_name, label_encoder):
    """
    It trains the model and calculates all the metrics.
    """
    print(f"\n{'='*80}")
    print(f"{model_name.upper()}")
    print(f"{'='*80}")
    
    results = {
        'model_name': model_name,
        'performance': {},
        'efficiency': {},
        'predictions': {}
    }
    
    # Memory start
    mem_before = get_memory_usage()
    
    # Training
    print(f"\n🔄 Training {model_name}...")
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    # After memory
    mem_after = get_memory_usage()
    memory_usage = mem_after - mem_before
    
    print(f"✓ Training completed: {training_time:.2f} secodns")
    print(f"✓ Memory usage: {memory_usage:.2f} MB")
    
    # Predictions
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)
    
    # Inference time 
    n_samples = 100
    X_sample = X_test[:n_samples]
    
    start_time = time.time()
    for i in range(n_samples):
        _ = model.predict(X_sample[i:i+1])
    total_time = time.time() - start_time
    
    avg_latency_ms = (total_time / n_samples) * 1000
    throughput = n_samples / total_time
    
    print(f"✓ Mean latency: {avg_latency_ms:.2f} ms")
    print(f"✓ Throughput: {throughput:.2f} predictions/sec")
    
    # Performance metrics
    train_acc = accuracy_score(y_train, y_train_pred)
    val_acc = accuracy_score(y_val, y_val_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    
    test_f1 = f1_score(y_test, y_test_pred, average='macro')
    test_precision = precision_score(y_test, y_test_pred, average='macro')
    test_recall = recall_score(y_test, y_test_pred, average='macro')
    
    # Per-class metrics
    test_f1_per_class = f1_score(y_test, y_test_pred, average=None)
    test_precision_per_class = precision_score(y_test, y_test_pred, average=None)
    test_recall_per_class = recall_score(y_test, y_test_pred, average=None)
    
    print(f"\n📊 Performance Metrics:")
    print(f"  Train Accuracy:  {train_acc*100:.2f}%")
    print(f"  Val Accuracy:    {val_acc*100:.2f}%")
    print(f"  Test Accuracy:   {test_acc*100:.2f}%")
    print(f"  Test Macro-F1:   {test_f1:.4f}")
    print(f"  Test Precision:  {test_precision:.4f}")
    print(f"  Test Recall:     {test_recall:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)
    
    # Classification report
    print(f"\n📋 Classification Report (Test Set):")
    print(classification_report(
        y_test, y_test_pred,
        target_names=label_encoder.classes_,
        digits=4
    ))
    
    # Results dictionary
    results['performance'] = {
        'train_accuracy': float(train_acc),
        'val_accuracy': float(val_acc),
        'test_accuracy': float(test_acc),
        'test_f1_macro': float(test_f1),
        'test_precision_macro': float(test_precision),
        'test_recall_macro': float(test_recall),
        'test_f1_per_class': {
            label_encoder.classes_[i]: float(f1)
            for i, f1 in enumerate(test_f1_per_class)
        },
        'test_precision_per_class': {
            label_encoder.classes_[i]: float(p)
            for i, p in enumerate(test_precision_per_class)
        },
        'test_recall_per_class': {
            label_encoder.classes_[i]: float(r)
            for i, r in enumerate(test_recall_per_class)
        }
    }
    
    results['efficiency'] = {
        'training_time_seconds': float(training_time),
        'memory_usage_mb': float(memory_usage),
        'avg_latency_ms': float(avg_latency_ms),
        'throughput_pred_per_sec': float(throughput)
    }
    
    results['predictions'] = {
        'confusion_matrix': cm.tolist()
    }
    
    return model, results


def plot_confusion_matrix(cm, class_names, model_name, save_path):
    """Confusion matrix visualization"""
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()





# 3. RANDOM FOREST

print("\n" + "=" * 80)
print("RANDOM FOREST MODEL")
print("=" * 80)

# Hyperparameter tuning
print("\n🔍 Hyperparameter tuning is starting...")
rf_param_grid = {
    'n_estimators': [20, 30, 40, 50],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10]
}

rf_base = RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=-1)

print(f"Grid Search parameters:")
for key, values in rf_param_grid.items():
    print(f"  {key}: {values}")

rf_grid_search = GridSearchCV(
    rf_base, rf_param_grid,
    cv=5, scoring='f1_macro', n_jobs=-1, verbose=1
)

rf_grid_search.fit(X_train, y_train)

print(f"\n✓ Best parameters:")
for key, value in rf_grid_search.best_params_.items():
    print(f"  {key}: {value}")
print(f"✓ Best CV F1-score: {rf_grid_search.best_score_:.4f}")

# use the best model
rf_model = rf_grid_search.best_estimator_

# Evaluate
rf_model, rf_results = evaluate_model(
    rf_model, X_train, X_val, X_test, y_train, y_val, y_test,
    'Random Forest', label_encoder
)

# Feature importance
rf_feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\n🔝 Top 10 Most Important Features:")
for idx, row in rf_feature_importance.head(10).iterrows():
    print(f"  {row['feature']:30s}: {row['importance']:.4f}")

# Save model
rf_model_path = Path(config.MODELS_FOLDER) / 'rf_model.pkl'
with open(rf_model_path, 'wb') as f:
    pickle.dump(rf_model, f)
print(f"\n✓ Model saved: {rf_model_path}")

# Save results
rf_results['best_params'] = rf_grid_search.best_params_
rf_results['feature_importance'] = rf_feature_importance.to_dict('records')

rf_results_path = Path(config.MODELS_FOLDER) / 'rf_metrics.json'
with open(rf_results_path, 'w') as f:
    json.dump(rf_results, f, indent=2)
print(f"✓ Metrics saved: {rf_results_path}")

# Plot confusion matrix
plot_confusion_matrix(
    np.array(rf_results['predictions']['confusion_matrix']),
    label_encoder.classes_,
    'Random Forest',
    Path(config.RESULTS_FOLDER) / 'rf_confusion_matrix.png'
)
print(f"✓ Confusion matrix saved")



# 4. XGBOOST

print("\n" + "=" * 80)
print("XGBOOST MODEL")
print("=" * 80)

# Hyperparameter tuning
print("\n🔍 Hyperparameter tuning is starting...")
xgb_param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.3]
}

xgb_base = XGBClassifier(
    random_state=config.RANDOM_STATE,
    eval_metric='mlogloss',
    use_label_encoder=False,
    n_jobs=-1
)

print(f"Grid Search parameters:")
for key, values in xgb_param_grid.items():
    print(f"  {key}: {values}")

xgb_grid_search = GridSearchCV(
    xgb_base, xgb_param_grid,
    cv=5, scoring='f1_macro', n_jobs=-1, verbose=1
)

xgb_grid_search.fit(X_train, y_train)

print(f"\n✓ Best parameters:")
for key, value in xgb_grid_search.best_params_.items():
    print(f"  {key}: {value}")
print(f"✓ Best CV F1-score: {xgb_grid_search.best_score_:.4f}")

# Use the best model
xgb_model = xgb_grid_search.best_estimator_

# Evaluate
xgb_model, xgb_results = evaluate_model(
    xgb_model, X_train, X_val, X_test, y_train, y_val, y_test,
    'XGBoost', label_encoder
)

# Feature importance
xgb_feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\n🔝 Top 10 Key Features:")
for idx, row in xgb_feature_importance.head(10).iterrows():
    print(f"  {row['feature']:30s}: {row['importance']:.4f}")

# Save model
xgb_model_path = Path(config.MODELS_FOLDER) / 'xgboost_model.pkl'
with open(xgb_model_path, 'wb') as f:
    pickle.dump(xgb_model, f)
print(f"\n✓ Model saved: {xgb_model_path}")

# Save results
xgb_results['best_params'] = xgb_grid_search.best_params_
xgb_results['feature_importance'] = xgb_feature_importance.to_dict('records')

xgb_results_path = Path(config.MODELS_FOLDER) / 'xgboost_metrics.json'
with open(xgb_results_path, 'w') as f:
    json.dump(xgb_results, f, indent=2)
print(f"✓ Metrics saved: {xgb_results_path}")

# Plot confusion matrix
plot_confusion_matrix(
    np.array(xgb_results['predictions']['confusion_matrix']),
    label_encoder.classes_,
    'XGBoost',
    Path(config.RESULTS_FOLDER) / 'xgb_confusion_matrix.png'
)
print(f"✓ Confusion matrix saved")



# ============================================================================
# 5. ADABOOST
# ============================================================================

print("\n" + "=" * 80)
print("ADABOOST MODEL")
print("=" * 80)

# Hyperparameter tuning
print("\n🔍 Hyperparameter tuning is starting...")
ada_param_grid = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.5, 1.0, 1.5]
}

ada_base = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=3),
    random_state=config.RANDOM_STATE,
    algorithm='SAMME'
)

print(f"Grid Search parameters:")
for key, values in ada_param_grid.items():
    print(f"  {key}: {values}")

ada_grid_search = GridSearchCV(
    ada_base, ada_param_grid,
    cv=5, scoring='f1_macro', n_jobs=-1, verbose=1
)

ada_grid_search.fit(X_train, y_train)

print(f"\n✓ Best parameters:")
for key, value in ada_grid_search.best_params_.items():
    print(f"  {key}: {value}")
print(f"✓ Best CV F1 score: {ada_grid_search.best_score_:.4f}")

# Use the best model
ada_model = ada_grid_search.best_estimator_

# Evaluate
ada_model, ada_results = evaluate_model(
    ada_model, X_train, X_val, X_test, y_train, y_val, y_test,
    'AdaBoost', label_encoder
)

# Feature importance
ada_feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': ada_model.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\n🔝 Top 10 Key Features:")
for idx, row in ada_feature_importance.head(10).iterrows():
    print(f"  {row['feature']:30s}: {row['importance']:.4f}")

# Save model
ada_model_path = Path(config.MODELS_FOLDER) / 'adaboost_model.pkl'
with open(ada_model_path, 'wb') as f:
    pickle.dump(ada_model, f)
print(f"\n✓ Model saved: {ada_model_path}")

# Save results
ada_results['best_params'] = ada_grid_search.best_params_
ada_results['feature_importance'] = ada_feature_importance.to_dict('records')

ada_results_path = Path(config.MODELS_FOLDER) / 'adaboost_metrics.json'
with open(ada_results_path, 'w') as f:
    json.dump(ada_results, f, indent=2)
print(f"✓ Metrics saved: {ada_results_path}")

# Plot confusion matrix
plot_confusion_matrix(
    np.array(ada_results['predictions']['confusion_matrix']),
    label_encoder.classes_,
    'AdaBoost',
    Path(config.RESULTS_FOLDER) / 'ada_confusion_matrix.png'
)
print(f"✓ Confusion matrix saved")



# 6. KARŞILAŞTIRMA VE GÖRSELLEŞTİRME

print("\n" + "=" * 80)
print("MODEL COMPARISON")
print("=" * 80)

# Comparison table
comparison_data = {
    'Model': ['Random Forest', 'XGBoost', 'AdaBoost'],
    'Test Accuracy': [
        rf_results['performance']['test_accuracy'],
        xgb_results['performance']['test_accuracy'],
        ada_results['performance']['test_accuracy']
    ],
    'Macro-F1': [
        rf_results['performance']['test_f1_macro'],
        xgb_results['performance']['test_f1_macro'],
        ada_results['performance']['test_f1_macro']
    ],
    'Precision': [
        rf_results['performance']['test_precision_macro'],
        xgb_results['performance']['test_precision_macro'],
        ada_results['performance']['test_precision_macro']
    ],
    'Recall': [
        rf_results['performance']['test_recall_macro'],
        xgb_results['performance']['test_recall_macro'],
        ada_results['performance']['test_recall_macro']
    ],
    'Training Time (s)': [
        rf_results['efficiency']['training_time_seconds'],
        xgb_results['efficiency']['training_time_seconds'],
        ada_results['efficiency']['training_time_seconds']
    ],
    'Latency (ms)': [
        rf_results['efficiency']['avg_latency_ms'],
        xgb_results['efficiency']['avg_latency_ms'],
        ada_results['efficiency']['avg_latency_ms']
    ],
    'Memory (MB)': [
        rf_results['efficiency']['memory_usage_mb'],
        xgb_results['efficiency']['memory_usage_mb'],
        ada_results['efficiency']['memory_usage_mb']
    ]
}

comparison_df = pd.DataFrame(comparison_data)

print("\n📊 Performance & Efficiency Comparison:")
print(comparison_df.to_string(index=False))

# Save comparison table
comparison_df.to_csv(
    Path(config.RESULTS_FOLDER) / 'model_comparison.csv',
    index=False
)
print(f"\n✓ Comparison table saved")

# Visualizations
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Accuracy comparison
ax1 = axes[0, 0]
models = comparison_df['Model']
accuracy = comparison_df['Test Accuracy'] * 100
bars1 = ax1.bar(models, accuracy, color=['#2ecc71', '#3498db', '#e74c3c'], alpha=0.7)
ax1.set_ylabel('Accuracy (%)', fontsize=12)
ax1.set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
ax1.set_ylim([0, 100])
ax1.grid(axis='y', alpha=0.3)
for bar, acc in zip(bars1, accuracy):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold')

# 2. F1, Precision, Recall comparison
ax2 = axes[0, 1]
x = np.arange(len(models))
width = 0.25
ax2.bar(x - width, comparison_df['Macro-F1'], width, label='F1-Score', alpha=0.8)
ax2.bar(x, comparison_df['Precision'], width, label='Precision', alpha=0.8)
ax2.bar(x + width, comparison_df['Recall'], width, label='Recall', alpha=0.8)
ax2.set_ylabel('Score', fontsize=12)
ax2.set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(models)
ax2.legend()
ax2.set_ylim([0, 1.1])
ax2.grid(axis='y', alpha=0.3)

# 3. Training time comparison
ax3 = axes[1, 0]
bars3 = ax3.bar(models, comparison_df['Training Time (s)'],
                color=['#2ecc71', '#3498db', '#e74c3c'], alpha=0.7)
ax3.set_ylabel('Time (seconds)', fontsize=12)
ax3.set_title('Training Time Comparison', fontsize=14, fontweight='bold')
ax3.grid(axis='y', alpha=0.3)
for bar, time in zip(bars3, comparison_df['Training Time (s)']):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{time:.2f}s', ha='center', va='bottom', fontweight='bold')

# 4. Latency comparison
ax4 = axes[1, 1]
bars4 = ax4.bar(models, comparison_df['Latency (ms)'],
                color=['#2ecc71', '#3498db', '#e74c3c'], alpha=0.7)
ax4.set_ylabel('Latency (ms)', fontsize=12)
ax4.set_title('Inference Latency Comparison', fontsize=14, fontweight='bold')
ax4.grid(axis='y', alpha=0.3)
for bar, lat in zip(bars4, comparison_df['Latency (ms)']):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f'{lat:.2f}ms', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig(Path(config.RESULTS_FOLDER) / 'model_comparison.png',
            dpi=300, bbox_inches='tight')
print(f"✓ Comparison graphs were recorded.")
plt.close()

# Feature importance comparison
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

for idx, (model_name, importance_df) in enumerate([
    ('Random Forest', rf_feature_importance),
    ('XGBoost', xgb_feature_importance),
    ('AdaBoost', ada_feature_importance)
]):
    ax = axes[idx]
    top10 = importance_df.head(10)
    ax.barh(range(10), top10['importance'].values, alpha=0.7)
    ax.set_yticks(range(10))
    ax.set_yticklabels(top10['feature'].values, fontsize=9)
    ax.set_xlabel('Importance', fontsize=11)
    ax.set_title(f'{model_name}\nTop 10 Features', fontsize=12, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(Path(config.RESULTS_FOLDER) / 'feature_importance_comparison.png',
            dpi=300, bbox_inches='tight')
print(f"✓ Feature importance charts saved")
plt.close()




#7. SUMMARY REPORT

print("\n" + "=" * 80)
print("CREATING SUMMARY REPORT")
print("=" * 80)

report = f"""
HAR PROJECT - TRADITIONAL ML MODELS REPORT
{'='*80}

1. MODEL PERFORMANCE (TEST SET)

{'Model':<20} {'Accuracy':>12} {'Macro-F1':>12} {'Precision':>12} {'Recall':>12}
{'-'*80}
{'Random Forest':<20} {rf_results['performance']['test_accuracy']:>11.2%} {rf_results['performance']['test_f1_macro']:>12.4f} {rf_results['performance']['test_precision_macro']:>12.4f} {rf_results['performance']['test_recall_macro']:>12.4f}
{'XGBoost':<20} {xgb_results['performance']['test_accuracy']:>11.2%} {xgb_results['performance']['test_f1_macro']:>12.4f} {xgb_results['performance']['test_precision_macro']:>12.4f} {xgb_results['performance']['test_recall_macro']:>12.4f}
{'AdaBoost':<20} {ada_results['performance']['test_accuracy']:>11.2%} {ada_results['performance']['test_f1_macro']:>12.4f} {ada_results['performance']['test_precision_macro']:>12.4f} {ada_results['performance']['test_recall_macro']:>12.4f}

2. EFFICIENCY METRICS

{'Model':<20} {'Train Time':>12} {'Latency':>12} {'Throughput':>15} {'Memory':>12}
{'-'*80}
{'Random Forest':<20} {rf_results['efficiency']['training_time_seconds']:>11.2f}s {rf_results['efficiency']['avg_latency_ms']:>11.2f}ms {rf_results['efficiency']['throughput_pred_per_sec']:>14.1f}/s {rf_results['efficiency']['memory_usage_mb']:>11.2f}MB
{'XGBoost':<20} {xgb_results['efficiency']['training_time_seconds']:>11.2f}s {xgb_results['efficiency']['avg_latency_ms']:>11.2f}ms {xgb_results['efficiency']['throughput_pred_per_sec']:>14.1f}/s {xgb_results['efficiency']['memory_usage_mb']:>11.2f}MB
{'AdaBoost':<20} {ada_results['efficiency']['training_time_seconds']:>11.2f}s {ada_results['efficiency']['avg_latency_ms']:>11.2f}ms {ada_results['efficiency']['throughput_pred_per_sec']:>14.1f}/s {ada_results['efficiency']['memory_usage_mb']:>11.2f}MB

3. BEST HYPERPARAMETERS

Random Forest:
{json.dumps(rf_results['best_params'], indent=2)}

XGBoost:
{json.dumps(xgb_results['best_params'], indent=2)}

AdaBoost:
{json.dumps(ada_results['best_params'], indent=2)}

4. CLASS-BASED PERFORMANCE (F1-SCORE)

Random Forest:
{json.dumps(rf_results['performance']['test_f1_per_class'], indent=2)}

XGBoost:
{json.dumps(xgb_results['performance']['test_f1_per_class'], indent=2)}

AdaBoost:
{json.dumps(ada_results['performance']['test_f1_per_class'], indent=2)}

5. GENERAL ASSESSMENT

En Yüksek Accuracy: {max(comparison_df['Test Accuracy'])*100:.2f}% ({comparison_df.loc[comparison_df['Test Accuracy'].idxmax(), 'Model']})
En Yüksek F1-Score: {max(comparison_df['Macro-F1']):.4f} ({comparison_df.loc[comparison_df['Macro-F1'].idxmax(), 'Model']})
En Hızlı Training: {min(comparison_df['Training Time (s)']):.2f}s ({comparison_df.loc[comparison_df['Training Time (s)'].idxmin(), 'Model']})
En Düşük Latency: {min(comparison_df['Latency (ms)']):.2f}ms ({comparison_df.loc[comparison_df['Latency (ms)'].idxmin(), 'Model']})

6. RECOMMENDATIONS

    - All models demonstrated high performance.
    - For real-time applications: The model with the lowest latency should be preferred.
    - If accuracy is a priority: The model with the highest accuracy should be used.
    - For resource-constrained environments: The model using the least memory should be selected.

7. NEXT STEP: STAGE 4 - DEEP LEARNING MODELS
    - LSTM (Long Short-Term Memory)
    - CNN (1D Convolutional Neural Network)

{'='*80}
Tarih: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

print(report)

# Save report
report_path = Path(config.RESULTS_FOLDER) / 'traditional_ml_report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(report)
print(f"\n✓ Report Saved: {report_path}")



# 8. ÖZET

print("\n" + "=" * 80)
print("STAGE 3 COMPLETED! ✅")
print("=" * 80)

print(f"\n📂 Created files:")
print(f"\nModels (models/):")
print(f"  ✓ rf_model.pkl")
print(f"  ✓ xgboost_model.pkl")
print(f"  ✓ adaboost_model.pkl")
print(f"  ✓ rf_metrics.json")
print(f"  ✓ xgboost_metrics.json")
print(f"  ✓ adaboost_metrics.json")

print(f"\nResults (results/traditional_ml/):")
print(f"  ✓ rf_confusion_matrix.png")
print(f"  ✓ xgb_confusion_matrix.png")
print(f"  ✓ ada_confusion_matrix.png")
print(f"  ✓ model_comparison.csv")
print(f"  ✓ model_comparison.png")
print(f"  ✓ feature_importance_comparison.png")
print(f"  ✓ traditional_ml_report.txt")

print("\n🏆 Best Model Summary:")
best_model = comparison_df.loc[comparison_df['Test Accuracy'].idxmax(), 'Model']
best_acc = comparison_df.loc[comparison_df['Test Accuracy'].idxmax(), 'Test Accuracy']
best_f1 = comparison_df.loc[comparison_df['Test Accuracy'].idxmax(), 'Macro-F1']
best_latency = comparison_df.loc[comparison_df['Test Accuracy'].idxmax(), 'Latency (ms)']

print(f"  Model: {best_model}")
print(f"  Accuracy: {best_acc*100:.2f}%")
print(f"  Macro-F1: {best_f1:.4f}")
print(f"  Latency: {best_latency:.2f}ms")

print("\n🚀 Next step: STEP 4 - DEEP LEARNING MODELS")
print("   (LSTM ve CNN)")
print("\n" + "=" * 80)