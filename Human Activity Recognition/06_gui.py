"""
HAR Project - Phase 6: GUI Application (PyQt5) - IMPROVED VERSION
=========================================================================
This script provides a user-friendly GUI for the HAR project.
It supports improved LSTM and CNN model structures.

Features:
1. Model selection (RF, XGBoost, AdaBoost, Improved LSTM, Improved CNN)
2. CSV file upload
3. Batch prediction
4. Results dashboard (metrics, confusion matrix)
5. Sample predictions table
6. Export functionality
"""

import sys
import os
import numpy as np
import pandas as pd
import pickle
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import seaborn as sns

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QComboBox, QFileDialog, QTextEdit,
    QTableWidget, QTableWidgetItem, QGroupBox, QProgressBar,
    QMessageBox, QTabWidget, QSplitter, QScrollArea
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor

import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report
)

import warnings
warnings.filterwarnings('ignore')


# ======================== LSTM MODEL ========================

class Attention(nn.Module):
    """Self-Attention mechanism for sequence data"""
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )
    
    def forward(self, lstm_output):
        # lstm_output: (batch, seq_len, hidden_size)
        attention_weights = self.attention(lstm_output)  # (batch, seq_len, 1)
        attention_weights = torch.softmax(attention_weights, dim=1)
        
        # Weighted sum
        context = torch.sum(lstm_output * attention_weights, dim=1)  # (batch, hidden_size)
        return context, attention_weights


class ImprovedLSTMModel(nn.Module):
    """
    Enhanced LSTM model:
        - Bidirectional LSTM
        - Multi-layer LSTM
        - Self-Attention mechanism
        - Residual connections
        - Layer normalization
        - Wider fully connected layers
    """
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout=0.4):
        super(ImprovedLSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Input projection layer
        self.input_projection = nn.Sequential(
            nn.Linear(input_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout / 2)
        )
        
        # Bidirectional LSTM layers
        self.lstm1 = nn.LSTM(
            hidden_size // 2, 
            hidden_size, 
            num_layers=1, 
            batch_first=True,
            bidirectional=True,
            dropout=0
        )
        self.ln1 = nn.LayerNorm(hidden_size * 2)
        
        self.lstm2 = nn.LSTM(
            hidden_size * 2, 
            hidden_size, 
            num_layers=1, 
            batch_first=True,
            bidirectional=True,
            dropout=0
        )
        self.ln2 = nn.LayerNorm(hidden_size * 2)
        
        self.lstm3 = nn.LSTM(
            hidden_size * 2, 
            hidden_size, 
            num_layers=1, 
            batch_first=True,
            bidirectional=True,
            dropout=0
        )
        self.ln3 = nn.LayerNorm(hidden_size * 2)
        
        # Attention mechanism
        self.attention = Attention(hidden_size * 2)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected layers - daha geniş
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size * 2),
            nn.LayerNorm(hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            
            nn.Linear(hidden_size // 2, num_classes)
        )
    
    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        
        # Input projection
        x = self.input_projection(x)
        
        # LSTM layers with residual connections
        lstm_out1, _ = self.lstm1(x)
        lstm_out1 = self.ln1(lstm_out1)
        lstm_out1 = self.dropout(lstm_out1)
        
        lstm_out2, _ = self.lstm2(lstm_out1)
        lstm_out2 = self.ln2(lstm_out2)
        lstm_out2 = lstm_out2 + lstm_out1  # Residual connection
        lstm_out2 = self.dropout(lstm_out2)
        
        lstm_out3, _ = self.lstm3(lstm_out2)
        lstm_out3 = self.ln3(lstm_out3)
        lstm_out3 = lstm_out3 + lstm_out2  # Residual connection
        
        # Attention
        context, _ = self.attention(lstm_out3)
        
        # Fully connected
        out = self.fc(context)
        
        return out


# ======================== IMPROVED CNN MODEL ========================

class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block for channel attention"""
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # x: (batch, channels, seq_len)
        batch, channels, _ = x.size()
        y = self.squeeze(x).view(batch, channels)
        y = self.excitation(y).view(batch, channels, 1)
        return x * y.expand_as(x)


class ResidualBlock1D(nn.Module):
    """1D Residual Block with SE attention"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, downsample=None):
        super(ResidualBlock1D, self).__init__()
        
        padding = kernel_size // 2
        
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, 1, padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.se = SEBlock(out_channels)
        self.downsample = downsample
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out = self.se(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


class ImprovedCNNModel(nn.Module):
    """
    Improved CNN model:
    - Residual blocks (ResNet-style)
    - Squeeze-and-Excitation attention
    - Multi-scale convolutions
    - Global Average Pooling
    - Deeper architecture
    """
    def __init__(self, input_size, num_classes, dropout=0.4):
        super(ImprovedCNNModel, self).__init__()
        
        # Initial convolution
        self.conv_init = nn.Sequential(
            nn.Conv1d(input_size, 64, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2)
        )
        
        # Residual blocks - gradually increasing channels
        # Block 1: 64 -> 64
        self.layer1 = self._make_layer(64, 64, num_blocks=2)
        
        # Block 2: 64 -> 128
        self.layer2 = self._make_layer(64, 128, num_blocks=2, stride=2)
        
        # Block 3: 128 -> 256
        self.layer3 = self._make_layer(128, 256, num_blocks=2, stride=2)
        
        # Block 4: 256 -> 512
        self.layer4 = self._make_layer(256, 512, num_blocks=2, stride=2)
        
        # Multi-scale feature extraction
        self.multi_scale = nn.ModuleList([
            nn.Conv1d(512, 128, kernel_size=1),
            nn.Conv1d(512, 128, kernel_size=3, padding=1),
            nn.Conv1d(512, 128, kernel_size=5, padding=2),
        ])
        self.multi_scale_bn = nn.BatchNorm1d(384)
        
        # Global Average Pooling
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        
        # Fully connected layers
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(384, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            
            nn.Linear(128, num_classes)
        )
    
    def _make_layer(self, in_channels, out_channels, num_blocks, stride=1):
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        
        layers = []
        layers.append(ResidualBlock1D(in_channels, out_channels, stride=stride, downsample=downsample))
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock1D(out_channels, out_channels))
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        # Transpose to (batch, input_size, seq_len) for Conv1d
        x = x.transpose(1, 2)
        
        # Initial convolution
        x = self.conv_init(x)
        
        # Residual blocks
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Multi-scale feature extraction
        multi_scale_features = [conv(x) for conv in self.multi_scale]
        x = torch.cat(multi_scale_features, dim=1)
        x = self.multi_scale_bn(x)
        x = torch.relu(x)
        
        # Global Average Pooling
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        
        # Fully connected
        x = self.fc(x)
        
        return x


# Alias for backward compatibility
LSTMModel = ImprovedLSTMModel
CNNModel = ImprovedCNNModel


# ============================================================================
# PREDICTION WORKER THREAD
# ============================================================================

class PredictionWorker(QThread):
    """Worker thread for non-blocking predictions"""
    finished = pyqtSignal(dict)
    progress = pyqtSignal(int)
    error = pyqtSignal(str)
    
    def __init__(self, model, model_type, X_test, y_test, label_encoder, scaler=None):
        super().__init__()
        self.model = model
        self.model_type = model_type
        self.X_test = X_test
        self.y_test = y_test
        self.label_encoder = label_encoder
        self.scaler = scaler
    
    def run(self):
        try:
            self.progress.emit(20)
            
            # Make predictions
            if self.model_type in ['LSTM', 'CNN']:
                # Deep learning models
                self.model.eval()
                X_tensor = torch.FloatTensor(self.X_test)
                
                with torch.no_grad():
                    outputs = self.model(X_tensor)
                    _, y_pred = torch.max(outputs.data, 1)
                    y_pred = y_pred.numpy()
                
                # Get confidence scores
                probabilities = torch.softmax(outputs, dim=1).numpy()
                confidence = np.max(probabilities, axis=1)
            else:
                # Traditional ML models
                y_pred = self.model.predict(self.X_test)
                
                # Get confidence scores (probability)
                if hasattr(self.model, 'predict_proba'):
                    probabilities = self.model.predict_proba(self.X_test)
                    confidence = np.max(probabilities, axis=1)
                else:
                    confidence = np.ones(len(y_pred))
            
            self.progress.emit(60)
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred, average='macro')
            precision = precision_score(self.y_test, y_pred, average='macro')
            recall = recall_score(self.y_test, y_pred, average='macro')
            
            # Confusion matrix
            cm = confusion_matrix(self.y_test, y_pred)
            
            # Per-class metrics
            f1_per_class = f1_score(self.y_test, y_pred, average=None)
            
            self.progress.emit(90)
            
            # Prepare results
            results = {
                'y_pred': y_pred,
                'confidence': confidence,
                'accuracy': accuracy,
                'f1': f1,
                'precision': precision,
                'recall': recall,
                'confusion_matrix': cm,
                'f1_per_class': f1_per_class,
                'classification_report': classification_report(
                    self.y_test, y_pred,
                    target_names=self.label_encoder.classes_,
                    digits=4
                )
            }
            
            self.progress.emit(100)
            self.finished.emit(results)
            
        except Exception as e:
            self.error.emit(str(e))


# ============================================================================
# MATPLOTLIB CANVAS FOR CONFUSION MATRIX
# ============================================================================

class ConfusionMatrixCanvas(FigureCanvas):
    """Canvas for displaying confusion matrix"""
    def __init__(self, parent=None):
        self.fig = Figure(figsize=(6, 5), dpi=100)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
    
    def plot_confusion_matrix(self, cm, class_names):
        """Plot confusion matrix heatmap"""
        # Clear the entire figure to remove old colorbars
        self.fig.clear()
        # Recreate axes
        self.axes = self.fig.add_subplot(111)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names,
                   yticklabels=class_names,
                   ax=self.axes,
                   cbar_kws={'label': 'Count'})
        self.axes.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
        self.axes.set_ylabel('True Label', fontsize=10)
        self.axes.set_xlabel('Predicted Label', fontsize=10)
        plt.setp(self.axes.get_xticklabels(), rotation=45, ha='right', fontsize=8)
        plt.setp(self.axes.get_yticklabels(), rotation=0, fontsize=8)
        self.fig.tight_layout()
        self.draw()


# ============================================================================
# MAIN GUI APPLICATION
# ============================================================================

class HARApp(QMainWindow):
    """Main HAR GUI Application"""
    
    def __init__(self):
        super().__init__()
        
        # Paths
        self.models_folder = Path("models")
        self.processed_folder = Path("data/processed")
        
        # Data
        self.loaded_file = None
        self.X_test = None
        self.y_test = None
        self.current_model = None
        self.current_model_name = None
        self.current_model_type = None
        self.label_encoder = None
        self.scaler = None
        self.results = None
        
        # Single prediction data
        self.single_raw_data = None
        self.single_file_path = None
        
        # Load label encoder and scaler
        self.load_encoders()
        
        # Initialize UI
        self.init_ui()
        
        # Load model info
        self.load_model_info()
    
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("HAR - Human Activity Recognition System (Improved DL)")
        self.setGeometry(100, 100, 1400, 900)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout()
        central_widget.setLayout(main_layout)
        
        # Title
        title = QLabel("Human Activity Recognition System")
        title.setFont(QFont('Arial', 18, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: #2c3e50; padding: 10px;")
        main_layout.addWidget(title)
        
        # Subtitle showing improved models
        subtitle = QLabel("🚀 Improved Deep Learning Models: Bidirectional LSTM + Attention | ResNet-style CNN + SE Blocks")
        subtitle.setFont(QFont('Arial', 10))
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet("color: #27ae60; padding: 5px;")
        main_layout.addWidget(subtitle)
        
        # Control panel
        control_panel = self.create_control_panel()
        main_layout.addWidget(control_panel)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)
        
        # Tab widget for results
        self.tabs = QTabWidget()
        
        # Tab 1: Results Dashboard
        self.results_tab = self.create_results_tab()
        self.tabs.addTab(self.results_tab, "📊 Results Dashboard")
        
        # Tab 2: Predictions Table
        self.predictions_tab = self.create_predictions_tab()
        self.tabs.addTab(self.predictions_tab, "📋 Sample Predictions")
        
        # Tab 3: Classification Report
        self.report_tab = self.create_report_tab()
        self.tabs.addTab(self.report_tab, "📄 Detailed Report")
        
        # Tab 4: Single Activity Prediction (NEW!)
        self.single_prediction_tab = self.create_single_prediction_tab()
        self.tabs.addTab(self.single_prediction_tab, "🔮 Single Activity Prediction")
        
        # Disable first 3 tabs initially (will be enabled after batch prediction)
        # Keep tab 4 (Single Activity Prediction) always enabled
        self.tabs.setTabEnabled(0, False)  # Results Dashboard
        self.tabs.setTabEnabled(1, False)  # Sample Predictions
        self.tabs.setTabEnabled(2, False)  # Detailed Report
        # Tab 3 (index 3) is Single Activity - always enabled
        
        # Set default tab to Single Activity Prediction
        self.tabs.setCurrentIndex(3)
        
        main_layout.addWidget(self.tabs)
        
        # Status bar
        self.statusBar().showMessage("Ready - Using Improved Deep Learning Models")
    
    def create_control_panel(self):
        """Create control panel with model selection and file upload"""
        group = QGroupBox("Control Panel")
        layout = QHBoxLayout()
        
        # Model selection
        model_layout = QVBoxLayout()
        model_label = QLabel("Select Model:")
        model_label.setFont(QFont('Arial', 10, QFont.Bold))
        self.model_combo = QComboBox()
        self.model_combo.addItems([
            "Random Forest",
            "XGBoost",
            "AdaBoost",
            "LSTM (Improved)",
            "CNN (Improved)"
        ])
        self.model_combo.currentTextChanged.connect(self.on_model_changed)
        model_layout.addWidget(model_label)
        model_layout.addWidget(self.model_combo)
        
        # Model info
        self.model_info_label = QLabel()
        self.model_info_label.setWordWrap(True)
        self.model_info_label.setStyleSheet("""
            QLabel {
                background-color: #ecf0f1;
                padding: 10px;
                border-radius: 5px;
                font-size: 9pt;
            }
        """)
        model_layout.addWidget(self.model_info_label)
        
        layout.addLayout(model_layout)
        
        # File upload
        file_layout = QVBoxLayout()
        file_label = QLabel("Load Test Data:")
        file_label.setFont(QFont('Arial', 10, QFont.Bold))
        self.load_btn = QPushButton("📂 Load CSV File")
        self.load_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                padding: 10px;
                border-radius: 5px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
        """)
        self.load_btn.clicked.connect(self.load_file)
        
        self.file_info_label = QLabel("No file loaded")
        self.file_info_label.setWordWrap(True)
        self.file_info_label.setStyleSheet("""
            QLabel {
                background-color: #ecf0f1;
                padding: 10px;
                border-radius: 5px;
                font-size: 9pt;
            }
        """)
        
        file_layout.addWidget(file_label)
        file_layout.addWidget(self.load_btn)
        file_layout.addWidget(self.file_info_label)
        
        layout.addLayout(file_layout)
        
        # Predict button
        predict_layout = QVBoxLayout()
        predict_layout.addStretch()
        self.predict_btn = QPushButton("🚀 PREDICT")
        self.predict_btn.setEnabled(False)
        self.predict_btn.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                padding: 20px;
                border-radius: 5px;
                font-weight: bold;
                font-size: 14pt;
            }
            QPushButton:hover {
                background-color: #229954;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        self.predict_btn.clicked.connect(self.run_prediction)
        predict_layout.addWidget(self.predict_btn)
        predict_layout.addStretch()
        
        layout.addLayout(predict_layout)
        
        group.setLayout(layout)
        return group
    
    def create_results_tab(self):
        """Create results dashboard tab"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        # Metrics display
        metrics_group = QGroupBox("Performance Metrics")
        metrics_layout = QHBoxLayout()
        
        self.accuracy_label = QLabel("Accuracy: -")
        self.f1_label = QLabel("Macro-F1: -")
        self.precision_label = QLabel("Precision: -")
        self.recall_label = QLabel("Recall: -")
        
        for label in [self.accuracy_label, self.f1_label, self.precision_label, self.recall_label]:
            label.setFont(QFont('Arial', 11, QFont.Bold))
            label.setStyleSheet("""
                QLabel {
                    background-color: #3498db;
                    color: white;
                    padding: 15px;
                    border-radius: 5px;
                }
            """)
            metrics_layout.addWidget(label)
        
        metrics_group.setLayout(metrics_layout)
        layout.addWidget(metrics_group)
        
        # Confusion matrix and per-class performance
        bottom_layout = QHBoxLayout()
        
        # Confusion matrix
        cm_group = QGroupBox("Confusion Matrix")
        cm_layout = QVBoxLayout()
        self.cm_canvas = ConfusionMatrixCanvas()
        cm_layout.addWidget(self.cm_canvas)
        cm_group.setLayout(cm_layout)
        bottom_layout.addWidget(cm_group)
        
        # Per-class performance
        perclass_group = QGroupBox("Per-Class F1 Scores")
        perclass_layout = QVBoxLayout()
        self.perclass_table = QTableWidget()
        self.perclass_table.setColumnCount(2)
        self.perclass_table.setHorizontalHeaderLabels(["Activity", "F1-Score"])
        self.perclass_table.horizontalHeader().setStretchLastSection(True)
        perclass_layout.addWidget(self.perclass_table)
        perclass_group.setLayout(perclass_layout)
        bottom_layout.addWidget(perclass_group)
        
        layout.addLayout(bottom_layout)
        
        widget.setLayout(layout)
        return widget
    
    def create_predictions_tab(self):
        """Create sample predictions tab"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        label = QLabel("Sample Predictions (First 20)")
        label.setFont(QFont('Arial', 12, QFont.Bold))
        layout.addWidget(label)
        
        self.predictions_table = QTableWidget()
        self.predictions_table.setColumnCount(4)
        self.predictions_table.setHorizontalHeaderLabels(
            ["Index", "Actual", "Predicted", "Confidence"]
        )
        self.predictions_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.predictions_table)
        
        widget.setLayout(layout)
        return widget
    
    def create_report_tab(self):
        """Create classification report tab"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        label = QLabel("Classification Report")
        label.setFont(QFont('Arial', 12, QFont.Bold))
        layout.addWidget(label)
        
        self.report_text = QTextEdit()
        self.report_text.setReadOnly(True)
        self.report_text.setFont(QFont('Courier', 9))
        layout.addWidget(self.report_text)
        
        # Export button
        export_btn = QPushButton("💾 Export Report")
        export_btn.clicked.connect(self.export_report)
        export_btn.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
                padding: 10px;
                border-radius: 5px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
        """)
        layout.addWidget(export_btn)
        
        widget.setLayout(layout)
        return widget
    
    def create_single_prediction_tab(self):
        """Create single activity prediction tab (NEW!)"""
        widget = QWidget()
        main_layout = QVBoxLayout()
        
        # Instructions
        instructions = QLabel(
            "📋 <b>Load a raw CSV file</b> containing sensor data for a single activity.\n"
            "The system will automatically preprocess it and predict the activity type.\n"
            "🚀 <b>Now using Improved Deep Learning Models!</b>"
        )
        instructions.setWordWrap(True)
        instructions.setStyleSheet("""
            QLabel {
                background-color: #fff3cd;
                padding: 15px;
                border-radius: 5px;
                border-left: 5px solid #ffc107;
            }
        """)
        main_layout.addWidget(instructions)
        
        # Control panel
        control_layout = QHBoxLayout()
        
        # Model selection for single prediction
        model_group = QGroupBox("Select Model")
        model_layout = QVBoxLayout()
        self.single_model_combo = QComboBox()
        self.single_model_combo.addItems([
            "Random Forest",
            "XGBoost",
            "AdaBoost",
            "LSTM (Improved)",
            "CNN (Improved)"
        ])
        model_layout.addWidget(self.single_model_combo)
        model_group.setLayout(model_layout)
        control_layout.addWidget(model_group)
        
        # File upload
        file_group = QGroupBox("Load Raw CSV")
        file_layout = QVBoxLayout()
        self.single_load_btn = QPushButton("📂 Load Activity CSV")
        self.single_load_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                padding: 15px;
                border-radius: 5px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
        """)
        self.single_load_btn.clicked.connect(self.load_single_activity)
        
        self.single_file_label = QLabel("No file loaded")
        self.single_file_label.setWordWrap(True)
        self.single_file_label.setStyleSheet("padding: 10px;")
        
        file_layout.addWidget(self.single_load_btn)
        file_layout.addWidget(self.single_file_label)
        file_group.setLayout(file_layout)
        control_layout.addWidget(file_group)
        
        # Predict button
        predict_group = QGroupBox("Run Prediction")
        predict_layout = QVBoxLayout()
        self.single_predict_btn = QPushButton("🚀 PREDICT ACTIVITY")
        self.single_predict_btn.setEnabled(False)
        self.single_predict_btn.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                padding: 20px;
                border-radius: 5px;
                font-weight: bold;
                font-size: 12pt;
            }
            QPushButton:hover {
                background-color: #229954;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        self.single_predict_btn.clicked.connect(self.predict_single_activity)
        predict_layout.addWidget(self.single_predict_btn)
        predict_group.setLayout(predict_layout)
        control_layout.addWidget(predict_group)
        
        main_layout.addLayout(control_layout)
        
        # Results display with scroll area
        results_group = QGroupBox("Prediction Results")
        results_layout = QVBoxLayout()
        
        # Create scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("""
            QScrollArea {
                border: none;
            }
        """)
        
        # Content widget for scroll area
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout()
        
        # Result label
        self.single_result_label = QLabel("No prediction yet")
        self.single_result_label.setFont(QFont('Arial', 16, QFont.Bold))
        self.single_result_label.setAlignment(Qt.AlignCenter)
        self.single_result_label.setWordWrap(True)
        self.single_result_label.setStyleSheet("""
            QLabel {
                background-color: #ecf0f1;
                padding: 30px;
                border-radius: 10px;
                min-height: 100px;
            }
        """)
        scroll_layout.addWidget(self.single_result_label)
        
        # Confidence distribution
        confidence_label = QLabel("Confidence Distribution:")
        confidence_label.setFont(QFont('Arial', 11, QFont.Bold))
        scroll_layout.addWidget(confidence_label)
        
        self.confidence_table = QTableWidget()
        self.confidence_table.setColumnCount(2)
        self.confidence_table.setHorizontalHeaderLabels(["Activity", "Confidence"])
        self.confidence_table.horizontalHeader().setStretchLastSection(True)
        self.confidence_table.setMinimumHeight(200)
        scroll_layout.addWidget(self.confidence_table)
        
        # Set scroll content
        scroll_content.setLayout(scroll_layout)
        scroll.setWidget(scroll_content)
        
        results_layout.addWidget(scroll)
        results_group.setLayout(results_layout)
        main_layout.addWidget(results_group)
        
        widget.setLayout(main_layout)
        return widget
    
    def load_encoders(self):
        """Load label encoder and scaler"""
        try:
            with open(self.processed_folder / 'label_encoder.pkl', 'rb') as f:
                self.label_encoder = pickle.load(f)
            
            with open(self.processed_folder / 'scaler.pkl', 'rb') as f:
                self.scaler = pickle.load(f)
            
            print("✓ Label encoder and scaler loaded")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load encoders:\n{str(e)}")
            sys.exit(1)
    
    def load_model_info(self):
        """Load model information from metrics files"""
        self.model_metrics = {}
        
        model_files = {
            "Random Forest": "rf_metrics.json",
            "XGBoost": "xgboost_metrics.json",
            "AdaBoost": "adaboost_metrics.json",
            "LSTM (Improved)": "lstm_metrics.json",
            "CNN (Improved)": "cnn_metrics.json"
        }
        
        for model_name, file_name in model_files.items():
            try:
                with open(self.models_folder / file_name, 'r') as f:
                    self.model_metrics[model_name] = json.load(f)
            except:
                self.model_metrics[model_name] = None
        
        # Update initial model info
        self.on_model_changed(self.model_combo.currentText())
    
    def on_model_changed(self, model_name):
        """Handle model selection change"""
        if model_name in self.model_metrics and self.model_metrics[model_name]:
            metrics = self.model_metrics[model_name]
            
            if "LSTM" in model_name or "CNN" in model_name:
                acc = metrics.get('accuracy', 0) * 100
                f1 = metrics.get('f1_macro', 0)
                lat = metrics.get('latency_ms', 0)
                train_time = metrics.get('training_time', 0)
                
                # Additional info for improved models
                model_type = "Bidirectional LSTM + Attention" if "LSTM" in model_name else "ResNet-style + SE Blocks"
                info_text = f"""
<b>Model:</b> {model_name}<br>
<b>Architecture:</b> {model_type}<br>
<b>Test Accuracy:</b> {acc:.2f}%<br>
<b>Macro-F1:</b> {f1:.4f}<br>
<b>Latency:</b> {lat:.2f}ms<br>
<b>Training Time:</b> {train_time:.2f}s
                """
            else:
                acc = metrics['performance'].get('test_accuracy', 0) * 100
                f1 = metrics['performance'].get('test_f1_macro', 0)
                lat = metrics['efficiency'].get('avg_latency_ms', 0)
                train_time = metrics['efficiency'].get('training_time_seconds', 0)
                
                info_text = f"""
<b>Model:</b> {model_name}<br>
<b>Test Accuracy:</b> {acc:.2f}%<br>
<b>Macro-F1:</b> {f1:.4f}<br>
<b>Latency:</b> {lat:.2f}ms<br>
<b>Training Time:</b> {train_time:.2f}s
                """
            
            self.model_info_label.setText(info_text)
        else:
            self.model_info_label.setText(f"<b>Model:</b> {model_name}<br>No metrics available")
    
    def load_file(self):
        """Load CSV test file"""
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Open CSV File", str(self.processed_folder),
            "CSV Files (*.csv);;NumPy Files (*.npy)"
        )
        
        if file_name:
            try:
                self.statusBar().showMessage("Loading file...")
                
                if file_name.endswith('.csv'):
                    df = pd.read_csv(file_name)
                    
                    # Check if it has label column
                    if 'label' in df.columns:
                        y = df['label'].values
                        self.y_test = self.label_encoder.transform(y)
                        X = df.drop('label', axis=1).values
                    else:
                        QMessageBox.warning(self, "Warning", 
                                          "CSV file doesn't have 'label' column.\n"
                                          "Please use processed test data.")
                        return
                    
                    # Determine if it's feature data or sequence data
                    if X.shape[1] == 54:
                        # Traditional ML format
                        self.X_test = X
                        self.current_model_type = 'features'
                    else:
                        QMessageBox.warning(self, "Warning", 
                                          "Unexpected data format. Use processed test data.")
                        return
                    
                elif file_name.endswith('.npy'):
                    # Load numpy file
                    X = np.load(file_name)
                    
                    # Try to load corresponding labels
                    y_file = file_name.replace('X_', 'y_')
                    if Path(y_file).exists():
                        self.y_test = np.load(y_file)
                    else:
                        QMessageBox.warning(self, "Warning", 
                                          "Could not find corresponding label file.")
                        return
                    
                    if len(X.shape) == 2:
                        # Traditional ML format
                        self.X_test = X
                        self.current_model_type = 'features'
                    elif len(X.shape) == 3:
                        # Deep Learning format
                        self.X_test = X
                        self.current_model_type = 'sequences'
                    else:
                        QMessageBox.warning(self, "Warning", "Unexpected data shape.")
                        return
                
                self.loaded_file = file_name
                
                info_text = f"""
<b>File:</b> {Path(file_name).name}<br>
<b>Samples:</b> {len(self.X_test)}<br>
<b>Shape:</b> {self.X_test.shape}<br>
<b>Format:</b> {'Features' if self.current_model_type == 'features' else 'Sequences'}
                """
                self.file_info_label.setText(info_text)
                
                self.predict_btn.setEnabled(True)
                self.statusBar().showMessage(f"Loaded: {Path(file_name).name}")
                
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load file:\n{str(e)}")
                self.statusBar().showMessage("Error loading file")
    
    def load_model(self, model_name):
        """Load selected model - Updated for improved architectures"""
        try:
            if model_name == "Random Forest":
                with open(self.models_folder / 'rf_model.pkl', 'rb') as f:
                    model = pickle.load(f)
                return model, 'Traditional'
                
            elif model_name == "XGBoost":
                with open(self.models_folder / 'xgboost_model.pkl', 'rb') as f:
                    model = pickle.load(f)
                return model, 'Traditional'
                
            elif model_name == "AdaBoost":
                with open(self.models_folder / 'adaboost_model.pkl', 'rb') as f:
                    model = pickle.load(f)
                return model, 'Traditional'
                
            elif "LSTM" in model_name:
                # Geliştirilmiş LSTM model
                model = ImprovedLSTMModel(
                    input_size=6, 
                    hidden_size=256,  # Geliştirilmiş: 128 -> 256
                    num_layers=3,     # Geliştirilmiş: 2 -> 3
                    num_classes=len(self.label_encoder.classes_),
                    dropout=0.4
                )
                model.load_state_dict(torch.load(
                    self.models_folder / 'lstm_model.pth',
                    map_location=torch.device('cpu')
                ))
                model.eval()
                return model, 'LSTM'
                
            elif "CNN" in model_name:
                # Geliştirilmiş CNN model
                model = ImprovedCNNModel(
                    input_size=6, 
                    num_classes=len(self.label_encoder.classes_),
                    dropout=0.4
                )
                model.load_state_dict(torch.load(
                    self.models_folder / 'cnn_model.pth',
                    map_location=torch.device('cpu')
                ))
                model.eval()
                return model, 'CNN'
        
        except Exception as e:
            raise Exception(f"Failed to load model: {str(e)}")
    
    def run_prediction(self):
        """Run prediction on loaded data"""
        if self.X_test is None:
            QMessageBox.warning(self, "Warning", "Please load a test file first!")
            return
        
        model_name = self.model_combo.currentText()
        
        try:
            # Load model
            self.statusBar().showMessage(f"Loading {model_name}...")
            model, model_type = self.load_model(model_name)
            
            # Check data format compatibility
            if model_type in ['LSTM', 'CNN'] and self.current_model_type != 'sequences':
                QMessageBox.warning(self, "Data Format Mismatch",
                                  f"{model_name} requires sequence data.\n"
                                  f"Please load X_seq_test.npy instead.")
                return
            
            if model_type == 'Traditional' and self.current_model_type != 'features':
                QMessageBox.warning(self, "Data Format Mismatch",
                                  f"{model_name} requires feature data.\n"
                                  f"Please load test.csv or X_test.npy instead.")
                return
            
            # Disable UI during prediction
            self.predict_btn.setEnabled(False)
            self.load_btn.setEnabled(False)
            self.model_combo.setEnabled(False)
            self.progress_bar.setVisible(True)
            self.progress_bar.setValue(0)
            
            # Create worker thread
            self.worker = PredictionWorker(
                model, model_type, self.X_test, self.y_test, 
                self.label_encoder, self.scaler
            )
            self.worker.finished.connect(self.on_prediction_finished)
            self.worker.progress.connect(self.progress_bar.setValue)
            self.worker.error.connect(self.on_prediction_error)
            
            self.statusBar().showMessage(f"Running predictions with {model_name}...")
            self.worker.start()
            
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
            self.predict_btn.setEnabled(True)
            self.load_btn.setEnabled(True)
            self.model_combo.setEnabled(True)
            self.progress_bar.setVisible(False)
    
    def on_prediction_finished(self, results):
        """Handle prediction completion"""
        self.results = results
        
        # Update metrics display
        self.accuracy_label.setText(f"Accuracy: {results['accuracy']*100:.2f}%")
        self.f1_label.setText(f"Macro-F1: {results['f1']:.4f}")
        self.precision_label.setText(f"Precision: {results['precision']:.4f}")
        self.recall_label.setText(f"Recall: {results['recall']:.4f}")
        
        # Update confusion matrix
        self.cm_canvas.plot_confusion_matrix(
            results['confusion_matrix'],
            self.label_encoder.classes_
        )
        
        # Update per-class table
        self.perclass_table.setRowCount(len(self.label_encoder.classes_))
        for i, (activity, f1) in enumerate(zip(self.label_encoder.classes_, 
                                               results['f1_per_class'])):
            self.perclass_table.setItem(i, 0, QTableWidgetItem(activity))
            self.perclass_table.setItem(i, 1, QTableWidgetItem(f"{f1:.4f}"))
        
        # Update predictions table (first 20)
        n_show = min(20, len(self.y_test))
        self.predictions_table.setRowCount(n_show)
        
        for i in range(n_show):
            actual = self.label_encoder.classes_[self.y_test[i]]
            predicted = self.label_encoder.classes_[results['y_pred'][i]]
            confidence = results['confidence'][i]
            
            self.predictions_table.setItem(i, 0, QTableWidgetItem(str(i)))
            self.predictions_table.setItem(i, 1, QTableWidgetItem(actual))
            self.predictions_table.setItem(i, 2, QTableWidgetItem(predicted))
            self.predictions_table.setItem(i, 3, QTableWidgetItem(f"{confidence:.4f}"))
            
            # Color code correct/incorrect
            if actual == predicted:
                for j in range(4):
                    self.predictions_table.item(i, j).setBackground(QColor(200, 255, 200))
            else:
                for j in range(4):
                    self.predictions_table.item(i, j).setBackground(QColor(255, 200, 200))
        
        # Update report
        self.report_text.setText(results['classification_report'])
        
        # Enable UI
        self.predict_btn.setEnabled(True)
        self.load_btn.setEnabled(True)
        self.model_combo.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        # Enable first 3 tabs (batch prediction results)
        self.tabs.setTabEnabled(0, True)  # Results Dashboard
        self.tabs.setTabEnabled(1, True)  # Sample Predictions
        self.tabs.setTabEnabled(2, True)  # Detailed Report
        # Tab 3 (Single Activity) is always enabled
        
        # Switch to results tab
        self.tabs.setCurrentIndex(0)
        
        self.statusBar().showMessage("Prediction completed successfully!")
        
        QMessageBox.information(self, "Success", 
                               f"Prediction completed!\n\n"
                               f"Accuracy: {results['accuracy']*100:.2f}%\n"
                               f"Macro-F1: {results['f1']:.4f}")
    
    def on_prediction_error(self, error_msg):
        """Handle prediction error"""
        QMessageBox.critical(self, "Prediction Error", error_msg)
        
        # Re-enable UI
        self.predict_btn.setEnabled(True)
        self.load_btn.setEnabled(True)
        self.model_combo.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        self.statusBar().showMessage("Prediction failed!")
    
    def export_report(self):
        """Export results to text file"""
        if self.results is None:
            QMessageBox.warning(self, "Warning", "No results to export!")
            return
        
        file_name, _ = QFileDialog.getSaveFileName(
            self, "Save Report", "", "Text Files (*.txt)"
        )
        
        if file_name:
            try:
                with open(file_name, 'w') as f:
                    f.write("HAR Prediction Report (Improved Deep Learning Models)\n")
                    f.write("=" * 60 + "\n\n")
                    f.write(f"Model: {self.model_combo.currentText()}\n")
                    f.write(f"Test File: {self.loaded_file}\n\n")
                    f.write(f"Accuracy: {self.results['accuracy']*100:.2f}%\n")
                    f.write(f"Macro-F1: {self.results['f1']:.4f}\n")
                    f.write(f"Precision: {self.results['precision']:.4f}\n")
                    f.write(f"Recall: {self.results['recall']:.4f}\n\n")
                    f.write("Classification Report:\n")
                    f.write("-" * 60 + "\n")
                    f.write(self.results['classification_report'])
                
                QMessageBox.information(self, "Success", f"Report saved to:\n{file_name}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save report:\n{str(e)}")
    
    def load_single_activity(self):
        """Load raw CSV file for single activity prediction"""
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Open Raw Activity CSV", "",
            "CSV Files (*.csv)"
        )
        
        if file_name:
            try:
                # Load raw data
                df = pd.read_csv(file_name)
                
                # Expected columns: gyro_x, gyro_y, gyro_z, accel_x, accel_y, accel_z
                expected_cols = ['gyro_x', 'gyro_y', 'gyro_z', 'accel_x', 'accel_y', 'accel_z']
                
                # Check if all columns exist
                if not all(col in df.columns for col in expected_cols):
                    # Try to use first 6 columns
                    if df.shape[1] >= 6:
                        self.single_raw_data = df.iloc[:, :6].values
                    else:
                        QMessageBox.warning(self, "Warning",
                                          "CSV must have 6 columns:\n"
                                          "gyro_x, gyro_y, gyro_z, accel_x, accel_y, accel_z")
                        return
                else:
                    self.single_raw_data = df[expected_cols].values
                
                self.single_file_path = file_name
                
                info_text = f"""
<b>File:</b> {Path(file_name).name}<br>
<b>Samples:</b> {len(self.single_raw_data)}<br>
<b>Duration:</b> ~{len(self.single_raw_data)/100:.1f}s (@ 100Hz)<br>
<b>Status:</b> Ready for prediction
                """
                self.single_file_label.setText(info_text)
                self.single_predict_btn.setEnabled(True)
                
                self.statusBar().showMessage(f"Loaded: {Path(file_name).name}")
                
            except Exception as e:
                QMessageBox.critical(self, "Error", 
                                   f"Failed to load activity file:\n{str(e)}")
                self.statusBar().showMessage("Error loading file")
    
    def preprocess_single_activity(self, raw_data, model_type):
        """
        Preprocess raw sensor data for prediction
        
        Args:
            raw_data: numpy array of shape (n_samples, 6)
            model_type: 'Traditional' or 'LSTM'/'CNN'
        
        Returns:
            Preprocessed data ready for prediction
        """
        # Normalize
        normalized_data = self.scaler.transform(raw_data)
        
        # Create sliding windows
        window_size = 50
        overlap = 0.5
        step_size = int(window_size * (1 - overlap))
        
        if model_type == 'Traditional':
            # Extract features from windows
            features_list = []
            
            for start_idx in range(0, len(normalized_data) - window_size + 1, step_size):
                window = normalized_data[start_idx:start_idx + window_size]
                
                # Extract statistical features (same as training)
                features = {}
                for col_idx, col_name in enumerate(['gyro_x', 'gyro_y', 'gyro_z', 
                                                    'accel_x', 'accel_y', 'accel_z']):
                    values = window[:, col_idx]
                    
                    features[f'{col_name}_mean'] = np.mean(values)
                    features[f'{col_name}_std'] = np.std(values)
                    features[f'{col_name}_min'] = np.min(values)
                    features[f'{col_name}_max'] = np.max(values)
                    features[f'{col_name}_median'] = np.median(values)
                    features[f'{col_name}_range'] = np.max(values) - np.min(values)
                    features[f'{col_name}_q25'] = np.percentile(values, 25)
                    features[f'{col_name}_q75'] = np.percentile(values, 75)
                    features[f'{col_name}_iqr'] = features[f'{col_name}_q75'] - features[f'{col_name}_q25']
                
                features_list.append(list(features.values()))
            
            return np.array(features_list)
        
        else:  # Deep Learning (LSTM/CNN)
            # Create sequence windows
            sequences = []
            
            for start_idx in range(0, len(normalized_data) - window_size + 1, step_size):
                window = normalized_data[start_idx:start_idx + window_size]
                sequences.append(window)
            
            return np.array(sequences)
    
    def predict_single_activity(self):
        """Predict activity from loaded raw CSV"""
        if self.single_raw_data is None:
            QMessageBox.warning(self, "Warning", "Please load an activity file first!")
            return
        
        model_name = self.single_model_combo.currentText()
        
        try:
            # Load model
            self.statusBar().showMessage(f"Loading {model_name}...")
            model, model_type = self.load_model(model_name)
            
            # Preprocess data
            self.statusBar().showMessage("Preprocessing data...")
            processed_data = self.preprocess_single_activity(self.single_raw_data, model_type)
            
            if len(processed_data) == 0:
                QMessageBox.warning(self, "Warning",
                                  "Not enough data to create windows.\n"
                                  "Need at least 50 samples.")
                return
            
            # Make predictions
            self.statusBar().showMessage("Running prediction...")
            
            if model_type in ['LSTM', 'CNN']:
                # Deep learning
                model.eval()
                X_tensor = torch.FloatTensor(processed_data)
                
                with torch.no_grad():
                    outputs = model(X_tensor)
                    probabilities = torch.softmax(outputs, dim=1).numpy()
                    predictions = torch.argmax(outputs, dim=1).numpy()
            else:
                # Traditional ML
                predictions = model.predict(processed_data)
                
                if hasattr(model, 'predict_proba'):
                    probabilities = model.predict_proba(processed_data)
                else:
                    # Create dummy probabilities
                    probabilities = np.zeros((len(predictions), len(self.label_encoder.classes_)))
                    for i, pred in enumerate(predictions):
                        probabilities[i, pred] = 1.0
            
            # Aggregate predictions (majority voting)
            unique, counts = np.unique(predictions, return_counts=True)
            predicted_class = unique[np.argmax(counts)]
            predicted_activity = self.label_encoder.classes_[predicted_class]
            
            # Calculate average confidence for each class
            avg_confidence = np.mean(probabilities, axis=0)
            
            # Sort by confidence
            sorted_indices = np.argsort(avg_confidence)[::-1]
            
            # Update UI
            result_text = f"""
🎯 <b>Predicted Activity:</b><br>
<span style='font-size: 24pt; color: #27ae60;'>{predicted_activity}</span><br><br>
<b>Confidence:</b> {avg_confidence[predicted_class]*100:.2f}%<br>
<b>Windows Analyzed:</b> {len(predictions)}<br>
<b>Majority Vote:</b> {np.max(counts)}/{len(predictions)} windows<br>
<b>Model:</b> {model_name}
            """
            self.single_result_label.setText(result_text)
            
            # Update confidence table
            self.confidence_table.setRowCount(len(self.label_encoder.classes_))
            for i, idx in enumerate(sorted_indices):
                activity = self.label_encoder.classes_[idx]
                confidence = avg_confidence[idx]
                
                self.confidence_table.setItem(i, 0, QTableWidgetItem(activity))
                self.confidence_table.setItem(i, 1, QTableWidgetItem(f"{confidence*100:.2f}%"))
                
                # Highlight predicted class
                if idx == predicted_class:
                    for j in range(2):
                        self.confidence_table.item(i, j).setBackground(QColor(200, 255, 200))
                        self.confidence_table.item(i, j).setFont(QFont('Arial', 10, QFont.Bold))
            
            self.statusBar().showMessage("Prediction completed!")
            
            QMessageBox.information(self, "Prediction Complete",
                                  f"Predicted Activity: {predicted_activity}\n"
                                  f"Confidence: {avg_confidence[predicted_class]*100:.2f}%\n"
                                  f"Model: {model_name}")
            
        except Exception as e:
            QMessageBox.critical(self, "Prediction Error", 
                               f"Failed to predict activity:\n{str(e)}")
            self.statusBar().showMessage("Prediction failed!")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Main entry point"""
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle('Fusion')
    
    # Check if required files exist
    required_paths = [
        Path("models"),
        Path("data/processed"),
        Path("data/processed/label_encoder.pkl"),
        Path("data/processed/scaler.pkl")
    ]
    
    for path in required_paths:
        if not path.exists():
            QMessageBox.critical(None, "Error", 
                               f"Required path not found:\n{path}\n\n"
                               f"Please ensure you have run all previous stages.")
            sys.exit(1)
    
    # Create and show main window
    window = HARApp()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()