"""
HAR Project - Real-Time Activity Recognition from ESP32 - GELİŞTİRİLMİŞ VERSİYON
==================================================================================
Bu script ESP32'den gelen gerçek zamanlı IMU verilerini kullanarak
aktivite tahminleri yapar.

Geliştirilmiş LSTM ve CNN model yapılarını destekler:
- Bidirectional LSTM + Self-Attention
- ResNet-style CNN + SE Blocks

Özellikler:
1. ESP32'den serial port üzerinden veri okuma
2. Real-time preprocessing ve normalization
3. Sliding window ile sürekli prediction
4. Confidence scoring ve activity history
5. Performance metrics (latency, FPS)
6. İsteğe bağlı görselleştirme
"""

import serial
import time
import numpy as np
import pandas as pd
import pickle
import json
from pathlib import Path
from collections import deque
import argparse
import sys
from datetime import datetime

import torch
import torch.nn as nn

# Görselleştirme için (opsiyonel)
try:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    VISUALIZATION_AVAILABLE = True
except:
    VISUALIZATION_AVAILABLE = False

import warnings
warnings.filterwarnings('ignore')



# ======================== IMPROVED LSTM MODEL ========================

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
# REAL-TIME HAR SYSTEM
# ============================================================================

class RealTimeHAR:
    """Real-time Human Activity Recognition System - Improved Deep Learning Models"""
    
    def __init__(self, port, model_name, baudrate=20000, visualize=False):
        """
        Args:
            port: Serial port (e.g., 'COM8')
            model_name: Model to use ('RF', 'XGBoost', 'AdaBoost', 'LSTM', 'CNN')
            baudrate: Serial baudrate (default: 20000)
            visualize: Enable real-time visualization
        """
        self.port = port
        self.baudrate = baudrate
        self.model_name = model_name
        self.visualize = visualize and VISUALIZATION_AVAILABLE
        
        # Configuration
        self.window_size = 50
        self.overlap = 0.5
        self.step_size = int(self.window_size * (1 - self.overlap))
        self.sensor_cols = ['gyro_x', 'gyro_y', 'gyro_z', 'accel_x', 'accel_y', 'accel_z']
        
        # Data buffer
        self.buffer = deque(maxlen=self.window_size * 2)  # Store more than needed
        self.sample_count = 0
        self.prediction_count = 0
        
        # Activity history
        self.activity_history = deque(maxlen=10)
        self.confidence_history = deque(maxlen=10)
        
        # Performance tracking
        self.prediction_times = []
        self.fps_history = deque(maxlen=30)
        
        # Load model and encoders
        print("=" * 80)
        print("🚀 REAL-TIME HAR SYSTEM IS BEING STARTED. (Improved Deep Learning)")
        print("=" * 80)
        self.load_model()
        self.load_encoders()
        
        # Initialize serial connection
        self.init_serial()
        
        print(f"\n✅ Sistem hazır!")
        print(f"   Model: {self.model_name}")
        if self.model_name in ['LSTM', 'CNN']:
            arch = "Bidirectional + Attention" if self.model_name == "LSTM" else "ResNet + SE Blocks"
            print(f"   Architecture: {arch}")
        print(f"   Port: {self.port}")
        print(f"   Window Size: {self.window_size}")
        print(f"   Overlap: {self.overlap * 100:.0f}%")
        print(f"   Prediction Interval: {self.step_size} samples")
    
    def load_model(self):
        """Load the selected model - Updated for improved architectures"""
        models_folder = Path("models")
        
        try:
            if self.model_name == "RF":
                with open(models_folder / 'rf_model.pkl', 'rb') as f:
                    self.model = pickle.load(f)
                self.model_type = 'Traditional'
                
            elif self.model_name == "XGBoost":
                with open(models_folder / 'xgboost_model.pkl', 'rb') as f:
                    self.model = pickle.load(f)
                self.model_type = 'Traditional'
                
            elif self.model_name == "AdaBoost":
                with open(models_folder / 'adaboost_model.pkl', 'rb') as f:
                    self.model = pickle.load(f)
                self.model_type = 'Traditional'
                
            elif self.model_name == "LSTM":
                # Geliştirilmiş LSTM model
                self.model = ImprovedLSTMModel(
                    input_size=6, 
                    hidden_size=256,  # Geliştirilmiş: 128 -> 256
                    num_layers=3,     # Geliştirilmiş: 2 -> 3
                    num_classes=6,
                    dropout=0.4
                )
                self.model.load_state_dict(torch.load(
                    models_folder / 'lstm_model.pth',
                    map_location=torch.device('cpu')
                ))
                self.model.eval()
                self.model_type = 'Deep'
                print(f"   ✓ Improved LSTM: Bidirectional + Self-Attention")
                
            elif self.model_name == "CNN":
                # Geliştirilmiş CNN model
                self.model = ImprovedCNNModel(
                    input_size=6, 
                    num_classes=6,
                    dropout=0.4
                )
                self.model.load_state_dict(torch.load(
                    models_folder / 'cnn_model.pth',
                    map_location=torch.device('cpu')
                ))
                self.model.eval()
                self.model_type = 'Deep'
                print(f"   ✓ Improved CNN: ResNet-style + SE Blocks")
            
            print(f"✅ Model loaded: {self.model_name} ({self.model_type})")
            
        except Exception as e:
            print(f"❌ Model loading error: {e}")
            sys.exit(1)
    
    def load_encoders(self):
        """Load scaler and label encoder"""
        processed_folder = Path("data/processed")
        
        try:
            with open(processed_folder / 'scaler.pkl', 'rb') as f:
                self.scaler = pickle.load(f)
            
            with open(processed_folder / 'label_encoder.pkl', 'rb') as f:
                self.label_encoder = pickle.load(f)
            
            self.class_names = self.label_encoder.classes_
            print(f"✅ Scaler and Label Encoder loaded")
            print(f"   Classes: {', '.join(self.class_names)}")
            
        except Exception as e:
            print(f"❌ Encoder yükleme hatası: {e}")
            sys.exit(1)
    
    def init_serial(self):
        """Initialize serial connection"""
        try:
            self.serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=1
            )
            time.sleep(2)  # Connection setup time
            print(f"✅ Serial connection established: {self.port}")
            
        except serial.SerialException as e:
            print(f"❌ Serial connection error: {e}")
            sys.exit(1)
    
    def parse_sensor_data(self, line):
        """
        Parse sensor data from serial line
        Expected format: "gyro_x,gyro_y,gyro_z,accel_x,accel_y,accel_z"
        """
        try:
            # Split by comma and convert to float
            values = [float(x.strip()) for x in line.split(',')]
            
            if len(values) != 6:
                return None
            
            return np.array(values)
            
        except:
            return None
    
    def extract_features(self, window):
        """
        Extract statistical features from window (for Traditional ML)
        
        Args:
            window: numpy array of shape (window_size, 6)
        
        Returns:
            Feature vector of length 54
        """
        features = []
        
        for col_idx in range(6):
            values = window[:, col_idx]
            
            # 9 statistical features per sensor
            features.extend([
                np.mean(values),
                np.std(values),
                np.min(values),
                np.max(values),
                np.median(values),
                np.max(values) - np.min(values),  # range
                np.percentile(values, 25),
                np.percentile(values, 75),
                np.percentile(values, 75) - np.percentile(values, 25)  # IQR
            ])
        
        return np.array(features)
    
    def predict_activity(self, window):
        """
        Make prediction from window
        
        Args:
            window: numpy array of shape (window_size, 6)
        
        Returns:
            predicted_class: int
            confidence: float
            probabilities: array
        """
        start_time = time.time()
        
        # Normalize
        normalized_window = self.scaler.transform(window)
        
        if self.model_type == 'Traditional':
            # Extract features
            features = self.extract_features(normalized_window).reshape(1, -1)
            
            # Predict
            prediction = self.model.predict(features)[0]
            
            # Get confidence
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(features)[0]
                confidence = probabilities[prediction]
            else:
                probabilities = np.zeros(len(self.class_names))
                probabilities[prediction] = 1.0
                confidence = 1.0
        
        else:  # Deep Learning (Improved models)
            # Prepare sequence
            sequence = torch.FloatTensor(normalized_window).unsqueeze(0)
            
            with torch.no_grad():
                outputs = self.model(sequence)
                probabilities = torch.softmax(outputs, dim=1).numpy()[0]
                prediction = np.argmax(probabilities)
                confidence = probabilities[prediction]
        
        # Calculate inference time
        inference_time = (time.time() - start_time) * 1000  # ms
        self.prediction_times.append(inference_time)
        
        return prediction, confidence, probabilities
    
    def print_prediction(self, predicted_class, confidence, probabilities):
        """Print prediction results"""
        activity = self.class_names[predicted_class]
        
        # Calculate FPS
        if len(self.prediction_times) > 0:
            avg_latency = np.mean(self.prediction_times[-10:])
            fps = 1000 / avg_latency if avg_latency > 0 else 0
        else:
            avg_latency = 0
            fps = 0
        
        # Clear screen (optional)
        # print("\033[H\033[J")  # Uncomment to clear screen
        
        print("\n" + "=" * 80)
        print(f"🎯 PREDICTION #{self.prediction_count}")
        print("=" * 80)
        print(f"📊 Activity: {activity}")
        print(f"💯 Confidence: {confidence * 100:.2f}%")
        print(f"⏱️  Latency: {avg_latency:.2f}ms")
        print(f"🚀 FPS: {fps:.1f}")
        print(f"📦 Samples: {self.sample_count}")
        print(f"🤖 Model: {self.model_name} ({'Improved' if self.model_type == 'Deep' else 'Traditional'})")
        
        # Show top 3 predictions
        sorted_indices = np.argsort(probabilities)[::-1]
        print(f"\n📈 Top 3 Predictions:")
        for i in range(min(3, len(sorted_indices))):
            idx = sorted_indices[i]
            prob = probabilities[idx]
            act = self.class_names[idx]
            bar = "█" * int(prob * 30)
            print(f"   {i+1}. {act:25s} {prob*100:5.1f}% {bar}")
        
        # Show recent history
        if len(self.activity_history) > 0:
            print(f"\n📜 Recent History:")
            for i, (act, conf) in enumerate(zip(
                list(self.activity_history)[-5:],
                list(self.confidence_history)[-5:]
            )):
                print(f"   {i+1}. {act:25s} ({conf*100:.1f}%)")
    
    def run(self, duration=None, save_log=False):
        """
        Run real-time prediction
        
        Args:
            duration: Run for specified seconds (None = infinite)
            save_log: Save predictions to CSV file
        """
        print("\n" + "=" * 80)
        print("▶️  REAL-TIME PREDICTION BAŞLADI")
        print("=" * 80)
        print(f"🤖 Model: {self.model_name}")
        if self.model_type == 'Deep':
            arch = "Bidirectional LSTM + Attention" if self.model_name == "LSTM" else "ResNet CNN + SE Blocks"
            print(f"🧠 Architecture: {arch}")
        print("⏹️  Press Ctrl+C to stop.")
        print("=" * 80)
        
        start_time = time.time()
        log_data = []
        
        try:
            while True:
                # Check duration
                if duration and (time.time() - start_time) > duration:
                    break
                
                # Read serial data
                if self.serial.in_waiting > 0:
                    line = self.serial.readline().decode('utf-8').strip()
                    
                    # Parse sensor data
                    sensor_data = self.parse_sensor_data(line)
                    
                    if sensor_data is not None:
                        # Add to buffer
                        self.buffer.append(sensor_data)
                        self.sample_count += 1
                        
                        # Check if we have enough data for prediction
                        if len(self.buffer) >= self.window_size:
                            # Check if it's time to predict (every step_size samples)
                            if (self.sample_count - self.window_size) % self.step_size == 0:
                                # Get window from buffer
                                window = np.array(list(self.buffer)[-self.window_size:])
                                
                                # Make prediction
                                predicted_class, confidence, probabilities = self.predict_activity(window)
                                
                                # Update history
                                activity_name = self.class_names[predicted_class]
                                self.activity_history.append(activity_name)
                                self.confidence_history.append(confidence)
                                self.prediction_count += 1
                                
                                # Print results
                                self.print_prediction(predicted_class, confidence, probabilities)
                                
                                # Save to log
                                if save_log:
                                    log_entry = {
                                        'timestamp': datetime.now().isoformat(),
                                        'prediction_number': self.prediction_count,
                                        'model': self.model_name,
                                        'model_type': self.model_type,
                                        'activity': activity_name,
                                        'confidence': float(confidence),
                                        'latency_ms': self.prediction_times[-1],
                                        'sample_count': self.sample_count
                                    }
                                    # Add probabilities
                                    for i, cls in enumerate(self.class_names):
                                        log_entry[f'prob_{cls}'] = float(probabilities[i])
                                    log_data.append(log_entry)
        
        except KeyboardInterrupt:
            print("\n\n⏹️  Stopped by user")
        
        except Exception as e:
            print(f"\n\n❌ Error: {e}")
        
        finally:
            # Close serial connection
            if self.serial.is_open:
                self.serial.close()
                print("✅ Serial connection closed")
            
            # Print statistics
            self.print_statistics()
            
            # Save log if requested
            if save_log and len(log_data) > 0:
                log_filename = f"realtime_log_{self.model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                log_df = pd.DataFrame(log_data)
                log_df.to_csv(log_filename, index=False)
                print(f"📝 Log saved: {log_filename}")
    
    def print_statistics(self):
        """Print final statistics"""
        print("\n" + "=" * 80)
        print("📊 SUMMARY STATISTICS")
        print("=" * 80)
        
        print(f"Model: {self.model_name} ({self.model_type})")
        if self.model_type == 'Deep':
            arch = "Bidirectional LSTM + Attention" if self.model_name == "LSTM" else "ResNet CNN + SE Blocks"
            print(f"Architecture: {arch}")
        
        if self.prediction_count > 0:
            print(f"\Total Tahmin: {self.prediction_count}")
            print(f"Total Sample: {self.sample_count}")
            
            if len(self.prediction_times) > 0:
                print(f"\nPerformance Metrics:")
                print(f"  Mean Latency: {np.mean(self.prediction_times):.2f}ms")
                print(f"  Min Latency: {np.min(self.prediction_times):.2f}ms")
                print(f"  Max Latency: {np.max(self.prediction_times):.2f}ms")
                print(f"  Std Dev: {np.std(self.prediction_times):.2f}ms")
                
                avg_latency = np.mean(self.prediction_times)
                if avg_latency > 0:
                    print(f"  Ortalama FPS: {1000/avg_latency:.1f}")
            
            if len(self.activity_history) > 0:
                print(f"\nAktivite Dağılımı:")
                unique, counts = np.unique(list(self.activity_history), return_counts=True)
                for activity, count in zip(unique, counts):
                    percentage = (count / len(self.activity_history)) * 100
                    print(f"  {activity:25s}: {count:3d} ({percentage:5.1f}%)")
        else:
            print("Henüz tahmin yapılmadı")


# ============================================================================
# DEMO MODE 
# ============================================================================

class DemoRealTimeHAR(RealTimeHAR):
    """Demo mode - simulates sensor data for testing without ESP32"""
    
    def __init__(self, model_name, visualize=False):
        self.port = "DEMO"
        self.baudrate = 0
        self.model_name = model_name
        self.visualize = visualize and VISUALIZATION_AVAILABLE
        
        # Configuration
        self.window_size = 50
        self.overlap = 0.5
        self.step_size = int(self.window_size * (1 - self.overlap))
        self.sensor_cols = ['gyro_x', 'gyro_y', 'gyro_z', 'accel_x', 'accel_y', 'accel_z']
        
        # Data buffer
        self.buffer = deque(maxlen=self.window_size * 2)
        self.sample_count = 0
        self.prediction_count = 0
        
        # Activity history
        self.activity_history = deque(maxlen=10)
        self.confidence_history = deque(maxlen=10)
        
        # Performance tracking
        self.prediction_times = []
        self.fps_history = deque(maxlen=30)
        
        # Load model and encoders
        print("=" * 80)
        print("🚀 DEMO MODE - REAL-TIME HAR SYSTEM ")
        print("=" * 80)
        self.load_model()
        self.load_encoders()
        
        print(f"\n✅ Demo system ready!")
        print(f"   Model: {self.model_name}")
        if self.model_name in ['LSTM', 'CNN']:
            arch = "Bidirectional + Attention" if self.model_name == "LSTM" else "ResNet + SE Blocks"
            print(f"   Architecture: {arch}")
        print(f"   Window Size: {self.window_size}")
        print(f"   Overlap: {self.overlap * 100:.0f}%")
    
    def init_serial(self):
        """Skip serial initialization in demo mode"""
        pass
    
    def run_demo(self, num_predictions=10, activity_type='random'):
        """
        Run demo with simulated data
        
        Args:
            num_predictions: Number of predictions to make
            activity_type: 'random', 'walking', 'running', etc.
        """
        print("\n" + "=" * 80)
        print("▶️  DEMO MODE STARTED")
        print("=" * 80)
        print(f"🤖 Model: {self.model_name}")
        if self.model_type == 'Deep':
            arch = "Bidirectional LSTM + Attention" if self.model_name == "LSTM" else "ResNet CNN + SE Blocks"
            print(f"🧠 Architecture: {arch}")
        print(f"📊 Simulating {num_predictions} predictions...")
        print("=" * 80)
        
        for i in range(num_predictions):
            # Generate random sensor data
            window = np.random.randn(self.window_size, 6) * 0.5
            
            # Add some pattern based on activity type
            if activity_type == 'walking':
                window[:, 3:6] += np.sin(np.linspace(0, 4*np.pi, self.window_size)).reshape(-1, 1) * 2
            elif activity_type == 'running':
                window[:, 3:6] += np.sin(np.linspace(0, 8*np.pi, self.window_size)).reshape(-1, 1) * 4
            
            # Make prediction
            predicted_class, confidence, probabilities = self.predict_activity(window)
            
            # Update history
            activity_name = self.class_names[predicted_class]
            self.activity_history.append(activity_name)
            self.confidence_history.append(confidence)
            self.prediction_count += 1
            self.sample_count += self.window_size
            
            # Print results
            self.print_prediction(predicted_class, confidence, probabilities)
            
            time.sleep(0.5)  # Simulate real-time delay
        
        # Print statistics
        self.print_statistics()


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Real-Time Human Activity Recognition from ESP32 (Improved Deep Learning)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Örnekler:
  python 07_realtime.py --port COM8 --model RF
  python 07_realtime.py --port COM8 --model LSTM --duration 60
  python 07_realtime.py --port COM8 --model CNN --save-log
  python 07_realtime.py --demo --model LSTM --num-predictions 5

Model Mimarileri:
  LSTM: Bidirectional LSTM (3 layer × 256 hidden) + Self-Attention
  CNN:  ResNet-style (8 residual blocks) + Squeeze-and-Excitation
        """
    )
    
    parser.add_argument('--port', type=str, default='COM8',
                       help='Serial port (default: COM8)')
    parser.add_argument('--model', type=str, default='RF',
                       choices=['RF', 'XGBoost', 'AdaBoost', 'LSTM', 'CNN'],
                       help='Model to use (default: RF)')
    parser.add_argument('--baudrate', type=int, default=20000,
                       help='Serial baudrate (default: 20000)')
    parser.add_argument('--duration', type=int, default=None,
                       help='Run duration in seconds (default: infinite)')
    parser.add_argument('--save-log', action='store_true',
                       help='Save predictions to CSV file')
    parser.add_argument('--visualize', action='store_true',
                       help='Enable real-time visualization (requires matplotlib)')
    parser.add_argument('--demo', action='store_true',
                       help='Run in demo mode (simulated data, no ESP32 required)')
    parser.add_argument('--num-predictions', type=int, default=10,
                       help='Number of predictions in demo mode (default: 10)')
    
    args = parser.parse_args()
    
    # Check if visualization is requested but not available
    if args.visualize and not VISUALIZATION_AVAILABLE:
        print("⚠️  matplotlib is not installed for visualization.")
        print("   You can install it with `pip install matplotlib`")
        args.visualize = False
    
    # Run in demo mode or real mode
    try:
        if args.demo:
            # Demo mode - no ESP32 required
            har_system = DemoRealTimeHAR(
                model_name=args.model,
                visualize=args.visualize
            )
            har_system.run_demo(
                num_predictions=args.num_predictions
            )
        else:
            # Real mode with ESP32
            har_system = RealTimeHAR(
                port=args.port,
                model_name=args.model,
                baudrate=args.baudrate,
                visualize=args.visualize
            )
            
            har_system.run(
                duration=args.duration,
                save_log=args.save_log
            )
        
    except Exception as e:
        print(f"❌ System initialization error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()