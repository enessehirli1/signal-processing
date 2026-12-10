"""
HAR Project - Aşama 4: Deep Learning Modelleri (PyTorch) - GELİŞTİRİLMİŞ VERSİYON
==================================================================================
Bu script, geliştirilmiş LSTM ve CNN modellerini PyTorch ile GPU üzerinde eğitir.

İYİLEŞTİRMELER:
1. Bidirectional LSTM + Attention mekanizması
2. Residual connections ile daha derin CNN
3. Learning rate scheduling
4. Label smoothing
5. Data augmentation
6. Gradient clipping
7. Daha uzun eğitim ve iyi hyperparameter tuning
"""

import numpy as np
import pandas as pd
import pickle
import json
import time
import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report
)
import psutil
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("HAR PROJECT - PHASE 4: ENHANCED DEEP LEARNING MODELS")
print("=" * 80)

# ============================================================================
# CUDA KONTROLÜ
# ============================================================================

print("\n" + "=" * 80)
print("GPU/CUDA CONTROL")
print("=" * 80)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n🖥️  Device: {device}")

if torch.cuda.is_available():
    print(f"✅ CUDA AVAILABLE!")
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   CUDA Version: {torch.version.cuda}")
    print(f"   PyTorch Version: {torch.__version__}")
    print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    print("⚠️  CUDA not AVAILABLE, USING CPU!")

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Improved configuration settings"""
    PROCESSED_FOLDER = "data/processed"
    MODELS_FOLDER = "models"
    RESULTS_FOLDER = "results/deep_learning"
    RANDOM_STATE = 42
    
    # Training parameters 
    BATCH_SIZE = 32  
    EPOCHS = 200  
    LEARNING_RATE = 0.001
    MIN_LR = 1e-6  # Minimum learning rate
    PATIENCE = 25  # Early stopping 
    WEIGHT_DECAY = 1e-4  # L2 regularization
    LABEL_SMOOTHING = 0.1  # Label smoothing
    GRADIENT_CLIP = 1.0  # Gradient clipping
    
config = Config()

# Create folders
Path(config.MODELS_FOLDER).mkdir(parents=True, exist_ok=True)
Path(config.RESULTS_FOLDER).mkdir(parents=True, exist_ok=True)

# Seed 
torch.manual_seed(config.RANDOM_STATE)
np.random.seed(config.RANDOM_STATE)
if torch.cuda.is_available():
    torch.cuda.manual_seed(config.RANDOM_STATE)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ============================================================================
# 1. VERİ YÜKLEME VE PYTORCH DATASET
# ============================================================================

print("\n" + "=" * 80)
print("1. DATA LOADING")
print("=" * 80)

# Load sequence data (for LSTM and CNN)
X_train = np.load(Path(config.PROCESSED_FOLDER) / 'X_seq_train.npy')
X_val = np.load(Path(config.PROCESSED_FOLDER) / 'X_seq_val.npy')
X_test = np.load(Path(config.PROCESSED_FOLDER) / 'X_seq_test.npy')
y_train = np.load(Path(config.PROCESSED_FOLDER) / 'y_seq_train.npy')
y_val = np.load(Path(config.PROCESSED_FOLDER) / 'y_seq_val.npy')
y_test = np.load(Path(config.PROCESSED_FOLDER) / 'y_seq_test.npy')

# Upload Label Encoder
with open(Path(config.PROCESSED_FOLDER) / 'label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

print(f"\n✓ DATA LOADED:")
print(f"  Training:   {X_train.shape}")
print(f"  Validation: {X_val.shape}")
print(f"  Test:       {X_test.shape}")
print(f"  Classes:    {len(label_encoder.classes_)}")
print(f"\nClasses: {label_encoder.classes_.tolist()}")


# PyTorch Dataset with Data Augmentation
class HARDataset(Dataset):
    """Human Activity Recognition Dataset with optional augmentation"""
    def __init__(self, X, y, augment=False):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        self.augment = augment
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]
        
        if self.augment:
            x = self._augment(x)
        
        return x, y
    
    def _augment(self, x):
        """Data augmentation for time series"""
        # Random scaling (0.9-1.1)
        if torch.rand(1) > 0.5:
            scale = 0.9 + torch.rand(1) * 0.2
            x = x * scale
        
        # Random noise (Gaussian)
        if torch.rand(1) > 0.5:
            noise = torch.randn_like(x) * 0.01
            x = x + noise
        
        # Time warping (shift)
        if torch.rand(1) > 0.7:
            shift = torch.randint(-3, 4, (1,)).item()
            x = torch.roll(x, shifts=shift, dims=0)
        
        return x


# Create DataLoaders
train_dataset = HARDataset(X_train, y_train, augment=True)  # Augmentation 
val_dataset = HARDataset(X_val, y_val, augment=False)
test_dataset = HARDataset(X_test, y_test, augment=False)

train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, 
                          num_workers=0, pin_memory=True if torch.cuda.is_available() else False)
val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
                        num_workers=0, pin_memory=True if torch.cuda.is_available() else False)
test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
                         num_workers=0, pin_memory=True if torch.cuda.is_available() else False)

print(f"\n✓ DataLoaders were created.:")
print(f"  Batch size: {config.BATCH_SIZE}")
print(f"  Train batches: {len(train_loader)}")
print(f"  Val batches: {len(val_loader)}")
print(f"  Test batches: {len(test_loader)}")
print(f"  Data augmentation: Enabled for training")

# ============================================================================
# 2. LSTM MODEL - Bidirectional + Attention + Multi-layer
# ============================================================================

print("\n" + "=" * 80)
print("LSTM MODEL DESIGN")
print("=" * 80)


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


# Model parameters
input_size = X_train.shape[2]  # 6 (sensör number)
sequence_length = X_train.shape[1]  # 50 <--- comes from window size = 50
num_classes = len(label_encoder.classes_)  # 6

# Create LSTM Model
lstm_model = ImprovedLSTMModel(
    input_size=input_size,
    hidden_size=256,  
    num_layers=3,  
    num_classes=num_classes,
    dropout=0.4
).to(device)

print(f"\n📊 LSTM Model Architecture:")
print(lstm_model)
print(f"\n✓ Model LOADEDTO GPU: {next(lstm_model.parameters()).is_cuda}")

# List model parameters
total_params = sum(p.numel() for p in lstm_model.parameters())
trainable_params = sum(p.numel() for p in lstm_model.parameters() if p.requires_grad)
print(f"\n📈 Model Parameters:")
print(f"  Total: {total_params:,}")
print(f"  Trainable: {trainable_params:,}")

# ============================================================================
# 3. CNN MODEL - Residual Blocks + SE Attention
# ============================================================================

print("\n" + "=" * 80)
print("CNN MODEL DESIGN")
print("=" * 80)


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


# Create CNN
cnn_model = ImprovedCNNModel(
    input_size=input_size,
    num_classes=num_classes,
    dropout=0.4
).to(device)

print(f"\n📊 Geliştirilmiş CNN Model Architecture:")
print(cnn_model)
print(f"\n✓ Model GPU'ya yüklendi: {next(cnn_model.parameters()).is_cuda}")

# Count model parametrelerers
total_params_cnn = sum(p.numel() for p in cnn_model.parameters())
trainable_params_cnn = sum(p.numel() for p in cnn_model.parameters() if p.requires_grad)
print(f"\n📈 Model Parameters:")
print(f"  Total: {total_params_cnn:,}")
print(f"  Trainable: {trainable_params_cnn:,}")

# ============================================================================
# 4. TRAINING FUNCTIONS
# ============================================================================

class LabelSmoothingCrossEntropy(nn.Module):
    """Label Smoothing Cross Entropy Loss"""
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
    
    def forward(self, pred, target):
        n_classes = pred.size(-1)
        log_preds = torch.log_softmax(pred, dim=-1)
        
        # Smooth targets
        with torch.no_grad():
            targets = torch.zeros_like(log_preds)
            targets.fill_(self.smoothing / (n_classes - 1))
            targets.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        
        loss = (-targets * log_preds).sum(dim=-1).mean()
        return loss


def train_epoch(model, dataloader, criterion, optimizer, device, clip_value=None):
    """epoch training with gradient clipping"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        # Backward
        loss.backward()
        
        # Gradient clipping
        if clip_value is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)
        
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = correct / total
    
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    """Validation"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    val_loss = running_loss / len(dataloader)
    val_acc = correct / total
    
    return val_loss, val_acc


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler,
                epochs, patience, device, model_name, clip_value=None):
    """Full training loop with early stopping and learning rate scheduling"""
    
    print(f"\n🔄 Training {model_name}...")
    print(f"  Epochs: {epochs}")
    print(f"  Patience: {patience}")
    print(f"  Initial LR: {optimizer.param_groups[0]['lr']}")
    print(f"  Weight Decay: {config.WEIGHT_DECAY}")
    print(f"  Gradient Clipping: {clip_value}")
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'lr': []
    }
    
    best_val_acc = 0.0  # Best accuracy'e göre kaydet
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    start_time = time.time()
    
    for epoch in range(epochs):
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, 
                                             optimizer, device, clip_value)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Learning rate scheduling
        current_lr = optimizer.param_groups[0]['lr']
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)
        
        # Print progress
        print(f"  Epoch [{epoch+1:3d}/{epochs}] | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
              f"LR: {current_lr:.2e}")
        
        # Early stopping based on validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"    ✓ New best model! Val Acc: {best_val_acc:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n⚠️  Early stopping triggered at epoch {epoch+1}")
                break
    
    training_time = time.time() - start_time
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
    
    print(f"\n✓ Training completed in {training_time:.2f} seconds")
    print(f"✓ Best validation accuracy: {best_val_acc:.4f}")
    print(f"✓ Best validation loss: {best_val_loss:.4f}")
    
    return model, history, training_time


def evaluate_model(model, test_loader, device, label_encoder):
    """Test set evaluation"""
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Metrics
    accuracy = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average='macro')
    precision_macro = precision_score(all_labels, all_preds, average='macro')
    recall_macro = recall_score(all_labels, all_preds, average='macro')
    
    f1_per_class = f1_score(all_labels, all_preds, average=None)
    precision_per_class = precision_score(all_labels, all_preds, average=None)
    recall_per_class = recall_score(all_labels, all_preds, average=None)
    
    cm = confusion_matrix(all_labels, all_preds)
    
    print(f"\n📊 Test Set Performance:")
    print(f"  Accuracy:  {accuracy*100:.2f}%")
    print(f"  Macro-F1:  {f1_macro:.4f}")
    print(f"  Precision: {precision_macro:.4f}")
    print(f"  Recall:    {recall_macro:.4f}")
    
    print(f"\n📋 Classification Report:")
    print(classification_report(
        all_labels, all_preds,
        target_names=label_encoder.classes_,
        digits=4
    ))
    
    results = {
        'accuracy': float(accuracy),
        'f1_macro': float(f1_macro),
        'precision_macro': float(precision_macro),
        'recall_macro': float(recall_macro),
        'f1_per_class': {
            label_encoder.classes_[i]: float(f1)
            for i, f1 in enumerate(f1_per_class)
        },
        'precision_per_class': {
            label_encoder.classes_[i]: float(p)
            for i, p in enumerate(precision_per_class)
        },
        'recall_per_class': {
            label_encoder.classes_[i]: float(r)
            for i, r in enumerate(recall_per_class)
        },
        'confusion_matrix': cm.tolist()
    }
    
    return results


def measure_inference_time(model, test_loader, device, n_samples=100):
    """Inference time ölçümü"""
    model.eval()
    
    # Get sample data
    sample_data = []
    for inputs, _ in test_loader:
        sample_data.append(inputs)
        if len(sample_data) * config.BATCH_SIZE >= n_samples:
            break
    
    sample_data = torch.cat(sample_data, dim=0)[:n_samples].to(device)
    
    # Warm-up
    with torch.no_grad():
        for i in range(10):
            _ = model(sample_data[:1])
    
    # Measure
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    start_time = time.time()
    
    with torch.no_grad():
        for i in range(n_samples):
            _ = model(sample_data[i:i+1])
    
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    total_time = time.time() - start_time
    
    avg_latency_ms = (total_time / n_samples) * 1000
    throughput = n_samples / total_time
    
    print(f"\n⚡ Inference Performance:")
    print(f"  Latency: {avg_latency_ms:.2f} ms")
    print(f"  Throughput: {throughput:.2f} predictions/sec")
    
    return avg_latency_ms, throughput


# ============================================================================
# 5. LSTM TRAINING
# ============================================================================

print("\n" + "=" * 80)
print("LSTM MODEL TRAINING")
print("=" * 80)

# Loss function with label smoothing
criterion = LabelSmoothingCrossEntropy(smoothing=config.LABEL_SMOOTHING)

# Optimizer with weight decay
lstm_optimizer = optim.AdamW(
    lstm_model.parameters(), 
    lr=config.LEARNING_RATE,
    weight_decay=config.WEIGHT_DECAY
)

# Learning rate scheduler
lstm_scheduler = ReduceLROnPlateau(
    lstm_optimizer, 
    mode='min', 
    factor=0.5, 
    patience=8,
    min_lr=config.MIN_LR
    )

lstm_model, lstm_history, lstm_training_time = train_model(
    lstm_model, train_loader, val_loader, criterion, lstm_optimizer, lstm_scheduler,
    config.EPOCHS, config.PATIENCE, device, "Improved LSTM",
    clip_value=config.GRADIENT_CLIP
)

# Evaluate
lstm_results = evaluate_model(lstm_model, test_loader, device, label_encoder)

# Inference time
lstm_latency, lstm_throughput = measure_inference_time(lstm_model, test_loader, device)

# Model size
lstm_model_size = sum(p.numel() * p.element_size() for p in lstm_model.parameters()) / (1024 * 1024)
print(f"  Model Size: {lstm_model_size:.2f} MB")

# Save model
lstm_model_path = Path(config.MODELS_FOLDER) / 'lstm_model.pth'
torch.save(lstm_model.state_dict(), lstm_model_path)
print(f"\n✓ Model saved: {lstm_model_path}")

# Save results
lstm_results['training_time'] = lstm_training_time
lstm_results['latency_ms'] = lstm_latency
lstm_results['throughput'] = lstm_throughput
lstm_results['model_size_mb'] = lstm_model_size
lstm_results['history'] = lstm_history

with open(Path(config.MODELS_FOLDER) / 'lstm_metrics.json', 'w') as f:
    json.dump(lstm_results, f, indent=2)
print(f"✓ Metrics saved")

# ============================================================================
# 6. CNN TRAINING
# ============================================================================

print("\n" + "=" * 80)
print("CNN MODEL TRAINING")
print("=" * 80)

# Optimizer with weight decay
cnn_optimizer = optim.AdamW(
    cnn_model.parameters(), 
    lr=config.LEARNING_RATE,
    weight_decay=config.WEIGHT_DECAY
)

# Learning rate scheduler - Cosine annealing for CNN
cnn_scheduler = CosineAnnealingWarmRestarts(
    cnn_optimizer,
    T_0=20,  # Restart every 20 epochs
    T_mult=2,
    eta_min=config.MIN_LR
)

cnn_model, cnn_history, cnn_training_time = train_model(
    cnn_model, train_loader, val_loader, criterion, cnn_optimizer, cnn_scheduler,
    config.EPOCHS, config.PATIENCE, device, "Improved CNN",
    clip_value=config.GRADIENT_CLIP
)

# Evaluate
cnn_results = evaluate_model(cnn_model, test_loader, device, label_encoder)

# Inference time
cnn_latency, cnn_throughput = measure_inference_time(cnn_model, test_loader, device)

# Model size
cnn_model_size = sum(p.numel() * p.element_size() for p in cnn_model.parameters()) / (1024 * 1024)
print(f"  Model Size: {cnn_model_size:.2f} MB")

# Save model
cnn_model_path = Path(config.MODELS_FOLDER) / 'cnn_model.pth'
torch.save(cnn_model.state_dict(), cnn_model_path)
print(f"\n✓ Model saved: {cnn_model_path}")

# Save results
cnn_results['training_time'] = cnn_training_time
cnn_results['latency_ms'] = cnn_latency
cnn_results['throughput'] = cnn_throughput
cnn_results['model_size_mb'] = cnn_model_size
cnn_results['history'] = cnn_history

with open(Path(config.MODELS_FOLDER) / 'cnn_metrics.json', 'w') as f:
    json.dump(cnn_results, f, indent=2)
print(f"✓ Metrics saved")

# ============================================================================
# 7. VISUALIZATION
# ============================================================================

print("\n" + "=" * 80)
print("VISUALIZATION")
print("=" * 80)

# Training history plots
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# LSTM Loss
ax1 = axes[0, 0]
ax1.plot(lstm_history['train_loss'], label='Train Loss', linewidth=2)
ax1.plot(lstm_history['val_loss'], label='Val Loss', linewidth=2)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('LSTM - Training & Validation Loss', fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# LSTM Accuracy
ax2 = axes[0, 1]
ax2.plot(lstm_history['train_acc'], label='Train Acc', linewidth=2)
ax2.plot(lstm_history['val_acc'], label='Val Acc', linewidth=2)
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.set_title('LSTM - Training & Validation Accuracy', fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

# LSTM Learning Rate
ax3 = axes[0, 2]
ax3.plot(lstm_history['lr'], label='Learning Rate', linewidth=2, color='green')
ax3.set_xlabel('Epoch')
ax3.set_ylabel('Learning Rate')
ax3.set_title('LSTM - Learning Rate Schedule', fontweight='bold')
ax3.set_yscale('log')
ax3.legend()
ax3.grid(True, alpha=0.3)

# CNN Loss
ax4 = axes[1, 0]
ax4.plot(cnn_history['train_loss'], label='Train Loss', linewidth=2)
ax4.plot(cnn_history['val_loss'], label='Val Loss', linewidth=2)
ax4.set_xlabel('Epoch')
ax4.set_ylabel('Loss')
ax4.set_title('CNN - Training & Validation Loss', fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)

# CNN Accuracy
ax5 = axes[1, 1]
ax5.plot(cnn_history['train_acc'], label='Train Acc', linewidth=2)
ax5.plot(cnn_history['val_acc'], label='Val Acc', linewidth=2)
ax5.set_xlabel('Epoch')
ax5.set_ylabel('Accuracy')
ax5.set_title('CNN - Training & Validation Accuracy', fontweight='bold')
ax5.legend()
ax5.grid(True, alpha=0.3)

# CNN Learning Rate
ax6 = axes[1, 2]
ax6.plot(cnn_history['lr'], label='Learning Rate', linewidth=2, color='green')
ax6.set_xlabel('Epoch')
ax6.set_ylabel('Learning Rate')
ax6.set_title('CNN - Learning Rate Schedule', fontweight='bold')
ax6.set_yscale('log')
ax6.legend()
ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(Path(config.RESULTS_FOLDER) / 'training_history.png', dpi=300, bbox_inches='tight')
print("✓ Training history kaydedildi")
plt.close()

# Confusion matrices
def plot_confusion_matrix(cm, class_names, model_name, save_path):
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

plot_confusion_matrix(
    np.array(lstm_results['confusion_matrix']),
    label_encoder.classes_,
    'Improved LSTM',
    Path(config.RESULTS_FOLDER) / 'lstm_confusion_matrix.png'
)

plot_confusion_matrix(
    np.array(cnn_results['confusion_matrix']),
    label_encoder.classes_,
    'Improved CNN',
    Path(config.RESULTS_FOLDER) / 'cnn_confusion_matrix.png'
)
print("✓ Confusion matrices saved")

# Comparison
comparison_data = {
    'Model': ['Improved LSTM', 'Improved CNN'],
    'Test Accuracy': [lstm_results['accuracy'], cnn_results['accuracy']],
    'Macro-F1': [lstm_results['f1_macro'], cnn_results['f1_macro']],
    'Precision': [lstm_results['precision_macro'], cnn_results['precision_macro']],
    'Recall': [lstm_results['recall_macro'], cnn_results['recall_macro']],
    'Training Time (s)': [lstm_training_time, cnn_training_time],
    'Latency (ms)': [lstm_latency, cnn_latency],
    'Model Size (MB)': [lstm_model_size, cnn_model_size]
}

comparison_df = pd.DataFrame(comparison_data)

print("\n📊 Model Comparison:")
print(comparison_df.to_string(index=False))

comparison_df.to_csv(
    Path(config.RESULTS_FOLDER) / 'dl_model_comparison.csv',
    index=False
)
print("\n✓ Comparison table saved")

# ============================================================================
# 8. SUMMARY REPORT
# ============================================================================

print("\n" + "=" * 80)
print("SUMMARY REPORT")
print("=" * 80)

report = f"""
HAR PROJECT - REPORT ON ENHANCED DEEP LEARNING MODELS
{'='*80}

1. MODEL PERFORMANCE (TEST SET)

{'Model':<20} {'Accuracy':>12} {'Macro-F1':>12} {'Precision':>12} {'Recall':>12}
{'-'*80}
{'Improved LSTM':<20} {lstm_results['accuracy']:>11.2%} {lstm_results['f1_macro']:>12.4f} {lstm_results['precision_macro']:>12.4f} {lstm_results['recall_macro']:>12.4f}
{'Improved CNN':<20} {cnn_results['accuracy']:>11.2%} {cnn_results['f1_macro']:>12.4f} {cnn_results['precision_macro']:>12.4f} {cnn_results['recall_macro']:>12.4f}

2. EFFICIENCY METRICS

{'Model':<20} {'Train Time':>12} {'Latency':>12} {'Throughput':>15} {'Size':>12}
{'-'*80}
{'Improved LSTM':<20} {lstm_training_time:>11.2f}s {lstm_latency:>11.2f}ms {lstm_throughput:>14.1f}/s {lstm_model_size:>11.2f}MB
{'Improved CNN':<20} {cnn_training_time:>11.2f}s {cnn_latency:>11.2f}ms {cnn_throughput:>14.1f}/s {cnn_model_size:>11.2f}MB

3.  MODEL ARCHITECTURES

IMPROVED LSTM:
- Input Projection: Linear → LayerNorm → ReLU
- Bidirectional LSTM: 3 stacked layers × 256 hidden units
- Residual connections between LSTM layers
- Self-Attention mechanism
- FC layers: 512 → 256 → 128 → 6
- Regularization: Dropout (0.4), LayerNorm, Weight Decay
- Parameters: {sum(p.numel() for p in lstm_model.parameters()):,}

IMPROVED CNN:
- Initial Conv: 7×1 kernel → 64 channels
- Residual Blocks: 64 → 64 → 128 → 256 → 512
- Squeeze-and-Excitation attention
- Multi-scale convolutions (1×1, 3×1, 5×1)
- Global Average Pooling
- FC layers: 512 → 256 → 128 → 6
- Regularization: Dropout (0.4), BatchNorm, Weight Decay
- Parameters: {sum(p.numel() for p in cnn_model.parameters()):,}

4. TRAINING IMPROVEMENTS

- Label Smoothing: {config.LABEL_SMOOTHING}
- Weight Decay (L2): {config.WEIGHT_DECAY}
- Gradient Clipping: {config.GRADIENT_CLIP}
- Data Augmentation: Random scaling, noise, time shift
- Learning Rate Scheduling: ReduceLROnPlateau (LSTM), Cosine Annealing (CNN)
- Batch Size: {config.BATCH_SIZE} (smaller for better generalization)
- Extended Training: Up to {config.EPOCHS} epochs with patience {config.PATIENCE}

5. CLASS-BASED PERFORMANCE (F1-SCORE)

LSTM:
{json.dumps(lstm_results['f1_per_class'], indent=2)}

CNN:
{json.dumps(cnn_results['f1_per_class'], indent=2)}

6. TRAINING DETAILS

Device: {device}
Batch Size: {config.BATCH_SIZE}
Initial Learning Rate: {config.LEARNING_RATE}
Weight Decay: {config.WEIGHT_DECAY}
Label Smoothing: {config.LABEL_SMOOTHING}
Early Stopping Patience: {config.PATIENCE}

LSTM Training:
- Epochs run: {len(lstm_history['train_loss'])}
- Final train loss: {lstm_history['train_loss'][-1]:.4f}
- Final val loss: {lstm_history['val_loss'][-1]:.4f}
- Best val acc: {max(lstm_history['val_acc']):.4f}

CNN Training:
- Epochs run: {len(cnn_history['train_loss'])}
- Final train loss: {cnn_history['train_loss'][-1]:.4f}
- Final val loss: {cnn_history['val_loss'][-1]:.4f}
- Best val acc: {max(cnn_history['val_acc']):.4f}

7. GENERAL ASSESSMENT

Highest Accuracy: {max(comparison_df['Test Accuracy'])*100:.2f}% ({comparison_df.loc[comparison_df['Test Accuracy'].idxmax(), 'Model']})
Highest F1-Score: {max(comparison_df['Macro-F1']):.4f} ({comparison_df.loc[comparison_df['Macro-F1'].idxmax(), 'Model']})
Highest Training: {min(comparison_df['Training Time (s)']):.2f}s ({comparison_df.loc[comparison_df['Training Time (s)'].idxmin(), 'Model']})
Highest Latency: {min(comparison_df['Latency (ms)']):.2f}ms ({comparison_df.loc[comparison_df['Latency (ms)'].idxmin(), 'Model']})

8. DEVELOPMENT SUMMARY

Improvements made in this version:
✓ Bidirectional LSTM - Çift yönlü sequence processing
✓ Self-Attention - Önemli time step'lere fokus
✓ Residual Connections - Daha derin ağlar, gradient flow
✓ SE Attention (CNN) - Channel-wise attention
✓ Multi-scale Convolutions - Farklı temporal patterns
✓ Label Smoothing - Overconfident predictions engelleme
✓ Data Augmentation - Daha robust training
✓ Learning Rate Scheduling - Optimal convergence
✓ Gradient Clipping - Stable training

9. NEXT STEP: STAGE 5 - COMPARING ALL MODELS - Traditional ML (RF, XGBoost, AdaBoost)
- Improved Deep Learning (LSTM, CNN)
- Comprehensive performance analysis
- Selecting the best model

{'='*80}
Tarih: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

print(report)

# Save report
report_path = Path(config.RESULTS_FOLDER) / 'deep_learning_report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(report)
print(f"\n✓ Report Saved: {report_path}")

# ============================================================================
# 9. Summary
# ============================================================================

print("\n" + "=" * 80)
print("STAGE 4 COMPLETE! ✅")
print("=" * 80)

print(f"\n📂 Created files:")
print(f"\nModels (models/):")
print(f"  ✓ lstm_model.pth")
print(f"  ✓ cnn_model.pth")
print(f"  ✓ lstm_metrics.json")
print(f"  ✓ cnn_metrics.json")

print(f"\nResults (results/deep_learning/):")
print(f"  ✓ training_history.png")
print(f"  ✓ lstm_confusion_matrix.png")
print(f"  ✓ cnn_confusion_matrix.png")
print(f"  ✓ dl_model_comparison.csv")
print(f"  ✓ deep_learning_report.txt")

print("\n🏆 Best Deep Learning Model:")
best_model = comparison_df.loc[comparison_df['Test Accuracy'].idxmax(), 'Model']
best_acc = comparison_df.loc[comparison_df['Test Accuracy'].idxmax(), 'Test Accuracy']
best_f1 = comparison_df.loc[comparison_df['Test Accuracy'].idxmax(), 'Macro-F1']
best_latency = comparison_df.loc[comparison_df['Test Accuracy'].idxmax(), 'Latency (ms)']

print(f"  Model: {best_model}")
print(f"  Accuracy: {best_acc*100:.2f}%")
print(f"  Macro-F1: {best_f1:.4f}")
print(f"  Latency: {best_latency:.2f}ms")

print("\n🚀 Next step: STEP 5 - COMPARING ALL MODELS")
print("   (RF, XGBoost, AdaBoost, Improved LSTM, Improved CNN)")
print("\n" + "=" * 80)