"""
Coconut Classification using Xception (PyTorch)
แปลงจาก Keras ที่ได้ val_accuracy: 93.14%

Original Keras Config:
- IMAGE_SIZE = (128, 128)
- BATCH_SIZE = 64
- epochs = 50
- Fine-tuning: layers[:-30] frozen
- Dropout(0.4)
- Dense(1, sigmoid)
- Adam(lr=1e-4)
- binary_crossentropy

Requirements:
pip install torch torchvision timm matplotlib scikit-learn seaborn pandas numpy tqdm
"""

import os
import time
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
import timm

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


# =====================================================
# Configuration - Match Keras Exactly
# =====================================================
PATH = './dataset_origin'  
IMAGE_SIZE = (128, 128)  # ตรงกับ Keras
BATCH_SIZE = 64          # ตรงกับ Keras
EPOCHS = 50              # ตรงกับ Keras
LEARNING_RATE = 1e-4     # ตรงกับ Keras
CLASS_NAMES = ['suitable', 'un_suitable']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUTPUT_DIR = './results_xception_2'
NUM_WORKERS = 0  # Windows compatible

# Early Stopping
PATIENCE = 10            # หยุดถ้าไม่ดีขึ้น 10 epochs ติดต่อกัน
MIN_DELTA = 0.001        # ต้องดีขึ้นอย่างน้อย 0.1%

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Seed
torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = True


# =====================================================
# Data Transforms - Optimized for Color-based Classification
# =====================================================
def get_transforms():
    """
    สำหรับแยกสีเขียว vs น้ำตาล:
    - ✅ ใช้ brightness, contrast, saturation (เล็กน้อย)
    - ❌ ไม่ใช้ hue (เพราะสีคือ feature หลัก)
    """
    train_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.RandomRotation(20),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),
            scale=(0.9, 1.1),
            shear=10
        ),
        transforms.RandomHorizontalFlip(0.5),
        # ✅ ColorJitter แบบไม่มี hue - เพิ่มความหลากหลายโดยไม่เปลี่ยนสี
        transforms.ColorJitter(
            brightness=0.2,    # ปรับความสว่าง ±20%
            contrast=0.2,      # ปรับ contrast ±20%
            saturation=0.1,    # ปรับความอิ่มตัว ±10%
            hue=0              # ❌ ไม่เปลี่ยน hue เพราะสีสำคัญ!
        ),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    return train_transform, test_transform


# =====================================================
# Data Loaders
# =====================================================
def get_data_loaders():
    train_transform, test_transform = get_transforms()
    
    train_dataset = datasets.ImageFolder(
        os.path.join(PATH, 'train'), 
        transform=train_transform
    )
    test_dataset = datasets.ImageFolder(
        os.path.join(PATH, 'test'), 
        transform=test_transform
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True,
        num_workers=NUM_WORKERS, 
        pin_memory=True,
        drop_last=True
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False,
        num_workers=NUM_WORKERS, 
        pin_memory=True
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Classes: {train_dataset.classes}")
    
    return train_loader, test_loader, test_dataset


# =====================================================
# Model - Match Keras Exactly
# =====================================================
def build_xception_model():
    """
    Match Keras:
    base = Xception(input_shape=(*IMAGE_SIZE, 3), include_top=False, weights='imagenet')
    base.trainable = True
    for layer in base.layers[:-30]: layer.trainable = False
    
    Sequential([
        base,
        GlobalAveragePooling2D(),
        Dropout(0.4),
        Dense(1, activation='sigmoid')
    ])
    """
    
    class XceptionModel(nn.Module):
        def __init__(self):
            super().__init__()
            
            # Load Xception (include_top=False equivalent)
            self.base = timm.create_model('xception', pretrained=True, num_classes=0)
            
            # Fine-tuning: freeze all except last 30 layers
            params = list(self.base.named_parameters())
            for name, param in params[:-30]:
                param.requires_grad = False
            
            # Classifier head
            self.classifier = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(self.base.num_features, 1)  # 2048 -> 1
            )
        
        def forward(self, x):
            x = self.base(x)
            x = self.classifier(x)
            return x
    
    model = XceptionModel()
    
    # Print summary
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print("\n" + "="*60)
    print("Model: Xception (PyTorch - Match Keras)")
    print("="*60)
    print(f"Total params: {total:,}")
    print(f"Trainable params: {trainable:,}")
    print(f"Non-trainable params: {total - trainable:,}")
    print("="*60)
    
    return model.to(DEVICE)


# =====================================================
# TimeHistory Callback - Match Keras
# =====================================================
class TimeHistory:
    def __init__(self):
        self.times = []
        self.epoch_start = 0
    
    def on_epoch_begin(self):
        self.epoch_start = time.time()
    
    def on_epoch_end(self):
        self.times.append(time.time() - self.epoch_start)


# =====================================================
# Early Stopping Callback
# =====================================================
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001, mode='max'):
        """
        patience: จำนวน epochs ที่รอถ้าไม่ดีขึ้น
        min_delta: ค่าต่ำสุดที่ถือว่า "ดีขึ้น"
        mode: 'max' สำหรับ accuracy, 'min' สำหรับ loss
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
    
    def __call__(self, score, epoch):
        if self.mode == 'max':
            is_better = self.best_score is None or score > self.best_score + self.min_delta
        else:
            is_better = self.best_score is None or score < self.best_score - self.min_delta
        
        if is_better:
            self.best_score = score
            self.counter = 0
            self.best_epoch = epoch
            return True  # New best
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False  # Not improved


# =====================================================
# Training - Match Keras model.fit() + Early Stopping
# =====================================================
def train_model(model, train_loader, test_loader):
    """
    Match Keras:
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    model.fit(train_generator, epochs=50, validation_data=test_generator)
    + Early Stopping
    """
    
    criterion = nn.BCEWithLogitsLoss()  # binary_crossentropy
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE
    )
    
    scaler = torch.cuda.amp.GradScaler() if DEVICE.type == 'cuda' else None
    time_callback = TimeHistory()
    early_stopping = EarlyStopping(patience=PATIENCE, min_delta=MIN_DELTA, mode='max')
    
    history = {
        'accuracy': [],
        'val_accuracy': [],
        'loss': [],
        'val_loss': []
    }
    
    best_model_wts = copy.deepcopy(model.state_dict())
    
    print(f"\nStarting Training Phase...")
    print(f"Device: {DEVICE}")
    print(f"Epochs: {EPOCHS}, Batch Size: {BATCH_SIZE}, LR: {LEARNING_RATE}")
    print(f"Early Stopping: patience={PATIENCE}, min_delta={MIN_DELTA}")
    print()
    
    start_wall_time = time.time()
    
    for epoch in range(EPOCHS):
        time_callback.on_epoch_begin()
        
        # ==================== Training ====================
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS}', leave=False)
        for imgs, labels in pbar:
            imgs = imgs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True).float().unsqueeze(1)
            
            optimizer.zero_grad(set_to_none=True)
            
            if scaler:
                with torch.cuda.amp.autocast():
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            
            train_loss += loss.item() * imgs.size(0)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            train_correct += (preds == labels).sum().item()
            train_total += imgs.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        train_loss /= train_total
        train_acc = train_correct / train_total
        
        # ==================== Validation ====================
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs = imgs.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True).float().unsqueeze(1)
                
                if scaler:
                    with torch.cuda.amp.autocast():
                        outputs = model(imgs)
                        loss = criterion(outputs, labels)
                else:
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)
                
                val_loss += loss.item() * imgs.size(0)
                preds = (torch.sigmoid(outputs) > 0.5).float()
                val_correct += (preds == labels).sum().item()
                val_total += imgs.size(0)
        
        val_loss /= val_total
        val_acc = val_correct / val_total
        
        time_callback.on_epoch_end()
        
        # Save history
        history['accuracy'].append(train_acc)
        history['val_accuracy'].append(val_acc)
        history['loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        # Early Stopping check
        is_best = early_stopping(val_acc, epoch + 1)
        
        if is_best:
            best_model_wts = copy.deepcopy(model.state_dict())
            status = "🎯 Best!"
        else:
            status = f"({early_stopping.counter}/{PATIENCE})"
        
        # Print like Keras
        print(f"Epoch {epoch+1}/{EPOCHS} - "
              f"loss: {train_loss:.4f} - accuracy: {train_acc:.4f} - "
              f"val_loss: {val_loss:.4f} - val_accuracy: {val_acc:.4f} - "
              f"time: {time_callback.times[-1]:.1f}s - {status}")
        
        # Early Stopping
        if early_stopping.early_stop:
            print(f"\n⚠️ Early stopping at epoch {epoch+1}!")
            print(f"   Best epoch was {early_stopping.best_epoch} with val_accuracy: {early_stopping.best_score:.4f}")
            break
    
    total_wall_time = time.time() - start_wall_time
    
    # Load best weights
    model.load_state_dict(best_model_wts)
    print(f"\n✅ Loaded best model from epoch {early_stopping.best_epoch}")
    
    return model, history, time_callback, total_wall_time


# =====================================================
# Analysis Report - Match Keras
# =====================================================
def show_analysis_report(model, test_loader, test_dataset, history, time_cb, total_time):
    """Match Keras show_analysis_report()"""
    
    # 1. Prediction
    model.eval()
    y_pred, y_true = [], []
    
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(DEVICE)
            outputs = model(imgs)
            preds = (torch.sigmoid(outputs) > 0.5).long().squeeze()
            y_pred.extend(preds.cpu().numpy())
            y_true.extend(labels.numpy())
    
    y_pred = np.array(y_pred)
    y_true = np.array(y_true)
    
    # 2. Accuracy & Loss Graphs
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['accuracy'], label='Training Accuracy')
    plt.plot(history['val_accuracy'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy (Fine-Tuning)')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(history['loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss (Fine-Tuning)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'accuracy_loss.png'), dpi=300)
    plt.show()
    
    # 3. Running Time per Epoch
    plt.figure(figsize=(10, 5))
    epochs = range(1, len(time_cb.times) + 1)
    plt.bar(epochs, time_cb.times, color='skyblue', alpha=0.7, label='Time per Epoch')
    plt.plot(epochs, time_cb.times, color='red', marker='o', label='Time Trend')
    for i, v in enumerate(time_cb.times):
        plt.text(i+1, v + 0.5, f"{v:.1f}", ha='center', fontsize=8)
    plt.title('Running Time per Epoch (Time Complexity Visualization)')
    plt.xlabel('Epoch')
    plt.ylabel('Time (seconds)')
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_DIR, 'time_per_epoch.png'), dpi=300)
    plt.show()
    
    # 4. Confusion Matrix
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                annot_kws={'size': 16})
    plt.title('Confusion Matrix (Count)')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=300)
    plt.show()
    
    # 5. Classification Report
    print("\n" + "="*50)
    print("Classification Report")
    print("="*50)
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    
    # 6. Time Analysis
    avg_time = np.mean(time_cb.times)
    stable_time = np.mean(time_cb.times[1:]) if len(time_cb.times) > 1 else avg_time
    
    print("\n" + "="*50)
    print("Running Time Analysis (Fine-Tuning Phase)")
    print("="*50)
    print(f"Total Epochs Processed: {len(time_cb.times)}")
    print(f"Total Running Time:     {total_time:.0f} seconds ({total_time/60:.2f} minutes)")
    print(f"Average Time per Epoch: {avg_time:.2f} seconds")
    print(f"Stable Time (Ep 2-50):  {stable_time:.2f} seconds/epoch")
    print("="*50)
    
    # Final accuracy
    final_acc = accuracy_score(y_true, y_pred)
    print(f"\n🎯 Final Test Accuracy: {final_acc*100:.2f}%")
    
    if final_acc >= 0.93:
        print("🎉🎉🎉 93%+ ACHIEVED! (Match Keras) 🎉🎉🎉")
    elif final_acc >= 0.90:
        print("✅ 90%+ ACHIEVED!")
    
    return y_true, y_pred


# =====================================================
# Main
# =====================================================
def main():
    print("="*60)
    print("🥥 COCONUT CLASSIFICATION - XCEPTION (PyTorch)")
    print("   Converted from Keras (93.14% accuracy)")
    print("="*60)
    
    # Check CUDA
    if torch.cuda.is_available():
        print(f"\n✓ CUDA: {torch.cuda.get_device_name(0)}")
    else:
        print("\n✗ Using CPU")
    
    # Load data
    train_loader, test_loader, test_dataset = get_data_loaders()
    
    # Build model
    model = build_xception_model()
    
    # Train
    model, history, time_callback, total_wall_time = train_model(
        model, train_loader, test_loader
    )
    
    # Analysis
    show_analysis_report(
        model, test_loader, test_dataset, 
        history, time_callback, total_wall_time
    )
    
    # Save model
    save_path = os.path.join(OUTPUT_DIR, 'model_xception_pytorch.pth')
    torch.save(model.state_dict(), save_path)
    print(f"\n✅ Model saved: {save_path}")
    
    file_size = os.path.getsize(save_path) / (1024 * 1024)
    print(f"📦 Model File Size: {file_size:.2f} MB")
    
    return model, history


if __name__ == '__main__':
    model, history = main()