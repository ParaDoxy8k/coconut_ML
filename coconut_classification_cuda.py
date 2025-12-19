"""
Coconut Classification using Transfer Learning with CUDA
- DenseNet121
- EfficientNet_B3

Dataset Structure (แบ่งไว้แล้ว):
coconut_dataset/
├── train/
│   ├── suitable/
│   └── un_suitable/
└── test/
    ├── suitable/
    └── un_suitable/

Requirements:
pip install torch torchvision matplotlib scikit-learn seaborn pandas numpy tqdm

"""

import os
import time
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.models import (
    densenet121, DenseNet121_Weights,
    efficientnet_b3, EfficientNet_B3_Weights
)

from sklearn.metrics import (
    confusion_matrix, 
    classification_report, 
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# =====================================================
# CUDA Configuration
# =====================================================
def setup_cuda():
    """Setup and verify CUDA"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"✓ CUDA is available!")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA Version: {torch.version.cuda}")
        print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        # Optimize CUDA
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.enabled = True
    else:
        device = torch.device('cpu')
        print("✗ CUDA not available, using CPU")
    
    return device


# =====================================================
# Configuration - Optimized for 16GB GPU
# =====================================================
class Config:
    # Dataset paths - แบ่ง train/test ไว้แล้ว
    DATA_DIR = './dataset_origin'
    TRAIN_DIR = './dataset_origintrain'
    TEST_DIR = './dataset_origin/test'
    
    # Model parameters
    NUM_CLASSES = 2
    CLASS_NAMES = ['suitable', 'un_suitable']
    
    # ============================================
    # Training parameters - Optimized for 16GB GPU
    # ============================================
    BATCH_SIZE = 64           # เพิ่มจาก 32 เป็น 64 (GPU 16GB รองรับได้สบาย)
    NUM_EPOCHS = 50           # เพิ่มจาก 30 เป็น 50 เพื่อ accuracy ดีขึ้น
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 0.01       # L2 regularization
    
    # Validation split from training data
    VAL_RATIO = 0.15  # แบ่ง 15% จาก train เป็น validation
    
    # ============================================
    # Image parameters - ใช้ขนาดใหญ่ขึ้นได้
    # ============================================
    IMG_SIZE = 224            # DenseNet121
    IMG_SIZE_EFFICIENT = 320  # EfficientNet_B3 (เพิ่มจาก 300 เป็น 320)
    
    # Device - จะถูกตั้งค่าใน main()
    DEVICE = None
    
    # Random seed
    SEED = 42
    
    # Output directory
    OUTPUT_DIR = './results'
    
    # ============================================
    # DataLoader - Windows Compatible
    # ============================================
    NUM_WORKERS = 0           # ใช้ 0 สำหรับ Windows เพื่อหลีกเลี่ยง multiprocessing error
                              # ถ้าใช้ Linux/Mac สามารถเปลี่ยนเป็น 4-8 ได้


# Set random seeds
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

set_seed(Config.SEED)

# Create output directory
os.makedirs(Config.OUTPUT_DIR, exist_ok=True)


# =====================================================
# Custom Dataset Class (ต้องอยู่ระดับ global สำหรับ Windows)
# =====================================================
class ValidationDataset(torch.utils.data.Dataset):
    """Wrapper dataset for validation with different transform"""
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform
        
    def __getitem__(self, idx):
        # Get original image path and label
        original_dataset = self.subset.dataset
        original_idx = self.subset.indices[idx]
        img_path, label = original_dataset.samples[original_idx]
        
        # Load and transform image
        from PIL import Image
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label
    
    def __len__(self):
        return len(self.subset)


# =====================================================
# Data Transforms
# =====================================================
def get_transforms(img_size):
    """Get data transforms for training and validation/test"""
    
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, test_transform


# =====================================================
# Dataset Preparation (แบ่ง train/test ไว้แล้ว)
# =====================================================
def prepare_datasets(train_dir, test_dir, img_size, val_ratio=0.15, batch_size=32, num_workers=0):
    """
    Prepare datasets from pre-split train/test folders
    
    Structure:
    train_dir/
        ├── suitable/
        └── un_suitable/
    test_dir/
        ├── suitable/
        └── un_suitable/
    
    Note: num_workers=0 เพื่อหลีกเลี่ยงปัญหา multiprocessing บน Windows
    """
    
    train_transform, test_transform = get_transforms(img_size)
    
    # Load training dataset
    full_train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    
    # Split training into train and validation
    total_train = len(full_train_dataset)
    val_size = int(val_ratio * total_train)
    train_size = total_train - val_size
    
    train_dataset, val_dataset = random_split(
        full_train_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(Config.SEED)
    )
    
    # Validation uses test transform (no augmentation) - ใช้ global class
    val_dataset_wrapped = ValidationDataset(val_dataset, test_transform)
    
    # Load test dataset
    test_dataset = datasets.ImageFolder(test_dir, transform=test_transform)
    
    # Print dataset info
    print(f"\n{'='*50}")
    print("Dataset Information:")
    print(f"{'='*50}")
    print(f"Training samples:   {train_size}")
    print(f"Validation samples: {val_size}")
    print(f"Test samples:       {len(test_dataset)}")
    print(f"Classes: {full_train_dataset.classes}")
    print(f"{'='*50}\n")
    
    # Create DataLoaders
    # สำหรับ Windows: ใช้ num_workers=0 เพื่อหลีกเลี่ยงปัญหา multiprocessing
    pin_memory = torch.cuda.is_available()
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset_wrapped, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    return train_loader, val_loader, test_loader, full_train_dataset.classes


# =====================================================
# Model Definitions with CUDA
# =====================================================
class CoconutClassifier:
    """Base class for coconut classification models with CUDA support"""
    
    def __init__(self, model_name, device, num_classes=2):
        self.model_name = model_name
        self.num_classes = num_classes
        self.device = device
        self.model = None
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': []
        }
        
    def build_model(self):
        raise NotImplementedError
    
    def train_epoch(self, train_loader, criterion, optimizer, scaler=None):
        """Train for one epoch with mixed precision"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc='Training', leave=False)
        
        for images, labels in pbar:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            
            # Mixed precision training
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{correct/total:.4f}'
            })
        
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        return epoch_loss, epoch_acc
    
    def validate(self, val_loader, criterion):
        """Validate the model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                
                running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        return epoch_loss, epoch_acc
    
    def train(self, train_loader, val_loader, num_epochs=30, lr=0.001):
        """Full training loop with CUDA optimization"""
        print(f"\n{'='*60}")
        print(f"Training {self.model_name}")
        print(f"{'='*60}")
        print(f"Device: {self.device}")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=Config.WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
        
        # Mixed precision scaler
        scaler = torch.cuda.amp.GradScaler() if self.device.type == 'cuda' else None
        
        best_val_acc = 0.0
        best_model_wts = copy.deepcopy(self.model.state_dict())
        
        # CUDA synchronization for accurate timing
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        start_time = time.time()
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 40)
            
            # Training
            train_loss, train_acc = self.train_epoch(
                train_loader, criterion, optimizer, scaler
            )
            
            # Validation
            val_loss, val_acc = self.validate(val_loader, criterion)
            
            # Update scheduler
            scheduler.step()
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
            print(f"Learning Rate: {current_lr:.6f}")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_wts = copy.deepcopy(self.model.state_dict())
                print(f">>> New best model! Val Acc: {val_acc:.4f}")
        
        # CUDA synchronization for accurate timing
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        end_time = time.time()
        training_time = end_time - start_time
        
        # Load best weights
        self.model.load_state_dict(best_model_wts)
        
        print(f"\n{'='*50}")
        print(f"Training completed in {training_time:.2f} seconds")
        print(f"Best Validation Accuracy: {best_val_acc:.4f}")
        print(f"{'='*50}")
        
        return training_time, best_val_acc
    
    def evaluate(self, test_loader, class_names):
        """Evaluate on test set"""
        self.model.eval()
        all_preds = []
        all_labels = []
        
        # CUDA synchronization for accurate timing
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        inference_start = time.time()
        
        with torch.no_grad():
            for images, labels in tqdm(test_loader, desc='Testing'):
                images = images.to(self.device, non_blocking=True)
                
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                
                _, predicted = torch.max(outputs.data, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        inference_time = time.time() - inference_start
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        precision = precision_score(all_labels, all_preds, average='weighted')
        recall = recall_score(all_labels, all_preds, average='weighted')
        f1 = f1_score(all_labels, all_preds, average='weighted')
        
        # Confusion Matrix
        cm = confusion_matrix(all_labels, all_preds)
        
        # Classification Report
        report = classification_report(all_labels, all_preds, target_names=class_names)
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'classification_report': report,
            'inference_time': inference_time,
            'predictions': all_preds,
            'labels': all_labels
        }
        
        return results


class DenseNet121Classifier(CoconutClassifier):
    """DenseNet121 Transfer Learning Model"""
    
    def __init__(self, device, num_classes=2):
        super().__init__('DenseNet121', device, num_classes)
        self.build_model()
        
    def build_model(self):
        # Load pretrained DenseNet121
        self.model = densenet121(weights=DenseNet121_Weights.DEFAULT)
        
        # Freeze early layers
        for param in list(self.model.parameters())[:-30]:
            param.requires_grad = False
        
        # Modify classifier
        num_features = self.model.classifier.in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Linear(256, self.num_classes)
        )
        
        # Move to GPU
        self.model = self.model.to(self.device)
        
        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"\n{self.model_name} Model Info:")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Device: {self.device}")


class EfficientNetB3Classifier(CoconutClassifier):
    """EfficientNet_B3 Transfer Learning Model"""
    
    def __init__(self, device, num_classes=2):
        super().__init__('EfficientNet_B3', device, num_classes)
        self.build_model()
        
    def build_model(self):
        # Load pretrained EfficientNet_B3
        self.model = efficientnet_b3(weights=EfficientNet_B3_Weights.DEFAULT)
        
        # Freeze early layers
        for param in list(self.model.parameters())[:-40]:
            param.requires_grad = False
        
        # Modify classifier
        num_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(num_features, 512),
            nn.SiLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.SiLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Linear(256, self.num_classes)
        )
        
        # Move to GPU
        self.model = self.model.to(self.device)
        
        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"\n{self.model_name} Model Info:")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Device: {self.device}")


# =====================================================
# Visualization Functions
# =====================================================
def plot_confusion_matrix(cm, class_names, model_name, save_path=None):
    """Plot confusion matrix"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={'size': 16})
    plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_learning_curves(history, model_name, save_path=None):
    """Plot learning curves"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss curve
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0].set_title(f'Loss Curve - {model_name}', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy curve
    axes[1].plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    axes[1].plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    axes[1].set_title(f'Accuracy Curve - {model_name}', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1.05])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_comparison(results_dict, times_dict, save_path=None):
    """Plot comparison of both models"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    models = list(results_dict.keys())
    colors = ['#2ecc71', '#3498db']
    
    # Accuracy comparison
    accuracies = [results_dict[m]['accuracy'] * 100 for m in models]
    bars1 = axes[0, 0].bar(models, accuracies, color=colors)
    axes[0, 0].set_title('Accuracy Comparison', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Accuracy (%)')
    axes[0, 0].set_ylim([0, 105])
    axes[0, 0].axhline(y=90, color='red', linestyle='--', linewidth=2, label='90% target')
    for bar, val in zip(bars1, accuracies):
        axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       f'{val:.2f}%', ha='center', fontsize=11, fontweight='bold')
    axes[0, 0].legend()
    
    # F1-Score comparison
    f1_scores = [results_dict[m]['f1_score'] * 100 for m in models]
    bars2 = axes[0, 1].bar(models, f1_scores, color=colors)
    axes[0, 1].set_title('F1-Score Comparison', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('F1-Score (%)')
    axes[0, 1].set_ylim([0, 105])
    for bar, val in zip(bars2, f1_scores):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       f'{val:.2f}%', ha='center', fontsize=11, fontweight='bold')
    
    # Training time comparison
    training_times = [times_dict[m]['training_time'] for m in models]
    bars3 = axes[1, 0].bar(models, training_times, color=colors)
    axes[1, 0].set_title('Training Time Comparison', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Time (seconds)')
    for bar, val in zip(bars3, training_times):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       f'{val:.1f}s', ha='center', fontsize=11)
    
    # Inference time comparison
    inference_times = [times_dict[m]['inference_time'] for m in models]
    bars4 = axes[1, 1].bar(models, inference_times, color=colors)
    axes[1, 1].set_title('Inference Time Comparison', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('Time (seconds)')
    for bar, val in zip(bars4, inference_times):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{val:.3f}s', ha='center', fontsize=11)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def create_summary_table(results_dict, times_dict):
    """Create summary table"""
    data = []
    
    for model in results_dict.keys():
        row = {
            'Model': model,
            'Accuracy (%)': f"{results_dict[model]['accuracy']*100:.2f}",
            'Precision (%)': f"{results_dict[model]['precision']*100:.2f}",
            'Recall (%)': f"{results_dict[model]['recall']*100:.2f}",
            'F1-Score (%)': f"{results_dict[model]['f1_score']*100:.2f}",
            'Training Time (s)': f"{times_dict[model]['training_time']:.2f}",
            'Inference Time (s)': f"{times_dict[model]['inference_time']:.4f}",
            'Target Met (>=90%)': '✓' if results_dict[model]['accuracy'] >= 0.9 else '✗'
        }
        data.append(row)
    
    return pd.DataFrame(data)


# =====================================================
# Main Function
# =====================================================
def main():
    """Main training and evaluation pipeline"""
    
    print("="*70)
    print("COCONUT CLASSIFICATION WITH CUDA")
    print("DenseNet121 & EfficientNet_B3")
    print("="*70)
    
    # Setup CUDA
    device = setup_cuda()
    Config.DEVICE = device
    
    # Check dataset directories
    if not os.path.exists(Config.TRAIN_DIR):
        print(f"\n❌ Error: Training directory not found: {Config.TRAIN_DIR}")
        print("\nPlease create the following structure:")
        print(f"  {Config.DATA_DIR}/")
        print(f"    ├── train/")
        print(f"    │   ├── suitable/")
        print(f"    │   └── un_suitable/")
        print(f"    └── test/")
        print(f"        ├── suitable/")
        print(f"        └── un_suitable/")
        return None, None, None
    
    if not os.path.exists(Config.TEST_DIR):
        print(f"\n❌ Error: Test directory not found: {Config.TEST_DIR}")
        return None, None, None
    
    # Storage for results
    all_results = {}
    all_times = {}
    all_histories = {}
    
    # ==========================================
    # 1. DenseNet121
    # ==========================================
    print("\n" + "="*70)
    print("1. TRAINING DenseNet121")
    print("="*70)
    
    # Prepare data
    train_loader, val_loader, test_loader, class_names = prepare_datasets(
        Config.TRAIN_DIR, Config.TEST_DIR, Config.IMG_SIZE,
        val_ratio=Config.VAL_RATIO, batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS
    )
    
    # Initialize model
    densenet = DenseNet121Classifier(device, Config.NUM_CLASSES)
    
    # Train
    training_time, best_val_acc = densenet.train(
        train_loader, val_loader,
        num_epochs=Config.NUM_EPOCHS,
        lr=Config.LEARNING_RATE
    )
    
    # Evaluate
    results = densenet.evaluate(test_loader, class_names)
    
    # Store results
    all_results['DenseNet121'] = results
    all_times['DenseNet121'] = {
        'training_time': training_time,
        'inference_time': results['inference_time']
    }
    all_histories['DenseNet121'] = densenet.history
    
    # Print results
    print(f"\n{'='*50}")
    print("DenseNet121 Test Results:")
    print(f"{'='*50}")
    print(f"Accuracy:  {results['accuracy']*100:.2f}%")
    print(f"Precision: {results['precision']*100:.2f}%")
    print(f"Recall:    {results['recall']*100:.2f}%")
    print(f"F1-Score:  {results['f1_score']*100:.2f}%")
    print(f"\nClassification Report:\n{results['classification_report']}")
    
    # Plot
    plot_confusion_matrix(
        results['confusion_matrix'], class_names, 'DenseNet121',
        os.path.join(Config.OUTPUT_DIR, 'densenet121_confusion_matrix.png')
    )
    plot_learning_curves(
        densenet.history, 'DenseNet121',
        os.path.join(Config.OUTPUT_DIR, 'densenet121_learning_curves.png')
    )
    
    # Save model
    torch.save(densenet.model.state_dict(),
               os.path.join(Config.OUTPUT_DIR, 'densenet121_best.pth'))
    
    # Clear GPU memory
    del densenet
    torch.cuda.empty_cache()
    
    # ==========================================
    # 2. EfficientNet_B3
    # ==========================================
    print("\n" + "="*70)
    print("2. TRAINING EfficientNet_B3")
    print("="*70)
    
    # Prepare data with larger image size
    train_loader, val_loader, test_loader, class_names = prepare_datasets(
        Config.TRAIN_DIR, Config.TEST_DIR, Config.IMG_SIZE_EFFICIENT,
        val_ratio=Config.VAL_RATIO, batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS
    )
    
    # Initialize model
    efficientnet = EfficientNetB3Classifier(device, Config.NUM_CLASSES)
    
    # Train
    training_time, best_val_acc = efficientnet.train(
        train_loader, val_loader,
        num_epochs=Config.NUM_EPOCHS,
        lr=Config.LEARNING_RATE
    )
    
    # Evaluate
    results = efficientnet.evaluate(test_loader, class_names)
    
    # Store results
    all_results['EfficientNet_B3'] = results
    all_times['EfficientNet_B3'] = {
        'training_time': training_time,
        'inference_time': results['inference_time']
    }
    all_histories['EfficientNet_B3'] = efficientnet.history
    
    # Print results
    print(f"\n{'='*50}")
    print("EfficientNet_B3 Test Results:")
    print(f"{'='*50}")
    print(f"Accuracy:  {results['accuracy']*100:.2f}%")
    print(f"Precision: {results['precision']*100:.2f}%")
    print(f"Recall:    {results['recall']*100:.2f}%")
    print(f"F1-Score:  {results['f1_score']*100:.2f}%")
    print(f"\nClassification Report:\n{results['classification_report']}")
    
    # Plot
    plot_confusion_matrix(
        results['confusion_matrix'], class_names, 'EfficientNet_B3',
        os.path.join(Config.OUTPUT_DIR, 'efficientnet_b3_confusion_matrix.png')
    )
    plot_learning_curves(
        efficientnet.history, 'EfficientNet_B3',
        os.path.join(Config.OUTPUT_DIR, 'efficientnet_b3_learning_curves.png')
    )
    
    # Save model
    torch.save(efficientnet.model.state_dict(),
               os.path.join(Config.OUTPUT_DIR, 'efficientnet_b3_best.pth'))
    
    # ==========================================
    # 3. Comparison Summary
    # ==========================================
    print("\n" + "="*70)
    print("COMPARISON SUMMARY")
    print("="*70)
    
    # Summary table
    summary_df = create_summary_table(all_results, all_times)
    print("\n" + summary_df.to_string(index=False))
    
    # Save to CSV
    summary_df.to_csv(os.path.join(Config.OUTPUT_DIR, 'comparison_summary.csv'), index=False)
    
    # Plot comparison
    plot_comparison(
        all_results, all_times,
        os.path.join(Config.OUTPUT_DIR, 'models_comparison.png')
    )
    
    # Best model
    best_model = max(all_results.keys(), key=lambda x: all_results[x]['accuracy'])
    best_accuracy = all_results[best_model]['accuracy'] * 100
    
    print(f"\n{'='*70}")
    print(f"BEST MODEL: {best_model}")
    print(f"ACCURACY: {best_accuracy:.2f}%")
    if best_accuracy >= 90:
        print("✓ TARGET 90% ACHIEVED!")
    else:
        print("✗ Target 90% not achieved yet")
    print(f"{'='*70}")
    
    return all_results, all_times, all_histories


# =====================================================
# Run
# =====================================================
if __name__ == '__main__':
    results, times, histories = main()
    
    if results:
        print("\n" + "="*70)
        print("TRAINING COMPLETED!")
        print(f"All results saved to: {Config.OUTPUT_DIR}")
        print("="*70)
        
        # GPU memory summary
        if torch.cuda.is_available():
            print(f"\nGPU Memory Summary:")
            print(f"  Allocated: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
            print(f"  Max Allocated: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")
