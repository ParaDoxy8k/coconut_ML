"""
Coconut Classification using EfficientNet_B3 (Transfer Learning)
Maximum Accuracy Mode with CUDA Support

Dataset Structure:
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
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights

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
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.enabled = True
    else:
        device = torch.device('cpu')
        print("✗ CUDA not available, using CPU")
    return device


# =====================================================
# Configuration - Maximum Accuracy
# =====================================================
class Config:
    # Dataset paths
    DATA_DIR = './dataset_origin'
    TRAIN_DIR = './dataset_origin/train'
    TEST_DIR = './dataset_origin/test'
    
    # Model parameters
    NUM_CLASSES = 2
    CLASS_NAMES = ['suitable', 'un_suitable']
    
    # Training parameters - Maximum Accuracy
    BATCH_SIZE = 32
    NUM_EPOCHS = 50
    LEARNING_RATE = 0.0001
    WEIGHT_DECAY = 0.005
    LABEL_SMOOTHING = 0.1
    
    # Early Stopping
    PATIENCE = 10
    
    # Validation split
    VAL_RATIO = 0.15
    
    # Image parameters - EfficientNet_B3 ใช้ 380x380
    IMG_SIZE = 380
    
    # Device
    DEVICE = None
    
    # Random seed
    SEED = 42
    
    # Output directory
    OUTPUT_DIR = './results_efficientnet'
    
    # DataLoader
    NUM_WORKERS = 0  # Windows compatible


# Set random seeds
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

set_seed(Config.SEED)
os.makedirs(Config.OUTPUT_DIR, exist_ok=True)


# =====================================================
# Custom Dataset Class
# =====================================================
class ValidationDataset(torch.utils.data.Dataset):
    """Wrapper dataset for validation with different transform"""
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform
        
    def __getitem__(self, idx):
        original_dataset = self.subset.dataset
        original_idx = self.subset.indices[idx]
        img_path, label = original_dataset.samples[original_idx]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label
    
    def __len__(self):
        return len(self.subset)


# =====================================================
# Data Transforms - Heavy Augmentation
# =====================================================
def get_transforms(img_size):
    """Get data transforms with heavy augmentation"""
    
    train_transform = transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2),
        transforms.RandomAffine(degrees=20, translate=(0.15, 0.15), scale=(0.8, 1.2), shear=10),
        transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.2))
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, test_transform


# =====================================================
# Dataset Preparation
# =====================================================
def prepare_datasets(train_dir, test_dir, img_size, val_ratio=0.15, batch_size=32, num_workers=0):
    """Prepare datasets from pre-split train/test folders"""
    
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
    
    # Validation uses test transform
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
    pin_memory = torch.cuda.is_available()
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                             num_workers=num_workers, pin_memory=pin_memory, drop_last=True)
    val_loader = DataLoader(val_dataset_wrapped, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory)
    
    return train_loader, val_loader, test_loader, full_train_dataset.classes


# =====================================================
# EfficientNet_B3 Model
# =====================================================
class EfficientNetB3Classifier:
    """EfficientNet_B3 Transfer Learning Model - Full Fine-tuning"""
    
    def __init__(self, device, num_classes=2):
        self.model_name = 'EfficientNet_B3'
        self.num_classes = num_classes
        self.device = device
        self.model = None
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'epoch_times': []  # เพิ่มสำหรับเก็บเวลาแต่ละ epoch
        }
        self.build_model()
    
    def build_model(self):
        # Load pretrained EfficientNet_B3
        self.model = efficientnet_b3(weights=EfficientNet_B3_Weights.DEFAULT)
        
        # Unfreeze all layers for full fine-tuning
        for param in self.model.parameters():
            param.requires_grad = True
        
        # Modify classifier
        num_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 1024),
            nn.SiLU(inplace=True),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.4),
            nn.Linear(1024, 512),
            nn.SiLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.SiLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Linear(256, self.num_classes)
        )
        
        self.model = self.model.to(self.device)
        
        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"\n{self.model_name} Model Info (Full Fine-tuning):")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Device: {self.device}")
    
    def train_epoch(self, train_loader, criterion, optimizer, scaler=None):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc='Training', leave=False)
        
        for images, labels in pbar:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            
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
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{correct/total:.4f}'})
        
        return running_loss / total, correct / total
    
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
        
        return running_loss / total, correct / total
    
    def train(self, train_loader, val_loader, num_epochs=100, lr=0.0001):
        """Full training loop with Early Stopping"""
        print(f"\n{'='*60}")
        print(f"Training {self.model_name} - Maximum Accuracy Mode")
        print(f"{'='*60}")
        print(f"Device: {self.device}")
        print(f"Epochs: {num_epochs}, LR: {lr}, Batch Size: {Config.BATCH_SIZE}")
        
        criterion = nn.CrossEntropyLoss(label_smoothing=Config.LABEL_SMOOTHING)
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=Config.WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
        scaler = torch.cuda.amp.GradScaler() if self.device.type == 'cuda' else None
        
        best_val_acc = 0.0
        best_model_wts = copy.deepcopy(self.model.state_dict())
        patience = Config.PATIENCE
        no_improve = 0
        
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        start_time = time.time()
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 40)
            
            # เริ่มจับเวลา epoch
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            epoch_start_time = time.time()
            
            train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer, scaler)
            val_loss, val_acc = self.validate(val_loader, criterion)
            scheduler.step()
            
            # สิ้นสุดการจับเวลา epoch
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            epoch_time = time.time() - epoch_start_time
            
            # บันทึก history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['epoch_times'].append(epoch_time)  # เก็บเวลา epoch
            
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
            print(f"Learning Rate: {current_lr:.6f}")
            print(f"Epoch Time: {epoch_time:.2f} seconds")  # แสดงเวลา epoch
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_wts = copy.deepcopy(self.model.state_dict())
                no_improve = 0
                print(f">>> New best model! Val Acc: {val_acc:.4f}")
            else:
                no_improve += 1
                print(f">>> No improvement for {no_improve}/{patience} epochs")
            
            if no_improve >= patience:
                print(f"\n{'='*50}")
                print(f"Early Stopping at epoch {epoch+1}!")
                print(f"{'='*50}")
                break
        
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        training_time = time.time() - start_time
        
        self.model.load_state_dict(best_model_wts)
        
        # แสดงสถิติเวลา
        avg_epoch_time = np.mean(self.history['epoch_times'])
        min_epoch_time = np.min(self.history['epoch_times'])
        max_epoch_time = np.max(self.history['epoch_times'])
        
        print(f"\n{'='*50}")
        print(f"Training completed in {training_time:.2f} seconds")
        print(f"Best Validation Accuracy: {best_val_acc:.4f}")
        print(f"{'='*50}")
        print(f"Epoch Time Statistics:")
        print(f"  Average: {avg_epoch_time:.2f}s")
        print(f"  Min: {min_epoch_time:.2f}s")
        print(f"  Max: {max_epoch_time:.2f}s")
        print(f"{'='*50}")
        
        return training_time, best_val_acc
    
    def evaluate(self, test_loader, class_names):
        """Evaluate on test set"""
        self.model.eval()
        all_preds = []
        all_labels = []
        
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
        
        results = {
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, average='weighted'),
            'recall': recall_score(all_labels, all_preds, average='weighted'),
            'f1_score': f1_score(all_labels, all_preds, average='weighted'),
            'confusion_matrix': confusion_matrix(all_labels, all_preds),
            'classification_report': classification_report(all_labels, all_preds, target_names=class_names),
            'inference_time': inference_time
        }
        
        return results


# =====================================================
# Visualization Functions
# =====================================================
def plot_confusion_matrix(cm, class_names, model_name, save_path=None):
    """Plot confusion matrix"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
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
    
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0].set_title(f'Loss Curve - {model_name}', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    axes[1].plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    axes[1].set_title(f'Accuracy Curve - {model_name}', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1.05])
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_time_per_epoch(epoch_times, model_name, save_path=None):
    """Plot running time per epoch (Time Complexity Visualization)"""
    plt.figure(figsize=(10, 5))
    epochs = range(1, len(epoch_times) + 1)
    
    # Bar chart for time per epoch
    bars = plt.bar(epochs, epoch_times, color='skyblue', alpha=0.7, label='Time per Epoch', edgecolor='steelblue')
    
    # Line plot for trend
    plt.plot(epochs, epoch_times, color='red', marker='o', markersize=6, linewidth=2, label='Time Trend')
    
    # Add value labels on top of bars
    for i, v in enumerate(epoch_times):
        plt.text(i+1, v + max(epoch_times)*0.02, f"{v:.1f}s", ha='center', fontsize=8, fontweight='bold')
    
    # Calculate and show statistics
    avg_time = np.mean(epoch_times)
    plt.axhline(y=avg_time, color='green', linestyle='--', linewidth=2, label=f'Average: {avg_time:.2f}s')
    
    plt.title(f'Running Time per Epoch - {model_name}\n(Time Complexity Visualization)', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Time (seconds)', fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Set x-axis ticks
    if len(epochs) <= 20:
        plt.xticks(epochs)
    else:
        plt.xticks(range(1, len(epochs)+1, max(1, len(epochs)//20)))
    
    # Add summary text box
    total_time = sum(epoch_times)
    min_time = min(epoch_times)
    max_time = max(epoch_times)
    summary_text = f'Total: {total_time:.1f}s\nAvg: {avg_time:.1f}s\nMin: {min_time:.1f}s\nMax: {max_time:.1f}s'
    plt.text(0.02, 0.98, summary_text, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def create_summary_table(results, training_time, epoch_times=None):
    """Create summary table"""
    data = {
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Training Time', 'Inference Time'],
        'Value': [
            f"{results['accuracy']*100:.2f}%",
            f"{results['precision']*100:.2f}%",
            f"{results['recall']*100:.2f}%",
            f"{results['f1_score']*100:.2f}%",
            f"{training_time:.2f}s",
            f"{results['inference_time']:.4f}s"
        ]
    }
    
    # Add epoch time statistics if available
    if epoch_times is not None and len(epoch_times) > 0:
        data['Metric'].extend(['Avg Epoch Time', 'Min Epoch Time', 'Max Epoch Time', 'Total Epochs'])
        data['Value'].extend([
            f"{np.mean(epoch_times):.2f}s",
            f"{np.min(epoch_times):.2f}s",
            f"{np.max(epoch_times):.2f}s",
            f"{len(epoch_times)}"
        ])
    
    return pd.DataFrame(data)


# =====================================================
# Main Function
# =====================================================
def main():
    """Main training and evaluation pipeline"""
    
    print("="*70)
    print("COCONUT CLASSIFICATION - EFFICIENTNET_B3")
    print("Maximum Accuracy Mode with CUDA")
    print("="*70)
    
    # Setup CUDA
    device = setup_cuda()
    Config.DEVICE = device
    
    # Check dataset
    if not os.path.exists(Config.TRAIN_DIR) or not os.path.exists(Config.TEST_DIR):
        print(f"\n❌ Error: Dataset directory not found!")
        print(f"Please create: {Config.DATA_DIR}/train/ and {Config.DATA_DIR}/test/")
        return None
    
    # Prepare data
    train_loader, val_loader, test_loader, class_names = prepare_datasets(
        Config.TRAIN_DIR, Config.TEST_DIR, Config.IMG_SIZE,
        val_ratio=Config.VAL_RATIO, batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS
    )
    
    # Initialize model
    model = EfficientNetB3Classifier(device, Config.NUM_CLASSES)
    
    # Train
    training_time, best_val_acc = model.train(
        train_loader, val_loader,
        num_epochs=Config.NUM_EPOCHS,
        lr=Config.LEARNING_RATE
    )
    
    # Evaluate
    results = model.evaluate(test_loader, class_names)
    
    # Print results
    print(f"\n{'='*60}")
    print("EFFICIENTNET_B3 TEST RESULTS")
    print(f"{'='*60}")
    print(f"Accuracy:  {results['accuracy']*100:.2f}%")
    print(f"Precision: {results['precision']*100:.2f}%")
    print(f"Recall:    {results['recall']*100:.2f}%")
    print(f"F1-Score:  {results['f1_score']*100:.2f}%")
    print(f"\nClassification Report:\n{results['classification_report']}")
    
    # Check target
    if results['accuracy'] >= 0.9:
        print("✓ TARGET 90% ACHIEVED!")
    else:
        print("✗ Target 90% not achieved")
    
    # Plot Confusion Matrix
    plot_confusion_matrix(
        results['confusion_matrix'], class_names, 'EfficientNet_B3',
        os.path.join(Config.OUTPUT_DIR, 'efficientnet_b3_confusion_matrix.png')
    )
    
    # Plot Learning Curves
    plot_learning_curves(
        model.history, 'EfficientNet_B3',
        os.path.join(Config.OUTPUT_DIR, 'efficientnet_b3_learning_curves.png')
    )
    
    # Plot Running Time per Epoch
    plot_time_per_epoch(
        model.history['epoch_times'], 'EfficientNet_B3',
        os.path.join(Config.OUTPUT_DIR, 'time_per_epoch.png')
    )
    
    # Save model
    torch.save(model.model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'efficientnet_b3_best.pth'))
    
    # Save summary with epoch times
    summary_df = create_summary_table(results, training_time, model.history['epoch_times'])
    summary_df.to_csv(os.path.join(Config.OUTPUT_DIR, 'efficientnet_b3_summary.csv'), index=False)
    print(f"\n{summary_df.to_string(index=False)}")
    
    # Save epoch times to CSV
    epoch_times_df = pd.DataFrame({
        'Epoch': range(1, len(model.history['epoch_times']) + 1),
        'Time (seconds)': model.history['epoch_times'],
        'Train Loss': model.history['train_loss'],
        'Val Loss': model.history['val_loss'],
        'Train Acc': model.history['train_acc'],
        'Val Acc': model.history['val_acc']
    })
    epoch_times_df.to_csv(os.path.join(Config.OUTPUT_DIR, 'epoch_details.csv'), index=False)
    print(f"\nEpoch details saved to: {os.path.join(Config.OUTPUT_DIR, 'epoch_details.csv')}")
    
    print(f"\n{'='*70}")
    print("TRAINING COMPLETED!")
    print(f"Results saved to: {Config.OUTPUT_DIR}")
    print(f"{'='*70}")
    
    return results


# =====================================================
# Run
# =====================================================
if __name__ == '__main__':
    results = main()