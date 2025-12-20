"""
Coconut Classification using Xception
MAXIMUM GPU UTILIZATION + TTA (No K-Fold)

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
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms
import timm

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
# CUDA Configuration - MAX PERFORMANCE
# =====================================================
def setup_cuda():
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"✓ CUDA: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        # MAX GPU Performance
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.enabled = True
        
        print("✓ Using GPU")
    else:
        device = torch.device('cpu')
        print("✗ Using CPU")
    return device


# =====================================================
# Configuration - MAX GPU
# =====================================================
class Config:
    TRAIN_DIR = './dataset_origin/train'
    TEST_DIR = './dataset_origin/test'
    
    NUM_CLASSES = 2
    CLASS_NAMES = ['suitable', 'un_suitable']
    
    # Training - MAX GPU
    BATCH_SIZE = 16
    NUM_EPOCHS = 50
    LEARNING_RATE = 0.0001
    WEIGHT_DECAY = 0.005
    
    PATIENCE = 15
    VAL_RATIO = 0.15
    
    IMG_SIZE = 299
    
    DEVICE = None
    SEED = 42
    OUTPUT_DIR = './results_xception'
    
    # DataLoader - MAX THROUGHPUT
    NUM_WORKERS = 4
    PREFETCH_FACTOR = 4
    PERSISTENT_WORKERS = True


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

set_seed(Config.SEED)
os.makedirs(Config.OUTPUT_DIR, exist_ok=True)


# =====================================================
# Data Transforms - Match Keras ImageDataGenerator
# =====================================================
def get_transforms(img_size):
    """
    Match Keras ImageDataGenerator:
    - rotation_range=20
    - width_shift_range=0.1
    - height_shift_range=0.1  
    - shear_range=0.1
    - zoom_range=0.1
    - horizontal_flip=True
    - preprocessing_function=xception.preprocess_input (scales to [-1, 1])
    """
    
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomRotation(20),                           # rotation_range=20
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),                                # width/height_shift_range=0.1
            scale=(0.9, 1.1),                                    # zoom_range=0.1
            shear=10                                             # shear_range=0.1
        ),
        transforms.RandomHorizontalFlip(0.5),                    # horizontal_flip=True
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # xception.preprocess_input: [-1, 1]
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # xception.preprocess_input: [-1, 1]
    ])
    
    return train_transform, test_transform


def get_tta_transforms(img_size):
    """TTA transforms for evaluation"""
    norm = transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    return [
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.RandomHorizontalFlip(1), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((img_size+20, img_size+20)), transforms.CenterCrop(img_size), transforms.ToTensor(), norm]),
    ]


# =====================================================
# Dataset
# =====================================================
class ValDataset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform
    def __getitem__(self, idx):
        img_path, label = self.subset.dataset.samples[self.subset.indices[idx]]
        img = Image.open(img_path).convert('RGB')
        return self.transform(img), label
    def __len__(self):
        return len(self.subset)


def prepare_data():
    train_tf, test_tf = get_transforms(Config.IMG_SIZE)
    
    full_train = datasets.ImageFolder(Config.TRAIN_DIR, transform=train_tf)
    test_set = datasets.ImageFolder(Config.TEST_DIR, transform=test_tf)
    
    val_size = int(Config.VAL_RATIO * len(full_train))
    train_size = len(full_train) - val_size
    train_set, val_set = random_split(full_train, [train_size, val_size], 
                                       generator=torch.Generator().manual_seed(Config.SEED))
    val_set = ValDataset(val_set, test_tf)
    
    print(f"\n📊 Dataset: Train={train_size}, Val={val_size}, Test={len(test_set)}")
    
    loader_args = dict(
        num_workers=Config.NUM_WORKERS,
        pin_memory=True,
        prefetch_factor=Config.PREFETCH_FACTOR if Config.NUM_WORKERS > 0 else None,
        persistent_workers=Config.PERSISTENT_WORKERS if Config.NUM_WORKERS > 0 else False
    )
    
    train_loader = DataLoader(train_set, Config.BATCH_SIZE, shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(val_set, Config.BATCH_SIZE*2, shuffle=False, **loader_args)
    test_loader = DataLoader(test_set, Config.BATCH_SIZE*2, shuffle=False, **loader_args)
    
    return train_loader, val_loader, test_loader, full_train.classes


# =====================================================
# Model
# =====================================================
class XceptionClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.backbone = timm.create_model('xception', pretrained=True, num_classes=0)
        n = self.backbone.num_features
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(n, 1024), nn.BatchNorm1d(1024), nn.ReLU(True),
            nn.Dropout(0.4),
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(True),
            nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(True),
            nn.Linear(256, num_classes)
        )
        self._init()
        self.to(memory_format=torch.channels_last)
    
    def _init(self):
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    
    def forward(self, x):
        x = x.to(memory_format=torch.channels_last)
        return self.classifier(self.backbone(x))

# =====================================================
# Trainer - Fixed Loss
# =====================================================
class Trainer:
    def __init__(self, model, device):
        self.model = model.to(device)
        self.device = device
        self.history = {'train_loss':[], 'val_loss':[], 'train_acc':[], 'val_acc':[]}
        
        total = sum(p.numel() for p in model.parameters())
        print(f"\n🚀 Xception | Params: {total:,} | Device: {device}")
    
    def train_epoch(self, loader, criterion, optimizer, scaler):
        self.model.train()
        loss_sum, correct, total = 0, 0, 0
        
        for imgs, labels in tqdm(loader, desc='Train', leave=False):
            imgs = imgs.to(self.device, non_blocking=True, memory_format=torch.channels_last)
            labels = labels.to(self.device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            
            # Standard forward pass (no mixup)
            with torch.cuda.amp.autocast():
                out = self.model(imgs)
                loss = criterion(out, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            loss_sum += loss.item() * imgs.size(0)
            correct += out.argmax(1).eq(labels).sum().item()
            total += imgs.size(0)
        
        return loss_sum/total, correct/total
    
    def validate(self, loader, criterion):
        self.model.eval()
        loss_sum, correct, total = 0, 0, 0
        
        with torch.no_grad():
            for imgs, labels in loader:
                imgs = imgs.to(self.device, non_blocking=True, memory_format=torch.channels_last)
                labels = labels.to(self.device, non_blocking=True)
                with torch.cuda.amp.autocast():
                    out = self.model(imgs)
                    loss = criterion(out, labels)
                loss_sum += loss.item() * imgs.size(0)
                correct += out.argmax(1).eq(labels).sum().item()
                total += imgs.size(0)
        
        return loss_sum/total, correct/total
    
    def train(self, train_loader, val_loader):
        print(f"\n🚀 Training {Config.NUM_EPOCHS} epochs | Batch={Config.BATCH_SIZE}\n")
        
        # Standard CrossEntropyLoss
        criterion = nn.CrossEntropyLoss()
        
        optimizer = optim.AdamW([
            {'params': self.model.backbone.parameters(), 'lr': Config.LEARNING_RATE * 0.1},
            {'params': self.model.classifier.parameters(), 'lr': Config.LEARNING_RATE}
        ], weight_decay=Config.WEIGHT_DECAY)
        
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)
        scaler = torch.cuda.amp.GradScaler()
        
        best_acc, best_wts, no_improve = 0, None, 0
        start = time.time()
        
        for epoch in range(Config.NUM_EPOCHS):
            train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer, scaler)
            val_loss, val_acc = self.validate(val_loader, criterion)
            scheduler.step()
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            
            status = ""
            if val_acc > best_acc:
                best_acc = val_acc
                best_wts = copy.deepcopy(self.model.state_dict())
                no_improve = 0
                status = f"🎯 Best!"
            else:
                no_improve += 1
                status = f"({no_improve}/{Config.PATIENCE})"
            
            print(f"Epoch {epoch+1:3d} | Train: {train_acc*100:5.1f}% Loss: {train_loss:.4f} | Val: {val_acc*100:5.1f}% Loss: {val_loss:.4f} | {status}")
            
            if no_improve >= Config.PATIENCE:
                print(f"\n⚠️ Early stopping!")
                break
        
        self.model.load_state_dict(best_wts)
        print(f"\n✅ Done in {(time.time()-start)/60:.1f} min | Best: {best_acc*100:.2f}%")
        return time.time()-start, best_acc
    
    def evaluate_tta(self, test_dataset, class_names):
        print("\n🔍 Evaluating with TTA...")
        self.model.eval()
        tta_tfs = get_tta_transforms(Config.IMG_SIZE)
        
        preds, labels = [], []
        
        with torch.no_grad():
            for idx in tqdm(range(len(test_dataset)), desc='TTA'):
                img_path, label = test_dataset.samples[idx]
                img = Image.open(img_path).convert('RGB')
                
                outputs = []
                for tf in tta_tfs:
                    t = tf(img).unsqueeze(0).to(self.device, memory_format=torch.channels_last)
                    with torch.cuda.amp.autocast():
                        outputs.append(torch.softmax(self.model(t), 1))
                
                pred = torch.stack(outputs).mean(0).argmax(1).item()
                preds.append(pred)
                labels.append(label)
        
        return {
            'accuracy': accuracy_score(labels, preds),
            'precision': precision_score(labels, preds, average='weighted'),
            'recall': recall_score(labels, preds, average='weighted'),
            'f1_score': f1_score(labels, preds, average='weighted'),
            'confusion_matrix': confusion_matrix(labels, preds),
            'report': classification_report(labels, preds, target_names=class_names)
        }


# =====================================================
# Plot
# =====================================================
def plot_results(history, results, class_names, save_dir):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    epochs = range(1, len(history['train_loss'])+1)
    
    axes[0,0].plot(epochs, history['train_loss'], 'b-', label='Train')
    axes[0,0].plot(epochs, history['val_loss'], 'r-', label='Val')
    axes[0,0].set_title('Loss', fontweight='bold')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    axes[0,1].plot(epochs, [a*100 for a in history['train_acc']], 'b-', label='Train')
    axes[0,1].plot(epochs, [a*100 for a in history['val_acc']], 'r-', label='Val')
    axes[0,1].axhline(90, color='g', ls='--', label='90%')
    axes[0,1].set_title('Accuracy', fontweight='bold')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    axes[0,1].set_ylim([0, 105])
    
    sns.heatmap(results['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=axes[1,0], annot_kws={'size':16})
    axes[1,0].set_title('Confusion Matrix', fontweight='bold')
    
    metrics = ['Acc', 'Prec', 'Recall', 'F1']
    vals = [results['accuracy']*100, results['precision']*100, results['recall']*100, results['f1_score']*100]
    colors = ['#2ecc71' if v>=90 else '#e74c3c' for v in vals]
    bars = axes[1,1].bar(metrics, vals, color=colors)
    axes[1,1].axhline(90, color='r', ls='--')
    axes[1,1].set_ylim([0, 105])
    for b, v in zip(bars, vals):
        axes[1,1].text(b.get_x()+b.get_width()/2, b.get_height()+1, f'{v:.1f}%', ha='center', fontweight='bold')
    axes[1,1].set_title('Metrics', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'results.png'), dpi=300)
    plt.show()


# =====================================================
# Main
# =====================================================
def main():
    print("="*60)
    print("🥥 COCONUT CLASSIFICATION - XCEPTION (MAX GPU)")
    print("="*60)
    
    device = setup_cuda()
    Config.DEVICE = device
    
    train_loader, val_loader, test_loader, classes = prepare_data()
    
    model = XceptionClassifier(Config.NUM_CLASSES)
    trainer = Trainer(model, device)
    
    train_time, best_acc = trainer.train(train_loader, val_loader)
    
    test_dataset = datasets.ImageFolder(Config.TEST_DIR)
    results = trainer.evaluate_tta(test_dataset, classes)
    
    print(f"\n{'='*60}")
    print("📊 TEST RESULTS (with TTA)")
    print(f"{'='*60}")
    print(f"Accuracy:  {results['accuracy']*100:.2f}%")
    print(f"Precision: {results['precision']*100:.2f}%")
    print(f"Recall:    {results['recall']*100:.2f}%")
    print(f"F1-Score:  {results['f1_score']*100:.2f}%")
    print(f"\n{results['report']}")
    
    if results['accuracy'] >= 0.99:
        print("🎉🎉🎉 99% ACHIEVED! 🎉🎉🎉")
    elif results['accuracy'] >= 0.90:
        print("✅ 90% ACHIEVED!")
    
    plot_results(trainer.history, results, classes, Config.OUTPUT_DIR)
    torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, 'xception_best.pth'))
    
    print(f"\n✅ Saved to: {Config.OUTPUT_DIR}")
    return results


if __name__ == '__main__':
    main()