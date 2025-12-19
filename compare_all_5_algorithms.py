"""
Complete Comparison of 5 Transfer Learning Algorithms for Coconut Classification

Algorithms:
1. VGG16
2. ResNet50
3. MobileNetV3
4. DenseNet121
5. EfficientNet_B3

Dataset: 2 classes
- suitable: 175 images
- un_suitable: 187 images

Requirements:
pip install torch torchvision matplotlib scikit-learn seaborn pandas numpy tqdm pillow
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
from torchvision import datasets, transforms, models
from torchvision.models import (
    vgg16, VGG16_Weights,
    resnet50, ResNet50_Weights,
    mobilenet_v3_large, MobileNet_V3_Large_Weights,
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
# Configuration
# =====================================================
class Config:
    DATA_DIR = './coconut_dataset'  # โฟลเดอร์ที่มี suitable/ และ un_suitable/
    NUM_CLASSES = 2
    CLASS_NAMES = ['suitable', 'un_suitable']
    BATCH_SIZE = 16
    NUM_EPOCHS = 30
    LEARNING_RATE = 0.001
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    IMG_SIZE = 224
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    SEED = 42
    OUTPUT_DIR = './results_all_models'

torch.manual_seed(Config.SEED)
np.random.seed(Config.SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(Config.SEED)

os.makedirs(Config.OUTPUT_DIR, exist_ok=True)


# =====================================================
# Data Preparation
# =====================================================
def get_transforms(img_size=224):
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_test_transform


def prepare_data(data_dir, img_size=224):
    train_transform, val_test_transform = get_transforms(img_size)
    full_dataset = datasets.ImageFolder(data_dir)
    
    total = len(full_dataset)
    train_size = int(0.7 * total)
    val_size = int(0.15 * total)
    test_size = total - train_size - val_size
    
    train_set, val_set, test_set = random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(Config.SEED)
    )
    
    class TransformedDataset(torch.utils.data.Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
        def __getitem__(self, idx):
            img, label = self.subset[idx]
            return self.transform(img), label
        def __len__(self):
            return len(self.subset)
    
    train_loader = DataLoader(TransformedDataset(train_set, train_transform), 
                             batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(TransformedDataset(val_set, val_test_transform), 
                           batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(TransformedDataset(test_set, val_test_transform), 
                            batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0)
    
    return train_loader, val_loader, test_loader, full_dataset.classes


# =====================================================
# Model Definitions
# =====================================================
def get_model(model_name, num_classes=2):
    """Get model by name"""
    
    if model_name == 'VGG16':
        model = vgg16(weights=VGG16_Weights.DEFAULT)
        for param in list(model.parameters())[:-6]:
            param.requires_grad = False
        model.classifier[6] = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(4096, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
    elif model_name == 'ResNet50':
        model = resnet50(weights=ResNet50_Weights.DEFAULT)
        for param in list(model.parameters())[:-10]:
            param.requires_grad = False
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.fc.in_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Linear(512, num_classes)
        )
        
    elif model_name == 'MobileNetV3':
        model = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
        for param in list(model.parameters())[:-20]:
            param.requires_grad = False
        model.classifier = nn.Sequential(
            nn.Linear(model.classifier[0].in_features, 512),
            nn.Hardswish(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
    elif model_name == 'DenseNet121':
        model = densenet121(weights=DenseNet121_Weights.DEFAULT)
        for param in list(model.parameters())[:-20]:
            param.requires_grad = False
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.classifier.in_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Linear(512, num_classes)
        )
        
    elif model_name == 'EfficientNet_B3':
        model = efficientnet_b3(weights=EfficientNet_B3_Weights.DEFAULT)
        for param in list(model.parameters())[:-30]:
            param.requires_grad = False
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.classifier[1].in_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Linear(512, num_classes)
        )
    
    return model


# =====================================================
# Training & Evaluation Functions
# =====================================================
def train_model(model, train_loader, val_loader, model_name, num_epochs=30, lr=0.001):
    """Train model and return history"""
    device = Config.DEVICE
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())
    
    print(f"\nTraining {model_name}...")
    start_time = time.time()
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        
        for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}', leave=False):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
        
        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        # Calculate metrics
        train_loss = train_loss / train_total
        train_acc = train_correct / train_total
        val_loss = val_loss / val_total
        val_acc = val_correct / val_total
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        scheduler.step(val_loss)
        
        if val_acc > best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
        
        if (epoch + 1) % 5 == 0:
            print(f'  Epoch {epoch+1}: Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}')
    
    training_time = time.time() - start_time
    model.load_state_dict(best_weights)
    
    print(f"  Training completed in {training_time:.2f}s, Best Val Acc: {best_acc:.4f}")
    
    return model, history, training_time


def evaluate_model(model, test_loader, class_names):
    """Evaluate model on test set"""
    device = Config.DEVICE
    model = model.to(device)
    model.eval()
    
    all_preds, all_labels = [], []
    
    start_time = time.time()
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    inference_time = time.time() - start_time
    
    results = {
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds, average='weighted'),
        'recall': recall_score(all_labels, all_preds, average='weighted'),
        'f1_score': f1_score(all_labels, all_preds, average='weighted'),
        'confusion_matrix': confusion_matrix(all_labels, all_preds),
        'classification_report': classification_report(all_labels, all_preds, target_names=class_names),
        'inference_time': inference_time,
        'predictions': all_preds,
        'labels': all_labels
    }
    
    return results


# =====================================================
# Visualization Functions
# =====================================================
def plot_all_confusion_matrices(results_dict, class_names, save_path=None):
    """Plot confusion matrices for all models"""
    n_models = len(results_dict)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, (model_name, results) in enumerate(results_dict.items()):
        if idx < 6:
            sns.heatmap(results['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                       xticklabels=class_names, yticklabels=class_names,
                       ax=axes[idx], annot_kws={'size': 12})
            axes[idx].set_title(f'{model_name}\nAccuracy: {results["accuracy"]*100:.2f}%', 
                               fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('Predicted')
            axes[idx].set_ylabel('True')
    
    # Hide empty subplot if less than 6 models
    for idx in range(len(results_dict), 6):
        axes[idx].axis('off')
    
    plt.suptitle('Confusion Matrices Comparison', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_all_learning_curves(histories_dict, save_path=None):
    """Plot learning curves for all models"""
    n_models = len(histories_dict)
    fig, axes = plt.subplots(n_models, 2, figsize=(14, 4*n_models))
    
    for idx, (model_name, history) in enumerate(histories_dict.items()):
        epochs = range(1, len(history['train_loss']) + 1)
        
        # Loss
        axes[idx, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        axes[idx, 0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
        axes[idx, 0].set_title(f'{model_name} - Loss Curve', fontsize=12, fontweight='bold')
        axes[idx, 0].set_xlabel('Epoch')
        axes[idx, 0].set_ylabel('Loss')
        axes[idx, 0].legend()
        axes[idx, 0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[idx, 1].plot(epochs, history['train_acc'], 'b-', label='Train Acc', linewidth=2)
        axes[idx, 1].plot(epochs, history['val_acc'], 'r-', label='Val Acc', linewidth=2)
        axes[idx, 1].set_title(f'{model_name} - Accuracy Curve', fontsize=12, fontweight='bold')
        axes[idx, 1].set_xlabel('Epoch')
        axes[idx, 1].set_ylabel('Accuracy')
        axes[idx, 1].legend()
        axes[idx, 1].grid(True, alpha=0.3)
        axes[idx, 1].set_ylim([0, 1.05])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_metrics_comparison(results_dict, save_path=None):
    """Plot comparison of metrics for all models"""
    models = list(results_dict.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    colors = plt.cm.Set2(np.linspace(0, 1, len(models)))
    
    for idx, metric in enumerate(metrics):
        values = [results_dict[m][metric] * 100 for m in models]
        bars = axes[idx].bar(models, values, color=colors)
        axes[idx].set_title(f'{metric.replace("_", " ").title()} Comparison', 
                           fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('Percentage (%)')
        axes[idx].set_ylim([0, 105])
        axes[idx].tick_params(axis='x', rotation=45)
        
        for bar, val in zip(bars, values):
            axes[idx].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                          f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
        
        axes[idx].axhline(y=90, color='red', linestyle='--', linewidth=2, label='90% target')
        axes[idx].legend(loc='lower right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_time_comparison(times_dict, save_path=None):
    """Plot time complexity comparison"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    models = list(times_dict.keys())
    training_times = [times_dict[m]['training_time'] for m in models]
    inference_times = [times_dict[m]['inference_time'] for m in models]
    
    colors = plt.cm.Paired(np.linspace(0, 1, len(models)))
    
    # Training time
    bars1 = axes[0].bar(models, training_times, color=colors)
    axes[0].set_title('Training Time Comparison', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Time (seconds)')
    axes[0].tick_params(axis='x', rotation=45)
    for bar, val in zip(bars1, training_times):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{val:.1f}s', ha='center', va='bottom', fontsize=9)
    
    # Inference time
    bars2 = axes[1].bar(models, inference_times, color=colors)
    axes[1].set_title('Inference Time Comparison', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Time (seconds)')
    axes[1].tick_params(axis='x', rotation=45)
    for bar, val in zip(bars2, inference_times):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}s', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def create_summary_table(results_dict, times_dict):
    """Create comprehensive summary table"""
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
            '>=90%': '✓' if results_dict[model]['accuracy'] >= 0.9 else '✗'
        }
        data.append(row)
    
    df = pd.DataFrame(data)
    return df


# =====================================================
# Main Function
# =====================================================
def main():
    """Main function to train and compare all 5 models"""
    
    print("="*70)
    print("COCONUT CLASSIFICATION - 5 TRANSFER LEARNING ALGORITHMS COMPARISON")
    print("="*70)
    print(f"\nDevice: {Config.DEVICE}")
    print(f"Models: VGG16, ResNet50, MobileNetV3, DenseNet121, EfficientNet_B3")
    
    # Model list
    model_names = ['VGG16', 'ResNet50', 'MobileNetV3', 'DenseNet121', 'EfficientNet_B3']
    
    # Storage
    all_results = {}
    all_times = {}
    all_histories = {}
    
    # Prepare data
    train_loader, val_loader, test_loader, class_names = prepare_data(
        Config.DATA_DIR, Config.IMG_SIZE
    )
    print(f"\nClasses: {class_names}")
    
    # Train and evaluate each model
    for model_name in model_names:
        print(f"\n{'='*60}")
        print(f"Processing: {model_name}")
        print(f"{'='*60}")
        
        # Get model
        model = get_model(model_name, Config.NUM_CLASSES)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total params: {total_params:,}, Trainable: {trainable_params:,}")
        
        # Train
        model, history, training_time = train_model(
            model, train_loader, val_loader, model_name,
            num_epochs=Config.NUM_EPOCHS, lr=Config.LEARNING_RATE
        )
        
        # Evaluate
        results = evaluate_model(model, test_loader, class_names)
        
        # Store results
        all_results[model_name] = results
        all_times[model_name] = {
            'training_time': training_time,
            'inference_time': results['inference_time']
        }
        all_histories[model_name] = history
        
        # Print results
        print(f"\n{model_name} Results:")
        print(f"  Accuracy: {results['accuracy']*100:.2f}%")
        print(f"  Precision: {results['precision']*100:.2f}%")
        print(f"  Recall: {results['recall']*100:.2f}%")
        print(f"  F1-Score: {results['f1_score']*100:.2f}%")
        print(f"\nClassification Report:\n{results['classification_report']}")
        
        # Save model
        torch.save(model.state_dict(), 
                   os.path.join(Config.OUTPUT_DIR, f'{model_name.lower()}_best.pth'))
    
    # ==========================================
    # Generate All Visualizations
    # ==========================================
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70)
    
    # 1. Confusion Matrices
    print("\n1. Plotting Confusion Matrices...")
    plot_all_confusion_matrices(
        all_results, class_names,
        os.path.join(Config.OUTPUT_DIR, 'all_confusion_matrices.png')
    )
    
    # 2. Learning Curves
    print("\n2. Plotting Learning Curves...")
    plot_all_learning_curves(
        all_histories,
        os.path.join(Config.OUTPUT_DIR, 'all_learning_curves.png')
    )
    
    # 3. Metrics Comparison
    print("\n3. Plotting Metrics Comparison...")
    plot_metrics_comparison(
        all_results,
        os.path.join(Config.OUTPUT_DIR, 'metrics_comparison.png')
    )
    
    # 4. Time Comparison
    print("\n4. Plotting Time Comparison...")
    plot_time_comparison(
        all_times,
        os.path.join(Config.OUTPUT_DIR, 'time_comparison.png')
    )
    
    # ==========================================
    # Summary Table
    # ==========================================
    print("\n" + "="*70)
    print("FINAL SUMMARY TABLE")
    print("="*70)
    
    summary_df = create_summary_table(all_results, all_times)
    print("\n" + summary_df.to_string(index=False))
    
    # Save summary
    summary_df.to_csv(os.path.join(Config.OUTPUT_DIR, 'comparison_summary.csv'), index=False)
    
    # ==========================================
    # Ranking
    # ==========================================
    print("\n" + "="*70)
    print("RANKING BY ACCURACY")
    print("="*70)
    
    ranking = sorted(all_results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    
    for rank, (model_name, results) in enumerate(ranking, 1):
        acc = results['accuracy'] * 100
        status = "✓ Target met!" if acc >= 90 else "✗ Below target"
        print(f"#{rank}: {model_name:20s} - {acc:.2f}% {status}")
    
    # Best model
    best_model = ranking[0][0]
    best_acc = ranking[0][1]['accuracy'] * 100
    
    print(f"\n{'='*70}")
    print(f"BEST MODEL: {best_model} with {best_acc:.2f}% accuracy")
    print(f"{'='*70}")
    
    return all_results, all_times, all_histories


# =====================================================
# Demo Dataset Creation (if needed)
# =====================================================
def create_demo_dataset():
    """Create demo dataset for testing"""
    from PIL import Image
    import random
    
    os.makedirs(os.path.join(Config.DATA_DIR, 'suitable'), exist_ok=True)
    os.makedirs(os.path.join(Config.DATA_DIR, 'un_suitable'), exist_ok=True)
    
    for i in range(30):
        # Suitable - green/brown tones
        img = Image.new('RGB', (224, 224), 
                       color=(random.randint(80, 150), 
                              random.randint(100, 180), 
                              random.randint(60, 120)))
        img.save(os.path.join(Config.DATA_DIR, 'suitable', f'suitable_{i:03d}.jpg'))
        
        # Un-suitable - darker tones
        img = Image.new('RGB', (224, 224), 
                       color=(random.randint(30, 80), 
                              random.randint(30, 80), 
                              random.randint(30, 80)))
        img.save(os.path.join(Config.DATA_DIR, 'un_suitable', f'unsuitable_{i:03d}.jpg'))
    
    print("Demo dataset created!")


# =====================================================
# Run
# =====================================================
if __name__ == '__main__':
    # Check for data
    if not os.path.exists(Config.DATA_DIR):
        print(f"Data directory not found: {Config.DATA_DIR}")
        print("Creating demo dataset...")
        create_demo_dataset()
    
    # Run comparison
    results, times, histories = main()
    
    print("\n" + "="*70)
    print("ALL TRAINING AND EVALUATION COMPLETED!")
    print(f"Results saved to: {Config.OUTPUT_DIR}")
    print("="*70)
