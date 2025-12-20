import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import time
import timm  # สำหรับโหลด Xception
import seaborn as sns
import numpy as np

# --- 1. Config & Augmentation ---
# เทคนิค: เพิ่ม Augmentation หนักๆ ในชุด Train เพราะรูปน้อย
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.RandomRotation(30),        # หมุนภาพ
        transforms.RandomHorizontalFlip(),    # พลิกซ้ายขวา
        transforms.RandomVerticalFlip(),      # พลิกบนล่าง (ลูกมะพร้าวหมุนได้)
        transforms.ColorJitter(brightness=0.2, contrast=0.2), # ปรับแสง
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ]),
    'test': transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ]),
}

data_dir = 'dataset_origin' # ตรวจสอบ Path ให้ถูกต้อง
image_datasets = {x: datasets.ImageFolder(root=f"{data_dir}/{x}", transform=data_transforms[x]) 
                  for x in ['train', 'test']}
dataloaders = {x: DataLoader(image_datasets[x], batch_size=16, shuffle=True) 
               for x in ['train', 'test']}
class_names = image_datasets['train'].classes
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- 2. Model Setup (Xception) ---
print("Initializing Xception...")
model = timm.create_model('xception', pretrained=True)

# แก้ Layer สุดท้ายให้เหลือ 2 Class
n_features = model.get_classifier().in_features
model.fc = nn.Linear(n_features, 2) 
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001) # Learning rate ต่ำเพื่อ Fine-tune

# --- 3. Training Loop ---
num_epochs = 25
train_losses, train_accs = [], []
test_losses, test_accs = [], []

start_time = time.time() # เริ่มจับเวลา

for epoch in range(num_epochs):
    print(f'Epoch {epoch+1}/{num_epochs}')
    
    for phase in ['train', 'test']:
        if phase == 'train':
            model.train()
        else:
            model.eval()

        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in dataloaders[phase]:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()

            with torch.set_grad_enabled(phase == 'train'):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                if phase == 'train':
                    loss.backward()
                    optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(image_datasets[phase])
        epoch_acc = running_corrects.double() / len(image_datasets[phase])

        if phase == 'train':
            train_losses.append(epoch_loss)
            train_accs.append(epoch_acc.item())
        else:
            test_losses.append(epoch_loss)
            test_accs.append(epoch_acc.item())
            
        print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

end_time = time.time()
training_time = end_time - start_time
print(f'\nTraining Time: {training_time:.2f} seconds')

# --- 4. Evaluation & Plots ---

# 4.1 Learning Curve
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss')
plt.plot(test_losses, label='Test Loss')
plt.title('Loss Curve')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_accs, label='Train Acc')
plt.plot(test_accs, label='Test Acc')
plt.title('Accuracy Curve')
plt.legend()
plt.show()

# 4.2 Confusion Matrix & Classification Report
all_preds = []
all_labels = []

model.eval()
with torch.no_grad():
    inference_start = time.time()
    for inputs, labels in dataloaders['test']:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    inference_end = time.time()

print(f"Inference Time (Total Test Set): {inference_end - inference_start:.4f} s")
print(f"Time per Image: {(inference_end - inference_start)/len(image_datasets['test']):.4f} s")

print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=class_names))

print("Confusion Matrix:")
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
plt.ylabel('True')
plt.xlabel('Predicted')
plt.title('Confusion Matrix: Xception')
plt.show()