import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import classification_report, confusion_matrix
from PIL import Image
import pandas as pd
from pathlib import Path
import os

class SpectrogramDataset(Dataset):
    def __init__(self, metadata_df, dataset_dir, split, transform=None):
        self.dataset_dir = Path(dataset_dir) / split
        self.metadata_df = metadata_df[metadata_df['split'] == split]
        self.transform = transform
        self.label_map = {'asthma_negative': 0, 'asthma_positive': 1}
        self.image_paths = []
        self.labels = []
        for _, row in self.metadata_df.iterrows():
            img_path = self.dataset_dir / row['label'] / row['filename']
            if img_path.exists():
                self.image_paths.append(img_path)
                self.labels.append(self.label_map[row['label']])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs, device, best_model_path):
    best_val_acc = 0.0
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for images, labels in train_loader:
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
        
        train_loss /= train_total
        train_acc = train_correct / train_total
        
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_loss /= val_total
        val_acc = val_correct / val_total
        
        print(f"Epoch {epoch+1}/{num_epochs}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved best model with Val Acc: {val_acc:.4f}")

def evaluate_model(model, test_loader, device, class_names):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    cm = confusion_matrix(all_labels, all_preds)
    print("\nConfusion Matrix:")
    print(cm)

def main():
    # Set up paths
    dataset_dir = Path("~/Coswara-Data/DATASET").expanduser()
    metadata_path = Path("~/Coswara-Data/spectrogram_metadata.csv").expanduser()
    best_model_path = Path("~/Coswara-Data/best_model_cpu.pth").expanduser()
    
    # Load metadata
    try:
        metadata_df = pd.read_csv(metadata_path)
        print(f"Loaded metadata with {len(metadata_df)} entries")
    except Exception as e:
        print(f"Error loading metadata: {e}")
        return
    
    # Define transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = SpectrogramDataset(metadata_df, dataset_dir, 'train', transform=transform)
    val_dataset = SpectrogramDataset(metadata_df, dataset_dir, 'validation', transform=transform)
    test_dataset = SpectrogramDataset(metadata_df, dataset_dir, 'test', transform=transform)
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(val_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=4)
    
    # Initialize model
    device = torch.device("cpu")
    model = models.resnet18(weights='IMAGENET1K_V1')
    model.fc = nn.Linear(model.fc.in_features, 2)  # Binary classification
    model = model.to(device)
    
    # Define loss and optimizer
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 67.8/32.2]).to(device))  # ~2.11 for positive class
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    
    # Train model
    num_epochs = 5
    train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs, device, best_model_path)
    
    # Evaluate model
    model.load_state_dict(torch.load(best_model_path))
    class_names = ['asthma_negative', 'asthma_positive']
    evaluate_model(model, test_loader, device, class_names)

if __name__ == "__main__":
    main()
