#!/usr/bin/env python3
"""
ResNet training on ALL 84 datasets automatically
Trains on every condition × sound type combination
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models, transforms, datasets
from torch.optim.lr_scheduler import ReduceLROnPlateau
import pandas as pd
import numpy as np
from pathlib import Path
import time
import matplotlib.pyplot as plt
import json
from tqdm import tqdm

# Configuration
DATA_PATH = Path("/home/amine/Coswara-Data/sound_separated_datasets")
OUTPUT_PATH = Path("/home/amine/Coswara-Data/model_results_complete")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# Training parameters
BATCH_SIZE = 32
EPOCHS = 120
INITIAL_LR = 0.001
PATIENCE = 15

def get_all_dataset_paths():
    """Get paths to ALL 84 datasets"""
    all_datasets = []
    
    for dataset_type in ["ORIGINAL_ONLY", "AUGMENTED_INCLUDED"]:
        dataset_type_path = DATA_PATH / dataset_type
        if dataset_type_path.exists():
            for condition_sound_dir in dataset_type_path.iterdir():
                if condition_sound_dir.is_dir():
                    dataset_name = f"{dataset_type}/{condition_sound_dir.name}"
                    all_datasets.append((dataset_name, condition_sound_dir))
    
    print(f"Found {len(all_datasets)} datasets to train")
    return all_datasets

def setup_data_loaders(dataset_path):
    """Setup data loaders with augmentation"""
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    train_dir = dataset_path / "train"
    val_dir = dataset_path / "val"
    
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, 
                            shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, 
                          shuffle=False, num_workers=4, pin_memory=True)
    
    return train_loader, val_loader, train_dataset.classes

def create_resnet_model(num_classes=2):
    """Create ResNet18 model (faster for many datasets)"""
    model = models.resnet18(pretrained=True)  # Using ResNet18 for speed
    
    # Replace final layer
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    
    return model

def train_epoch(model, train_loader, criterion, optimizer, epoch):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Train]')
    
    for batch_idx, (images, labels) in enumerate(pbar):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'Loss': f'{running_loss/(batch_idx+1):.4f}',
            'Acc': f'{100.*correct/total:.2f}%'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def validate_epoch(model, val_loader, criterion, epoch):
    """Validate for one epoch"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Val]')
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'Loss': f'{running_loss/(batch_idx+1):.4f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def train_model(dataset_path, dataset_name):
    """Complete training procedure"""
    print(f"\n{'='*80}")
    print(f"TRAINING: {dataset_name}")
    print(f"{'='*80}")
    
    # Setup data
    train_loader, val_loader, classes = setup_data_loaders(dataset_path)
    print(f"Classes: {classes}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # Skip if too few samples
    if len(train_loader.dataset) < 20 or len(val_loader.dataset) < 10:
        print(" Skipping - insufficient data")
        return None, None, 0.0, 0.0
    
    # Model
    model = create_resnet_model(num_classes=len(classes))
    model = model.to(DEVICE)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=INITIAL_LR, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=8, factor=0.5, verbose=False)
    
    # Training history
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'learning_rate': []
    }
    
    # Early stopping
    best_val_acc = 0
    patience_counter = 0
    best_model_state = None
    
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, epoch)
        
        # Validate
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, epoch)
        
        # Update learning rate
        scheduler.step(val_acc)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Store history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['learning_rate'].append(current_lr)
        
        # Early stopping check
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f'↳ Early stopping at epoch {epoch+1}')
                break
    
    training_time = time.time() - start_time
    
    # Load best model
    if best_model_state:
        model.load_state_dict(best_model_state)
    
    print(f'Completed: Best Val Acc: {best_val_acc:.2f}%, Time: {training_time/60:.1f}min')
    
    return model, history, best_val_acc, training_time

def save_results(dataset_name, history, best_accuracy, training_time, model):
    """Save training results"""
    # Create output directory
    output_dir = OUTPUT_PATH / dataset_name.replace('/', '_')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save training history
    history_df = pd.DataFrame(history)
    history_df.to_csv(output_dir / "training_history.csv", index=False)
    
    # Save model
    torch.save(model.state_dict(), output_dir / "model_weights.pth")
    
    # Save summary
    summary = {
        'dataset': dataset_name,
        'best_validation_accuracy': best_accuracy,
        'final_training_accuracy': history['train_acc'][-1],
        'training_time_seconds': training_time,
        'total_epochs_trained': len(history['train_acc']),
        'early_stopping_epoch': len(history['train_acc']) if len(history['train_acc']) < EPOCHS else EPOCHS
    }
    
    with open(output_dir / "training_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss History')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.title('Accuracy History')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / "training_plots.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    return summary

def run_all_datasets_experiment():
    """Run training on ALL datasets automatically"""
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    
    # Get all dataset paths
    all_datasets = get_all_dataset_paths()
    
    all_results = []
    completed = 0
    total = len(all_datasets)
    
    print(f"🚀 Starting training on {total} datasets...")
    print(f"Estimated time: {total * 2} hours (with early stopping)")
    
    for dataset_name, dataset_path in all_datasets:
        try:
            print(f"\n{'='*80}")
            print(f"Progress: {completed}/{total} - {dataset_name}")
            
            model, history, best_accuracy, training_time = train_model(dataset_path, dataset_name)
            
            if model is not None:
                # Save results
                summary = save_results(dataset_name, history, best_accuracy, training_time, model)
                all_results.append(summary)
                
                completed += 1
                
                # Save incremental results
                incremental_df = pd.DataFrame(all_results)
                incremental_df.to_csv(OUTPUT_PATH / "incremental_results.csv", index=False)
                
        except Exception as e:
            print(f" Error training {dataset_name}: {e}")
            continue
    
    # Save final comprehensive results
    if all_results:
        results_df = pd.DataFrame(all_results)
        results_df.to_csv(OUTPUT_PATH / "all_experiments_complete.csv", index=False)
        
        # Create analysis summary
        analysis_summary = results_df.groupby(['dataset']).agg({
            'best_validation_accuracy': 'mean',
            'training_time_seconds': 'mean'
        }).round(4)
        
        analysis_summary.to_csv(OUTPUT_PATH / "analysis_summary.csv")
        
        print(f"\n{'='*80}")
        print(" ALL EXPERIMENTS COMPLETED!")
        print(f"{'='*80}")
        print(f"Trained on {completed}/{total} datasets successfully")
        print(f"Results saved to: {OUTPUT_PATH}")
        
        # Print top performers
        top_10 = results_df.nlargest(10, 'best_validation_accuracy')
        print(f"\n TOP 10 PERFORMING DATASETS:")
        for _, row in top_10.iterrows():
            print(f"  {row['dataset']}: {row['best_validation_accuracy']:.2f}%")
    
    return all_results

if __name__ == "__main__":
    run_all_datasets_experiment()
