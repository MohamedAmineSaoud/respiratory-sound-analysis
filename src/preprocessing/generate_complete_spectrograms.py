#!/usr/bin/env python3
"""
Generate mel-spectrograms for ALL datasets (5 versions) and ALL conditions (True + False)
Processes original files, augmented files, and false cases across all sound types.
"""

import os
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
SR = 22050
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
FMIN = 20
FMAX = 8000
IMG_SIZE = 224
DURATION = 2.0

# Base paths
BASE_DATA_PATH = Path("/home/amine/Coswara-Data")
OUTPUT_BASE = BASE_DATA_PATH / "spectrograms_complete"

# Define all datasets to process
DATASETS = {
    "original": BASE_DATA_PATH,
    "basic": BASE_DATA_PATH / "Coswara-Data-basic",
    "clinical": BASE_DATA_PATH / "Coswara-Data-clinical", 
    "hybrid": BASE_DATA_PATH / "Coswara-Data-hybrid",
    "aggressive": BASE_DATA_PATH / "Coswara-Data-aggressive"
}

# All conditions and sound types
CONDITIONS = ['asthma', 'BreathingDiff', 'diabetes', 'fever', 'HyperTension', 'SoreThroat']
SOUND_TYPES = ['deep_coughs', 'shallow_coughs', 'deep_breathing', 'shallow_breathing', 'e_vowel', 'a_vowel', 'o_vowel']

# ----------------------------------------------------------------------
# Spectrogram generation functions (same as before)
# ----------------------------------------------------------------------
def load_and_preprocess_audio(file_path, target_duration=DURATION):
    """Load audio and ensure consistent duration"""
    try:
        y, sr = librosa.load(file_path, sr=SR)
        
        target_length = int(target_duration * sr)
        
        if len(y) > target_length:
            start = (len(y) - target_length) // 2
            y = y[start:start + target_length]
        elif len(y) < target_length:
            padding = target_length - len(y)
            y = np.pad(y, (0, padding), mode='constant')
            
        return y, sr
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, None

def create_mel_spectrogram(audio, sr=SR):
    """Create mel-spectrogram from audio"""
    S = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    return S_db

def save_spectrogram_image(S_db, output_path, figsize=(3, 3), dpi=75):
    """Save spectrogram as high-quality PNG"""
    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111)
    ax.axis('off')
    
    img = librosa.display.specshow(
        S_db, 
        sr=SR, 
        hop_length=HOP_LENGTH,
        x_axis='time', 
        y_axis='mel', 
        cmap='magma',
        fmin=FMIN,
        fmax=FMAX
    )
    
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=dpi)
    plt.close(fig)
    
    img = Image.open(output_path)
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    img.save(output_path)

def process_audio_file(input_path, output_path):
    """Process a single audio file to spectrogram"""
    audio, sr = load_and_preprocess_audio(input_path)
    if audio is None:
        return False
        
    spectrogram = create_mel_spectrogram(audio, sr)
    save_spectrogram_image(spectrogram, output_path)
    return True

# ----------------------------------------------------------------------
# Enhanced dataset processing with FALSE cases
# ----------------------------------------------------------------------
def process_dataset_complete(dataset_name, dataset_path, output_base):
    """Process ALL files in a dataset - True, False, Original, Augmented"""
    print(f"\n{'='*60}")
    print(f"Processing dataset: {dataset_name.upper()}")
    print(f"{'='*60}")
    
    total_processed = 0
    
    for condition in CONDITIONS:
        print(f"\n  Condition: {condition}")
        
        for sound_type in SOUND_TYPES:
            # =================================================================
            # PROCESS TRUE CASES
            # =================================================================
            
            # True - Original files
            true_original_dir = dataset_path / sound_type / "high_quality" / f"true_{condition}"
            
            # True - Augmented files (only for datasets that have augmentation)
            true_augmented_dir = dataset_path / sound_type / f"true_{condition}_augmented"
            
            # Create output directories for TRUE
            true_orig_output_dir = output_base / dataset_name / sound_type / "true" / "original" / condition
            true_aug_output_dir = output_base / dataset_name / sound_type / "true" / "augmented" / condition
            true_orig_output_dir.mkdir(parents=True, exist_ok=True)
            true_aug_output_dir.mkdir(parents=True, exist_ok=True)
            
            # Process TRUE original files
            if true_original_dir.exists():
                true_original_files = list(true_original_dir.glob("*.wav"))
                print(f"    {sound_type} - TRUE original: {len(true_original_files)} files")
                
                for wav_file in tqdm(true_original_files, desc=f"      TRUE orig {sound_type}", leave=False):
                    output_file = true_orig_output_dir / f"{wav_file.stem}.png"
                    if process_audio_file(wav_file, output_file):
                        total_processed += 1
            
            # Process TRUE augmented files
            if true_augmented_dir.exists():
                true_augmented_files = list(true_augmented_dir.glob("*.wav"))
                print(f"    {sound_type} - TRUE augmented: {len(true_augmented_files)} files")
                
                for wav_file in tqdm(true_augmented_files, desc=f"      TRUE aug {sound_type}", leave=False):
                    output_file = true_aug_output_dir / f"{wav_file.stem}.png"
                    if process_audio_file(wav_file, output_file):
                        total_processed += 1
            
            # =================================================================
            # PROCESS FALSE CASES
            # =================================================================
            
            # False - Original files (False cases are never augmented)
            false_original_dir = dataset_path / sound_type / "high_quality" / f"false_{condition}"
            
            # Create output directory for FALSE
            false_output_dir = output_base / dataset_name / sound_type / "false" / condition
            false_output_dir.mkdir(parents=True, exist_ok=True)
            
            # Process FALSE original files
            if false_original_dir.exists():
                false_original_files = list(false_original_dir.glob("*.wav"))
                print(f"    {sound_type} - FALSE: {len(false_original_files)} files")
                
                for wav_file in tqdm(false_original_files, desc=f"      FALSE {sound_type}", leave=False):
                    output_file = false_output_dir / f"{wav_file.stem}.png"
                    if process_audio_file(wav_file, output_file):
                        total_processed += 1
    
    return total_processed

def create_complete_summary(output_base):
    """Create comprehensive summary of all generated spectrograms"""
    summary = []
    
    for dataset_name in DATASETS.keys():
        dataset_dir = output_base / dataset_name
        if not dataset_dir.exists():
            continue
            
        for sound_type in SOUND_TYPES:
            sound_dir = dataset_dir / sound_type
            if not sound_dir.exists():
                continue
                
            # Count TRUE original files
            true_orig_dir = sound_dir / "true" / "original"
            if true_orig_dir.exists():
                for condition in CONDITIONS:
                    condition_dir = true_orig_dir / condition
                    if condition_dir.exists():
                        num_files = len(list(condition_dir.glob("*.png")))
                        if num_files > 0:
                            summary.append({
                                'dataset': dataset_name,
                                'sound_type': sound_type,
                                'class': 'true',
                                'version': 'original',
                                'condition': condition,
                                'file_count': num_files
                            })
            
            # Count TRUE augmented files
            true_aug_dir = sound_dir / "true" / "augmented"
            if true_aug_dir.exists():
                for condition in CONDITIONS:
                    condition_dir = true_aug_dir / condition
                    if condition_dir.exists():
                        num_files = len(list(condition_dir.glob("*.png")))
                        if num_files > 0:
                            summary.append({
                                'dataset': dataset_name,
                                'sound_type': sound_type,
                                'class': 'true', 
                                'version': 'augmented',
                                'condition': condition,
                                'file_count': num_files
                            })
            
            # Count FALSE files
            false_dir = sound_dir / "false"
            if false_dir.exists():
                for condition in CONDITIONS:
                    condition_dir = false_dir / condition
                    if condition_dir.exists():
                        num_files = len(list(condition_dir.glob("*.png")))
                        if num_files > 0:
                            summary.append({
                                'dataset': dataset_name,
                                'sound_type': sound_type,
                                'class': 'false',
                                'version': 'original',
                                'condition': condition,
                                'file_count': num_files
                            })
    
    summary_df = pd.DataFrame(summary)
    
    if not summary_df.empty:
        # Save detailed summary
        summary_df.to_csv(output_base / "complete_spectrogram_summary.csv", index=False)
        
        # Create class balance analysis
        class_balance = summary_df.groupby(['dataset', 'class'])['file_count'].sum().unstack(fill_value=0)
        class_balance['total'] = class_balance.sum(axis=1)
        class_balance['true_ratio'] = class_balance['true'] / class_balance['total']
        class_balance.to_csv(output_base / "class_balance_analysis.csv")
        
        print(f"\n{'='*60}")
        print("COMPLETE SPECTROGRAM GENERATION SUMMARY")
        print(f"\n{'='*60}")
        print(f"Total spectrograms generated: {summary_df['file_count'].sum()}")
        print(f"\nClass distribution:")
        print(class_balance)
        print(f"\nFiles saved to: {output_base}")
        
        return summary_df, class_balance
    else:
        print("No spectrograms found!")
        return None, None

# ----------------------------------------------------------------------
# Main execution
# ----------------------------------------------------------------------
def main():
    # Create output directory
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    
    print("Starting COMPLETE spectrogram generation...")
    print(f"Processing TRUE and FALSE cases across ALL datasets")
    print(f"Output directory: {OUTPUT_BASE}")
    print(f"Datasets: {list(DATASETS.keys())}")
    print(f"Conditions: {CONDITIONS}")
    print(f"Sound types: {SOUND_TYPES}")
    
    total_all_datasets = 0
    dataset_results = {}
    
    # Process each dataset
    for dataset_name, dataset_path in DATASETS.items():
        if not dataset_path.exists():
            print(f"\n⚠️  Dataset path not found: {dataset_path}")
            continue
            
        total_processed = process_dataset_complete(dataset_name, dataset_path, OUTPUT_BASE)
        dataset_results[dataset_name] = total_processed
        total_all_datasets += total_processed
        
        print(f"  ✅ {dataset_name}: {total_processed} spectrograms")
    
    # Create final summary
    print(f"\n{'='*60}")
    print("FINAL COMPLETE SUMMARY")
    print(f"{'='*60}")
    for dataset_name, count in dataset_results.items():
        print(f"{dataset_name:12}: {count:6} spectrograms")
    print(f"{'Total':12}: {total_all_datasets:6} spectrograms")
    
    # Generate comprehensive summary files
    summary_df, class_balance = create_complete_summary(OUTPUT_BASE)
    
    print(f"\n🎉 COMPLETE spectrogram generation finished!")
    print(f"📁 All spectrograms saved in: {OUTPUT_BASE}")
    
    # Show sample structure
    print(f"\n📂 Output structure:")
    print(f"  {OUTPUT_BASE}/")
    print(f"  ├── original/")
    print(f"  │   ├── deep_coughs/")
    print(f"  │   │   ├── true/original/asthma/")
    print(f"  │   │   ├── true/augmented/asthma/") 
    print(f"  │   │   └── false/asthma/")
    print(f"  │   └── a_vowel/")
    print(f"  │       ├── true/original/diabetes/")
    print(f"  │       ├── true/augmented/diabetes/")
    print(f"  │       └── false/diabetes/")
    print(f"  ├── basic/")
    print(f"  └── ...")

if __name__ == "__main__":
    main()
