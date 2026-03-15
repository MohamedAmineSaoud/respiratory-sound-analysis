#!/usr/bin/env python3
"""
Generate mel-spectrograms for ALL 5 augmented datasets and ALL medical conditions.
Processes original + augmented files across deep_coughs, shallow_coughs, breathing, and vowels.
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
DURATION = 2.0  # Target duration in seconds

# Base paths
BASE_DATA_PATH = Path("/home/amine/Coswara-Data")
OUTPUT_BASE = BASE_DATA_PATH / "spectrograms"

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
# Spectrogram generation functions
# ----------------------------------------------------------------------
def load_and_preprocess_audio(file_path, target_duration=DURATION):
    """Load audio and ensure consistent duration"""
    try:
        y, sr = librosa.load(file_path, sr=SR)
        
        # Calculate target length
        target_length = int(target_duration * sr)
        
        if len(y) > target_length:
            # Take middle section for longer files
            start = (len(y) - target_length) // 2
            y = y[start:start + target_length]
        elif len(y) < target_length:
            # Pad shorter files with silence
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
    
    # Create spectrogram with better visual properties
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
    
    # Remove axes and save
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=dpi)
    plt.close(fig)
    
    # Resize to exact dimensions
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
# Dataset processing functions
# ----------------------------------------------------------------------
def process_dataset(dataset_name, dataset_path, output_base):
    """Process all files in a dataset"""
    print(f"\n{'='*60}")
    print(f"Processing dataset: {dataset_name.upper()}")
    print(f"{'='*60}")
    
    total_processed = 0
    
    for condition in CONDITIONS:
        print(f"\n  Condition: {condition}")
        
        for sound_type in SOUND_TYPES:
            # Define input paths
            original_dir = dataset_path / sound_type / "high_quality" / f"true_{condition}"
            augmented_dir = dataset_path / sound_type / f"true_{condition}_augmented"
            
            # Create output directories
            orig_output_dir = output_base / dataset_name / sound_type / "original" / condition
            aug_output_dir = output_base / dataset_name / sound_type / "augmented" / condition
            orig_output_dir.mkdir(parents=True, exist_ok=True)
            aug_output_dir.mkdir(parents=True, exist_ok=True)
            
            # Process original files
            if original_dir.exists():
                original_files = list(original_dir.glob("*.wav"))
                print(f"    {sound_type}: {len(original_files)} original files")
                
                for wav_file in tqdm(original_files, desc=f"      Original {sound_type}", leave=False):
                    output_file = orig_output_dir / f"{wav_file.stem}.png"
                    if process_audio_file(wav_file, output_file):
                        total_processed += 1
            
            # Process augmented files
            if augmented_dir.exists():
                augmented_files = list(augmented_dir.glob("*.wav"))
                print(f"    {sound_type}: {len(augmented_files)} augmented files")
                
                for wav_file in tqdm(augmented_files, desc=f"      Augmented {sound_type}", leave=False):
                    output_file = aug_output_dir / f"{wav_file.stem}.png"
                    if process_audio_file(wav_file, output_file):
                        total_processed += 1
    
    return total_processed

def create_dataset_summary(output_base):
    """Create summary of generated spectrograms"""
    summary = []
    
    for dataset_name in DATASETS.keys():
        dataset_dir = output_base / dataset_name
        if not dataset_dir.exists():
            continue
            
        for sound_type in SOUND_TYPES:
            sound_dir = dataset_dir / sound_type
            if not sound_dir.exists():
                continue
                
            for version in ["original", "augmented"]:
                version_dir = sound_dir / version
                if not version_dir.exists():
                    continue
                    
                for condition in CONDITIONS:
                    condition_dir = version_dir / condition
                    if condition_dir.exists():
                        num_files = len(list(condition_dir.glob("*.png")))
                        if num_files > 0:
                            summary.append({
                                'dataset': dataset_name,
                                'sound_type': sound_type,
                                'version': version,
                                'condition': condition,
                                'file_count': num_files
                            })
    
    summary_df = pd.DataFrame(summary)
    
    if not summary_df.empty:
        # Save detailed summary
        summary_df.to_csv(output_base / "spectrogram_summary.csv", index=False)
        
        # Create pivot table for better overview
        pivot_table = summary_df.pivot_table(
            values='file_count', 
            index=['dataset', 'sound_type', 'version'],
            columns='condition', 
            aggfunc='sum',
            fill_value=0
        )
        pivot_table.to_csv(output_base / "spectrogram_pivot_table.csv")
        
        print(f"\n{'='*60}")
        print("SPECTROGRAM GENERATION SUMMARY")
        print(f"{'='*60}")
        print(f"Total spectrograms generated: {summary_df['file_count'].sum()}")
        print(f"\nDetailed summary saved to: {output_base / 'spectrogram_summary.csv'}")
        print(f"Pivot table saved to: {output_base / 'spectrogram_pivot_table.csv'}")
        
        return summary_df, pivot_table
    else:
        print("No spectrograms found!")
        return None, None

# ----------------------------------------------------------------------
# Main execution
# ----------------------------------------------------------------------
def main():
    # Create output directory
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    
    print("Starting spectrogram generation for ALL datasets and conditions...")
    print(f"Output directory: {OUTPUT_BASE}")
    print(f"Datasets to process: {list(DATASETS.keys())}")
    print(f"Conditions: {CONDITIONS}")
    print(f"Sound types: {SOUND_TYPES}")
    
    total_all_datasets = 0
    dataset_results = {}
    
    # Process each dataset
    for dataset_name, dataset_path in DATASETS.items():
        if not dataset_path.exists():
            print(f"\n⚠️  Dataset path not found: {dataset_path}")
            continue
            
        output_dir = OUTPUT_BASE / dataset_name
        total_processed = process_dataset(dataset_name, dataset_path, OUTPUT_BASE)
        dataset_results[dataset_name] = total_processed
        total_all_datasets += total_processed
        
        print(f"  ✅ {dataset_name}: {total_processed} spectrograms")
    
    # Create final summary
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    for dataset_name, count in dataset_results.items():
        print(f"{dataset_name:12}: {count:6} spectrograms")
    print(f"{'Total':12}: {total_all_datasets:6} spectrograms")
    
    # Generate summary files
    summary_df, pivot_table = create_dataset_summary(OUTPUT_BASE)
    
    print(f"\n🎉 Spectrogram generation complete!")
    print(f"📁 All spectrograms saved in: {OUTPUT_BASE}")
    print(f"📊 Organization: dataset/sound_type/version/condition/")
    
    # Sample of output structure
    print(f"\n📂 Sample output structure:")
    print(f"  {OUTPUT_BASE}/")
    print(f"  ├── original/")
    print(f"  │   ├── deep_coughs/")
    print(f"  │   │   ├── original/asthma/")
    print(f"  │   │   └── augmented/asthma/")
    print(f"  │   └── shallow_breathing/")
    print(f"  │       ├── original/diabetes/")
    print(f"  │       └── augmented/diabetes/")
    print(f"  ├── basic/")
    print(f"  └── ...")

if __name__ == "__main__":
    main()
