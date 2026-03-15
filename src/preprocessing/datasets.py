#!/usr/bin/env python3
"""
Create datasets separated by SOUND TYPE for each condition
Two dataset types: ORIGINAL_ONLY and AUGMENTED_INCLUDED
85% train, 15% validation for each condition × sound type combination
"""

import os
import numpy as np
import pandas as pd
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
BASE_DATA_PATH = Path("/home/amine/Coswara-Data")
SPECTROGRAM_SOURCE = BASE_DATA_PATH / "spectrograms_complete"
OUTPUT_BASE = BASE_DATA_PATH / "sound_separated_datasets"

DATASET_TYPES = {
    "ORIGINAL_ONLY": {"include_augmented": False},
    "AUGMENTED_INCLUDED": {"include_augmented": True}
}

CONDITIONS = ['asthma', 'BreathingDiff', 'diabetes', 'fever', 'HyperTension', 'SoreThroat']
SOUND_TYPES = ['deep_coughs', 'shallow_coughs', 'deep_breathing', 'shallow_breathing', 'e_vowel', 'a_vowel', 'o_vowel']

TRAIN_RATIO = 0.85
VAL_RATIO = 0.15
SEED = 42

# ----------------------------------------------------------------------
# Sound-separated dataset creation
# ----------------------------------------------------------------------
def get_sound_type_files(dataset_type, condition, sound_type):
    """Get files for a specific condition and sound type"""
    files = []
    
    source_dir = SPECTROGRAM_SOURCE / "original" / sound_type
    
    # TRUE original files for this sound type
    true_orig_dir = source_dir / "true" / "original" / condition
    if true_orig_dir.exists():
        true_files = list(true_orig_dir.glob("*.png"))
        files.extend([(f, "true") for f in true_files])
    
    # TRUE augmented files for this sound type (only for AUGMENTED_INCLUDED)
    if dataset_type == "AUGMENTED_INCLUDED":
        true_aug_dir = source_dir / "true" / "augmented" / condition
        if true_aug_dir.exists():
            true_aug_files = list(true_aug_dir.glob("*.png"))
            files.extend([(f, "true") for f in true_aug_files])
    
    # FALSE files for this sound type
    false_dir = source_dir / "false" / condition
    if false_dir.exists():
        false_files = list(false_dir.glob("*.png"))
        files.extend([(f, "false") for f in false_files])
    
    return files

def create_sound_separated_datasets(dataset_name, dataset_config):
    """Create datasets for each condition × sound type combination"""
    print(f"\n{'='*60}")
    print(f"Creating {dataset_name} datasets - SEPARATED BY SOUND TYPE")
    print(f"{'='*60}")
    
    total_files_copied = 0
    combination_stats = {}
    
    for condition in CONDITIONS:
        print(f"\n  Condition: {condition}")
        combination_stats[condition] = {}
        
        for sound_type in SOUND_TYPES:
            print(f"    Sound type: {sound_type}")
            
            # Get files for this specific condition × sound type combination
            files = get_sound_type_files(dataset_name, condition, sound_type)
            
            if not files:
                print(f"      ⚠️  No files found")
                continue
            
            # Split into train/validation (stratified by class)
            true_files = [f for f, label in files if label == "true"]
            false_files = [f for f, label in files if label == "false"]
            
            true_train, true_val = train_test_split(
                true_files, test_size=VAL_RATIO, random_state=SEED, shuffle=True
            ) if true_files else ([], [])
            
            false_train, false_val = train_test_split(
                false_files, test_size=VAL_RATIO, random_state=SEED, shuffle=True
            ) if false_files else ([], [])
            
            train_files = [(f, "true") for f in true_train] + [(f, "false") for f in false_train]
            val_files = [(f, "true") for f in true_val] + [(f, "false") for f in false_val]
            
            # Create directory structure: dataset/condition_soundtype/
            combo_name = f"{condition}_{sound_type}"
            combo_path = OUTPUT_BASE / dataset_name / combo_name
            train_path = combo_path / "train"
            val_path = combo_path / "val"
            
            train_path.mkdir(parents=True, exist_ok=True)
            val_path.mkdir(parents=True, exist_ok=True)
            
            # Copy train files
            for file_path, label in train_files:
                new_filename = f"{label}_{file_path.name}"
                dest_path = train_path / new_filename
                shutil.copy2(file_path, dest_path)
                total_files_copied += 1
            
            # Copy validation files
            for file_path, label in val_files:
                new_filename = f"{label}_{file_path.name}"
                dest_path = val_path / new_filename
                shutil.copy2(file_path, dest_path)
                total_files_copied += 1
            
            # Store statistics
            combination_stats[condition][sound_type] = {
                "train": len(train_files),
                "val": len(val_files),
                "total": len(train_files) + len(val_files)
            }
            
            print(f"      Files: {len(files)} → Train: {len(train_files)}, Val: {len(val_files)}")
    
    return total_files_copied, combination_stats

def create_sound_type_summary(datasets_stats):
    """Create detailed summary for sound-separated datasets"""
    summary_data = []
    
    for dataset_name, stats in datasets_stats.items():
        total_files = stats['total_files']
        combination_stats = stats['combination_stats']
        
        for condition, sound_types in combination_stats.items():
            for sound_type, counts in sound_types.items():
                summary_data.append({
                    'dataset': dataset_name,
                    'condition': condition,
                    'sound_type': sound_type,
                    'train_files': counts['train'],
                    'val_files': counts['val'],
                    'total_files': counts['total'],
                    'train_ratio': counts['train'] / counts['total'] if counts['total'] > 0 else 0
                })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(OUTPUT_BASE / "sound_separated_summary.csv", index=False)
    
    # Create overview by sound type
    sound_overview = summary_df.groupby(['dataset', 'sound_type']).agg({
        'train_files': 'sum',
        'val_files': 'sum',
        'total_files': 'sum'
    }).reset_index()
    
    sound_overview.to_csv(OUTPUT_BASE / "sound_type_overview.csv", index=False)
    
    return summary_df, sound_overview

# ----------------------------------------------------------------------
# Main execution
# ----------------------------------------------------------------------
def main():
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    
    print("Creating SOUND-SEPARATED datasets...")
    print(f"Each condition × sound type will have its own dataset")
    print(f"Source: {SPECTROGRAM_SOURCE}")
    print(f"Output: {OUTPUT_BASE}")
    
    if not SPECTROGRAM_SOURCE.exists():
        print(f"❌ ERROR: Source directory not found: {SPECTROGRAM_SOURCE}")
        print("Please run the spectrogram generation first!")
        return
    
    datasets_stats = {}
    
    # Create both dataset types
    for dataset_name, dataset_config in DATASET_TYPES.items():
        total_files, combination_stats = create_sound_separated_datasets(dataset_name, dataset_config)
        datasets_stats[dataset_name] = {
            'total_files': total_files,
            'combination_stats': combination_stats
        }
        print(f"  ✅ {dataset_name}: {total_files} total files")
    
    # Create comprehensive summary
    summary_df, sound_overview = create_sound_type_summary(datasets_stats)
    
    print(f"\n{'='*60}")
    print("SOUND-SEPARATED DATASET CREATION COMPLETE!")
    print(f"{'='*60}")
    
    # Print final structure
    print(f"\n📁 SOUND-SEPARATED STRUCTURE:")
    print(f"{OUTPUT_BASE}/")
    print(f"├── ORIGINAL_ONLY/")
    print(f"│   ├── asthma_deep_coughs/")
    print(f"│   │   ├── train/")
    print(f"│   │   │   ├── true_*.png")
    print(f"│   │   │   └── false_*.png")
    print(f"│   │   └── val/")
    print(f"│   ├── asthma_a_vowel/")
    print(f"│   │   ├── train/")
    print(f"│   │   └── val/")
    print(f"│   ├── diabetes_deep_coughs/")
    print(f"│   │   ├── train/")
    print(f"│   │   └── val/")
    print(f"│   └── ... (6 conditions × 7 sound types = 42 datasets)")
    print(f"├── AUGMENTED_INCLUDED/")
    print(f"│   ├── asthma_deep_coughs/")
    print(f"│   │   ├── train/")
    print(f"│   │   └── val/")
    print(f"│   └── ...")
    print(f"├── sound_separated_summary.csv")
    print(f"└── sound_type_overview.csv")
    
    # Print dataset count
    total_combinations = len(CONDITIONS) * len(SOUND_TYPES) * len(DATASET_TYPES)
    print(f"\n📊 Created {total_combinations} separate datasets:")
    print(f"   - {len(CONDITIONS)} conditions")
    print(f"   - {len(SOUND_TYPES)} sound types") 
    print(f"   - {len(DATASET_TYPES)} dataset types")
    print(f"   = {total_combinations} total datasets")
    
    print(f"\n🎉 Now you can analyze which sound types work best for each condition!")
    print(f"Example: Compare asthma_deep_coughs vs asthma_a_vowel for asthma detection")

if __name__ == "__main__":
    main()
