import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil
import os

def balance_split(metadata_df, train_ratio=0.7, val_ratio=0.2, pos_ratio=0.31):
    """Split dataset by participant ID and balance to 31% positive, 69% negative."""
    # Group by participant ID
    participant_ids = metadata_df['original_participant_id'].unique()
    train_ids, temp_ids = train_test_split(participant_ids, train_size=train_ratio, random_state=42)
    val_ids, test_ids = train_test_split(temp_ids, train_size=val_ratio/(val_ratio + 0.1), random_state=42)
    
    # Initialize split columns
    metadata_df['split'] = metadata_df['original_participant_id'].apply(
        lambda x: 'train' if x in train_ids else ('validation' if x in val_ids else 'test')
    )
    
    # Balance each split to 31% positive, 69% negative
    splits = ['train', 'validation', 'test']
    ratios = [train_ratio, val_ratio, 0.1]
    balanced_df = pd.DataFrame()
    
    for split, ratio in zip(splits, ratios):
        split_df = metadata_df[metadata_df['split'] == split].copy()
        pos_df = split_df[split_df['label'] == 'asthma_positive']
        neg_df = split_df[split_df['label'] == 'asthma_negative']
        
        # Calculate target counts
        total_target = int(len(metadata_df) * ratio)
        pos_target = int(total_target * pos_ratio)
        neg_target = total_target - pos_target
        
        # Sample to achieve target counts
        pos_sample = pos_df.sample(n=min(len(pos_df), pos_target), random_state=42)
        neg_sample = neg_df.sample(n=min(len(neg_df), neg_target), random_state=42)
        
        balanced_df = pd.concat([balanced_df, pos_sample, neg_sample])
    
    return balanced_df

def organize_files(metadata_df, aug_spec_dir, orig_spec_dir, dataset_dir):
    """Move spectrograms to train/validation/test directories."""
    dataset_dir = Path(dataset_dir)
    for split in ['train', 'validation', 'test']:
        for label in ['asthma_positive', 'asthma_negative']:
            (dataset_dir / split / label).mkdir(parents=True, exist_ok=True)
    
    for _, row in metadata_df.iterrows():
        # Determine source directory
        if row['augmentation_variant'] != 'original':
            src = aug_spec_dir / row['filename']
        else:
            src = orig_spec_dir / row['filename']
        
        dst = dataset_dir / row['split'] / row['label'] / row['filename']
        if src.exists():
            shutil.move(src, dst)
            print(f"Moved {src} to {dst}")
        else:
            print(f"Warning: Spectrogram not found: {src}")

def main():
    # Set up paths
    script_dir = Path(os.path.dirname(os.path.abspath(__file__)))
    aug_spec_dir = script_dir / "mel_spectrograms"
    orig_spec_dir = script_dir / "ALL_COUGH_FILES" / "mel_spectrograms"
    dataset_dir = script_dir / "DATASET"
    metadata_path = script_dir / "spectrogram_metadata.csv"
    
    # Check directories
    print(f"Checking augmented spectrogram directory: {aug_spec_dir}")
    print(f"Directory exists: {aug_spec_dir.exists()}")
    print(f"Checking original spectrogram directory: {orig_spec_dir}")
    print(f"Directory exists: {orig_spec_dir.exists()}")
    
    # Load participant metadata
    try:
        master_df = pd.read_csv(script_dir / "master_high_quality_participants.csv")
        print("CSV columns:", master_df.columns)
        print("Sample data:", master_df[['id', 'has_asthma']].head())
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return
    
    # Collect augmented spectrograms (all asthma_positive)
    aug_spec_files = list(aug_spec_dir.glob('*.png'))
    print(f"Total augmented spectrograms found: {len(aug_spec_files)}")
    print("Sample augmented spectrograms:", [f.name for f in aug_spec_files[:5]])
    
    # Collect original spectrograms (mixed labels)
    orig_spec_files = list(orig_spec_dir.glob('*.png'))
    print(f"Total original spectrograms found: {len(orig_spec_files)}")
    print("Sample original spectrograms:", [f.name for f in orig_spec_files[:5]])
    
    # Create metadata
    metadata = []
    
    # Process augmented spectrograms
    for spec_file in aug_spec_files:
        if spec_file.suffix == ".png":
            print(f"Found augmented spectrogram: {spec_file.name}")
            metadata.append({
                'filename': spec_file.name,
                'original_participant_id': spec_file.stem.split('_mel_spectrogram')[0].split('_aug_')[0],
                'augmentation_variant': spec_file.stem.split('_mel_spectrogram')[0].split('_aug_')[1] if '_aug_' in spec_file.stem else 'original',
                'label': 'asthma_positive',
                'split': 'train'  # Placeholder
            })
    
    # Process original spectrograms
    for spec_file in orig_spec_files:
        if spec_file.suffix == ".png":
            participant_id = spec_file.stem.split('_mel_spectrogram')[0].split('_cough-heavy')[0]
            print(f"Found original spectrogram: {spec_file.name}")
            label = 'asthma_positive' if participant_id in master_df[master_df['has_asthma'] == True]['id'].values else 'asthma_negative'
            metadata.append({
                'filename': spec_file.name,
                'original_participant_id': participant_id,
                'augmentation_variant': 'original',
                'label': label,
                'split': 'train'  # Placeholder
            })
    
    # Create and balance metadata
    metadata_df = pd.DataFrame(metadata)
    if not metadata_df.empty:
        balanced_df = balance_split(metadata_df, train_ratio=0.7, val_ratio=0.2, pos_ratio=0.31)
        balanced_df.to_csv(metadata_path, index=False)
        print(f"Metadata saved: {metadata_path}")
        
        # Organize files
        organize_files(balanced_df, aug_spec_dir, orig_spec_dir, dataset_dir)
    else:
        print("No spectrograms found; metadata not created.")
    
    # Verify counts
    total_specs = len(list(dataset_dir.rglob('*.png')))
    train_specs = len(list((dataset_dir / 'train').rglob('*.png')))
    val_specs = len(list((dataset_dir / 'validation').rglob('*.png')))
    test_specs = len(list((dataset_dir / 'test').rglob('*.png')))
    print(f"Total spectrograms organized: {total_specs}")
    print(f"Train spectrograms: {train_specs}")
    print(f"Validation spectrograms: {val_specs}")
    print(f"Test spectrograms: {test_specs}")
    
    # Verify class balance
    for split in ['train', 'validation', 'test']:
        split_df = balanced_df[balanced_df['split'] == split]
        pos_count = len(split_df[split_df['label'] == 'asthma_positive'])
        neg_count = len(split_df[split_df['label'] == 'asthma_negative'])
        total = pos_count + neg_count
        pos_ratio = pos_count / total if total > 0 else 0
        print(f"{split.capitalize()} split: {pos_count} positive ({pos_ratio:.2%}), {neg_count} negative ({1-pos_ratio:.2%})")

if __name__ == "__main__":
    main()
