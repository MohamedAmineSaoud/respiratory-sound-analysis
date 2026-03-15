import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil
import os

def split_dataset(metadata_df, train_ratio=0.7, val_ratio=0.2):
    """Split dataset by participant ID, using all spectrograms."""
    # Group by participant ID
    participant_ids = metadata_df['original_participant_id'].unique()
    train_ids, temp_ids = train_test_split(participant_ids, train_size=train_ratio, random_state=42)
    val_ids, test_ids = train_test_split(temp_ids, train_size=val_ratio/(val_ratio + 0.1), random_state=42)
    
    # Assign splits
    metadata_df['split'] = metadata_df['original_participant_id'].apply(
        lambda x: 'train' if x in train_ids else ('validation' if x in val_ids else 'test')
    )
    
    return metadata_df

def organize_files(metadata_df, aug_spec_dir, orig_spec_dir, dataset_dir):
    """Copy spectrograms to train/validation/test directories."""
    dataset_dir = Path(dataset_dir)
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    for split in ['train', 'validation', 'test']:
        for label in ['asthma_positive', 'asthma_negative']:
            (dataset_dir / split / label).mkdir(parents=True, exist_ok=True)
    
    for _, row in metadata_df.iterrows():
        src = aug_spec_dir / row['filename'] if row['augmentation_variant'] != 'original' else orig_spec_dir / row['filename']
        dst = dataset_dir / row['split'] / row['label'] / row['filename']
        if src.exists():
            shutil.copy(src, dst)
            print(f"Copied {src} to {dst}")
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
    aug_spec_files = list(aug_spec_dir.glob('*.png'))
    print(f"Total augmented spectrograms found: {len(aug_spec_files)}")
    print("Sample augmented spectrograms:", [f.name for f in aug_spec_files[:5]])
    
    print(f"Checking original spectrogram directory: {orig_spec_dir}")
    print(f"Directory exists: {orig_spec_dir.exists()}")
    orig_spec_files = list(orig_spec_dir.glob('*.png'))
    print(f"Total original spectrograms found: {len(orig_spec_files)}")
    print("Sample original spectrograms:", [f.name for f in orig_spec_files[:5]])
    
    # Load participant metadata
    try:
        master_df = pd.read_csv(script_dir / "master_high_quality_participants.csv")
        print("CSV columns:", master_df.columns)
        print("Sample data:", master_df[['id', 'has_asthma']].head())
        valid_ids = set(master_df['id'])
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return
    
    # Create metadata
    metadata = []
    
    # Process augmented spectrograms (all asthma_positive)
    for spec_file in aug_spec_files:
        if spec_file.suffix == ".png":
            participant_id = spec_file.stem.split('_mel_spectrogram')[0].split('_aug_')[0]
            aug_variant = spec_file.stem.split('_mel_spectrogram')[0].split('_aug_')[1] if '_aug_' in spec_file.stem else 'original'
            if participant_id in valid_ids and master_df[master_df['id'] == participant_id]['has_asthma'].iloc[0]:
                metadata.append({
                    'filename': spec_file.name,
                    'original_participant_id': participant_id,
                    'augmentation_variant': aug_variant,
                    'label': 'asthma_positive',
                    'split': 'train'  # Placeholder
                })
            else:
                print(f"Warning: Skipping {spec_file.name}, participant {participant_id} not in master CSV or not asthmatic")
    
    # Process original spectrograms
    for spec_file in orig_spec_files:
        if spec_file.suffix == ".png":
            participant_id = spec_file.stem.split('_mel_spectrogram')[0].split('_cough-heavy')[0]
            if participant_id in valid_ids:
                label = 'asthma_positive' if master_df[master_df['id'] == participant_id]['has_asthma'].iloc[0] else 'asthma_negative'
                metadata.append({
                    'filename': spec_file.name,
                    'original_participant_id': participant_id,
                    'augmentation_variant': 'original',
                    'label': label,
                    'split': 'train'  # Placeholder
                })
            else:
                print(f"Warning: Skipping {spec_file.name}, participant {participant_id} not in master CSV")
    
    # Create and split metadata
    metadata_df = pd.DataFrame(metadata)
    if not metadata_df.empty:
        metadata_df = metadata_df.drop_duplicates(subset=['filename'])
        print(f"Total unique spectrograms in metadata: {len(metadata_df)}")
        
        split_df = split_dataset(metadata_df, train_ratio=0.7, val_ratio=0.2)
        split_df.to_csv(metadata_path, index=False)
        print(f"Metadata saved: {metadata_path}")
        
        # Organize files
        organize_files(split_df, aug_spec_dir, orig_spec_dir, dataset_dir)
    else:
        print("No spectrograms found; metadata not created.")
        return
    
    # Verify counts and balance
    total_specs = len(list(dataset_dir.rglob('*.png')))
    for split in ['train', 'validation', 'test']:
        split_dir = dataset_dir / split
        split_specs = len(list(split_dir.rglob('*.png')))
        pos_specs = len(list((split_dir / 'asthma_positive').rglob('*.png')))
        neg_specs = len(list((split_dir / 'asthma_negative').rglob('*.png')))
        total = pos_specs + neg_specs
        pos_ratio = pos_specs / total if total > 0 else 0
        print(f"{split.capitalize()} split: {split_specs} total, {pos_specs} positive ({pos_ratio:.2%}), {neg_specs} negative ({1-pos_ratio:.2%})")
    
    # Check for remaining files
    aug_remaining = len(list(aug_spec_dir.glob('*.png')))
    orig_remaining = len(list(orig_spec_dir.glob('*.png')))
    print(f"Remaining spectrograms in {aug_spec_dir}: {aug_remaining}")
    print(f"Remaining spectrograms in {orig_spec_dir}: {orig_remaining}")

if __name__ == "__main__":
    main()
