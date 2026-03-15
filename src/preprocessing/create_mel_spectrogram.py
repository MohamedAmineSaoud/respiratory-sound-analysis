import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil

def audio_to_spectrogram(input_path, output_path, sr=22050, n_mels=128, hop_length=512, n_fft=2048, image_size=(224, 224)):
    """Convert a WAV file to a mel-spectrogram and save as a PNG image."""
    try:
        # Load audio file
        y, sr = librosa.load(input_path, sr=sr)
        print(f"✓ Loaded audio: {len(y)} samples, {sr} Hz sample rate")
        
        # Compute mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, hop_length=hop_length, n_fft=n_fft, fmax=8000)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Create and save spectrogram
        plt.figure(figsize=(image_size[0]/100, image_size[1]/100))  # Convert pixels to inches at 100 DPI
        librosa.display.specshow(mel_spec_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='mel')
        plt.colorbar(format='%+2.0f dB')
        plt.title(f'Mel Spectrogram: {input_path.stem}')
        plt.tight_layout()
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close()
        print(f"✓ Created: {output_path}")
        
        return True
    except Exception as e:
        print(f"✗ Error processing {input_path}: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def split_dataset(metadata_df, train_ratio=0.7, val_ratio=0.2):
    """Split dataset by participant ID to avoid data leakage."""
    participant_ids = metadata_df['original_participant_id'].unique()
    train_ids, temp_ids = train_test_split(participant_ids, train_size=train_ratio, random_state=42)
    val_ids, test_ids = train_test_split(temp_ids, train_size=val_ratio/(val_ratio + 0.1), random_state=42)
    metadata_df['split'] = metadata_df['original_participant_id'].apply(
        lambda x: 'train' if x in train_ids else ('validation' if x in val_ids else 'test')
    )
    return metadata_df

def organize_files(metadata_df, spectrogram_dir, dataset_dir):
    """Move spectrograms to train/validation/test directories."""
    dataset_dir = Path(dataset_dir)
    for split in ['train', 'validation', 'test']:
        (dataset_dir / split / 'asthma_positive').mkdir(parents=True, exist_ok=True)
    
    for _, row in metadata_df.iterrows():
        src = spectrogram_dir / row['filename']
        dst = dataset_dir / row['split'] / 'asthma_positive' / row['filename']
        if src.exists():
            shutil.move(src, dst)
            print(f"Moved {src} to {dst}")
        else:
            print(f"Warning: Spectrogram not found: {src}")

def main():
    # Get the directory of the script
    script_dir = Path(os.path.dirname(os.path.abspath(__file__)))
    
    # Set up paths
    input_dir = script_dir / "AUGMENTED_ASTHMA"
    spectrogram_dir = script_dir / "SPECTROGRAMS"
    dataset_dir = script_dir / "DATASET"
    spectrogram_dir.mkdir(exist_ok=True)
    
    # Check input directory
    print(f"Checking directory: {input_dir}")
    print(f"Directory exists: {input_dir.exists()}")
    wav_files = list(input_dir.glob('*.wav'))
    print(f"Total WAV files found: {len(wav_files)}")
    print("Sample file names:", [f.name for f in wav_files[:5]])
    
    # Process files and create metadata
    file_count = 0
    metadata = []
    for wav_file in wav_files:
        if wav_file.suffix == ".wav":
            file_count += 1
            print(f"Found file: {wav_file.name}")
            output_path = spectrogram_dir / f"{wav_file.stem}_mel_spectrogram.png"
            success = audio_to_spectrogram(wav_file, output_path)
            
            if success:
                metadata.append({
                    'filename': f"{wav_file.stem}_mel_spectrogram.png",
                    'original_participant_id': wav_file.stem.split('_aug_')[0],
                    'augmentation_variant': wav_file.stem.split('_aug_')[1] if '_aug_' in wav_file.stem else 'original',
                    'label': 'asthma_positive',
                    'split': 'train'  # Placeholder
                })
    
    # Create and split metadata
    metadata_df = pd.DataFrame(metadata)
    if not metadata_df.empty:
        metadata_df = split_dataset(metadata_df)
        metadata_df.to_csv(script_dir / "spectrogram_metadata.csv", index=False)
        print(f"Metadata saved: {script_dir / 'spectrogram_metadata.csv'}")
        
        # Organize files into train/validation/test
        organize_files(metadata_df, spectrogram_dir, dataset_dir)
    else:
        print("No spectrograms generated; metadata not created.")
    
    print(f"Total WAV files processed: {file_count}")
    print(f"Total spectrograms created: {len(list(dataset_dir.rglob('*.png')))}")
    print(f"Spectrograms organized in: {dataset_dir}")

if __name__ == "__main__":
    main()
