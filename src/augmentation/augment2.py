import librosa
import numpy as np
import soundfile as sf
from audiomentations import Compose, AddGaussianNoise, PitchShift, TimeStretch
import pandas as pd
from pathlib import Path
import os

def create_augmentation_pipelines():
    """Create different augmentation pipelines for variety"""
    return {
        'subtle': Compose([
            AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.01, p=0.6),
            PitchShift(min_semitones=-1, max_semitones=1, p=0.5),
        ]),
        'moderate': Compose([
            AddGaussianNoise(min_amplitude=0.002, max_amplitude=0.015, p=0.7),
            PitchShift(min_semitones=-2, max_semitones=2, p=0.6),
            TimeStretch(min_rate=0.9, max_rate=1.1, p=0.4),
        ]),
        'background_mix': Compose([
            PitchShift(min_semitones=-1, max_semitones=1, p=0.5),
            TimeStretch(min_rate=0.95, max_rate=1.05, p=0.3),
        ])
    }

def augment_audio_file(input_path, output_dir, participant_id, num_variants=9):
    """Generate augmented versions of a single audio file"""
    y, sr = librosa.load(input_path, sr=22050)
    augmentation_pipelines = create_augmentation_pipelines()
    augmented_files = []
    
    for i in range(num_variants):
        if i < 3:
            augmenter = augmentation_pipelines['subtle']
        elif i < 6:
            augmenter = augmentation_pipelines['moderate']
        else:
            augmenter = augmentation_pipelines['background_mix']
        
        augmented_audio = augmenter(samples=y, sample_rate=sr)
        output_filename = f"{participant_id}_aug_{i+1}.wav"
        output_path = output_dir / output_filename
        sf.write(output_path, augmented_audio, sr)
        augmented_files.append(output_filename)
    
    return augmented_files

def main():
    # Get the directory of the script
    script_dir = Path(os.path.dirname(os.path.abspath(__file__)))
    
    # Load your master list
    try:
        master_df = pd.read_csv(script_dir / "master_high_quality_participants.csv")
        print("CSV columns:", master_df.columns)
        print("Sample data:", master_df[['id', 'has_asthma']].head())
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return
    
    # Get only asthmatic participants
    asthmatic_participants = master_df[master_df['has_asthma'] == True]
    print(f"Found {len(asthmatic_participants)} asthmatic participants")
    print("Sample CSV IDs:", asthmatic_participants['id'].head().tolist())
    
    # Set up paths relative to script directory
    source_audio_dir = script_dir / "ALL_COUGH_FILES" / "filtered_high_quality_coughs"
    output_augmented_dir = script_dir / "AUGMENTED_ASTHMA"
    output_augmented_dir.mkdir(exist_ok=True)
    
    # Check if directory exists
    print(f"Source directory: {source_audio_dir}")
    print(f"Directory exists: {source_audio_dir.exists()}")
    
    # List all WAV files in the directory
    if source_audio_dir.exists():
        wav_files = list(source_audio_dir.glob('*.wav'))
        print(f"Total WAV files found: {len(wav_files)}")
        print("Sample file names:", [f.name for f in wav_files[:5]])
        # Extract IDs from file names
        file_ids = {f.stem.split('_cough-heavy')[0] for f in wav_files}
        print("Sample file IDs:", list(file_ids)[:5])
        
        # Compare with CSV IDs
        csv_ids = set(asthmatic_participants['id'])
        matching_ids = csv_ids.intersection(file_ids)
        missing_ids = csv_ids - file_ids
        print(f"Matching IDs (CSV and files): {len(matching_ids)}")
        print("Sample matching IDs:", list(matching_ids)[:5])
        print(f"Missing IDs (in CSV but not in files): {len(missing_ids)}")
        print("Sample missing IDs:", list(missing_ids)[:5])
        
        # Check specific file from error output
        test_id = "lN6Y7317RFS0apVdnffs95djXIj1"
        test_file = source_audio_dir / f"{test_id}_cough-heavy.wav"
        print(f"Checking specific file: {test_file}")
        print(f"File exists: {test_file.exists()}")
    else:
        print("Error: Source directory does not exist. Please check the path.")
        return
    
    print(f"Starting augmentation for {len(asthmatic_participants)} asthmatic participants...")
    
    # Track all augmented files
    all_augmented_files = []
    
    for _, participant in asthmatic_participants.iterrows():
        participant_id = participant['id']
        
        # Find the original audio file
        original_filename = f"{participant_id}_cough-heavy.wav"
        original_path = source_audio_dir / original_filename
        
        print(f"Looking for file: {original_path}")
        if original_path.exists():
            print(f"Augmenting: {participant_id}")
            try:
                augmented_files = augment_audio_file(
                    original_path, 
                    output_augmented_dir, 
                    participant_id,
                    num_variants=9
                )
                all_augmented_files.extend(augmented_files)
            except Exception as e:
                print(f"Error augmenting {participant_id}: {e}")
        else:
            print(f"Warning: Original file not found for {participant_id}: {original_path}")
    
    # Save augmentation manifest
    manifest_df = pd.DataFrame({
        'filename': all_augmented_files,
        'original_participant_id': [f.split('_aug_')[0] for f in all_augmented_files],
        'is_augmented': True,
        'has_asthma': True
    })
    manifest_df.to_csv(script_dir / "augmentation_manifest.csv", index=False)
    
    print(f"Augmentation complete! Created {len(all_augmented_files)} synthetic samples.")
    print(f"Files saved in: {output_augmented_dir}")

if __name__ == "__main__":
    main()
