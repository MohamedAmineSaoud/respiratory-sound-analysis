import librosa
import numpy as np
import soundfile as sf
from audiomentations import Compose, AddGaussianNoise, PitchShift, TimeStretch
import pandas as pd
from pathlib import Path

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
    # Load audio
    y, sr = librosa.load(input_path, sr=22050)
    
    augmentation_pipelines = create_augmentation_pipelines()
    
    augmented_files = []
    
    for i in range(num_variants):
        # Choose augmentation strategy based on variant number
        if i < 3:
            augmenter = augmentation_pipelines['subtle']
        elif i < 6:
            augmenter = augmentation_pipelines['moderate']
        else:
            augmenter = augmentation_pipelines['background_mix']
        
        # Apply augmentation
        augmented_audio = augmenter(samples=y, sample_rate=sr)
        
        # Create output filename
        output_filename = f"{participant_id}_aug_{i+1}.wav"
        output_path = output_dir / output_filename
        
        # Save augmented audio
        sf.write(output_path, augmented_audio, sr)
        augmented_files.append(output_filename)
    
    return augmented_files

def main():
    # Load your master list
    master_df = pd.read_csv("master_high_quality_participants.csv")
    
    # Get only asthmatic participants
    asthmatic_participants = master_df[master_df['has_asthma'] == True]
    
    # Set up paths
   source_audio_dir = Path("./ALL_COUGH_FILES/filtered_high_quality_coughs")
    output_augmented_dir = Path("./AUGMENTED_ASTHMA")
    output_augmented_dir.mkdir(exist_ok=True)
    
    print(f"Starting augmentation for {len(asthmatic_participants)} asthmatic participants...")
    
    # Track all augmented files
    all_augmented_files = []
    
    for _, participant in asthmatic_participants.iterrows():
        participant_id = participant['id']
        
        # Find the original audio file
        original_filename = f"{id}_cough-heavy.wav"
        original_path = source_audio_dir / original_filename
        
        if original_path.exists():
            print(f"Augmenting: {participant_id}")
            
            # Generate augmented versions
            augmented_files = augment_audio_file(
                original_path, 
                output_augmented_dir, 
                participant_id,
                num_variants=9  # Adjust based on your calculation
            )
            
            all_augmented_files.extend(augmented_files)
        else:
            print(f"Warning: Original file not found for {participant_id}")
    
    # Save augmentation manifest
    manifest_df = pd.DataFrame({
        'filename': all_augmented_files,
        'original_participant_id': [f.split('_aug_')[0] for f in all_augmented_files],
        'is_augmented': True,
        'has_asthma': True
    })
    manifest_df.to_csv("augmentation_manifest.csv", index=False)
    
    print(f"Augmentation complete! Created {len(all_augmented_files)} synthetic samples.")
    print(f"Files saved in: {output_augmented_dir}")

if __name__ == "__main__":
    main()
