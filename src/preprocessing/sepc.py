import os
import librosa
import matplotlib.pyplot as plt
import numpy as np

# Create spectrograms directory
output_dir = "mel_spectrograms"
os.makedirs(output_dir, exist_ok=True)

input_dir = "AUGMENTED_ASTHMA"

print(f"Checking directory: {input_dir}")
print(f"Files in directory: {os.listdir(input_dir)}")

file_count = 0
for filename in os.listdir(input_dir):
    print(f"Found file: {filename}")
    if filename.endswith(".wav"):
        file_count += 1
        try:
            filepath = os.path.join(input_dir, filename)
            print(f"Processing: {filepath}")
            
            # Check if file exists and is readable
            if not os.path.exists(filepath):
                print(f"✗ File doesn't exist: {filepath}")
                continue
                
            # Load audio file
            y, sr = librosa.load(filepath)
            print(f"✓ Loaded audio: {len(y)} samples, {sr} Hz sample rate")
            
            # Create Mel spectrogram
            plt.figure(figsize=(10, 4))
            mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            librosa.display.specshow(mel_spec_db, sr=sr, x_axis='time', y_axis='mel')
            plt.colorbar(format='%+2.0f dB')
            plt.title(f'Mel Spectrogram: {filename}')
            plt.tight_layout()
            
            # Save spectrogram
            output_path = os.path.join(output_dir, f"{os.path.splitext(filename)[0]}_mel_spectrogram.png")
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"✓ Created: {output_path}")
            
        except Exception as e:
            print(f"✗ Error processing {filename}: {str(e)}")
            import traceback
            traceback.print_exc()

print(f"Total WAV files found: {file_count}")
print(f"Files in output directory: {os.listdir(output_dir)}")
