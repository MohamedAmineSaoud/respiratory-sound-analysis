import os
import shutil
from pathlib import Path

def consolidate_cough_files(source_root, target_dir):
    """
    Finds all cough-heavy.wav files in the complex directory structure
    and copies them to a single flat folder.
    
    Args:
        source_root (str): Path to the Extracted_data folder
        target_dir (str): Path where all files should be copied
    """
    source_root = Path(source_root)
    target_dir = Path(target_dir)
    
    # Create target directory if it doesn't exist
    target_dir.mkdir(parents=True, exist_ok=True)
    
    # Counter for tracking
    copied_count = 0
    error_count = 0
    
    # Recursively find all cough-heavy.wav files
    for cough_file in source_root.rglob("vowel-a.wav"):
        try:
            # Get the participant ID from the parent directory name
            participant_id = cough_file.parent.name
            
            # Create new filename: participant_id_cough-heavy.wav
            new_filename = f"{participant_id}_vowel-a.wav"
            target_path = target_dir / new_filename
            
            # Copy the file
            shutil.copy2(cough_file, target_path)
            copied_count += 1
            
            if copied_count % 100 == 0:  # Print progress every 100 files
                print(f"Processed {copied_count} files...")
                
        except Exception as e:
            print(f"Error copying {cough_file}: {e}")
            error_count += 1
    
    print(f"\nConsolidation complete!")
    print(f"Successfully copied: {copied_count} files")
    print(f"Errors: {error_count} files")
    print(f"All files are in: {target_dir}")

# Usage - UPDATE THESE PATHS FOR YOUR SYSTEM
source_directory = "./Extracted_data"  # Path to your Extracted_data folder
target_directory = "./a_vowel" # Where you want all files consolidated

consolidate_cough_files(source_directory, target_directory)
