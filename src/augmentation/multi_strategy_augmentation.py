import os
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
import random

class MultiStrategyAugmentation:
    def __init__(self, base_path, output_base):
        self.base_path = base_path
        self.output_base = output_base
        self.sr = 22050
        
        self.conditions = ['asthma', 'BreathingDiff', 'diabetes', 'fever', 'HyperTension', 'SoreThroat']
        self.sound_types = ['deep_coughs', 'shallow_coughs', 'deep_breathing', 'shallow_breathing', 'e_vowel', 'a_vowel', 'o_vowel']
        
        # Define different augmentation strategies
        self.strategies = {
            'basic': {
                'description': 'Basic acoustic transformations only',
                'variants': ['pitch_shift', 'time_stretch', 'background_noise'],
                'augmentation_factors': {
                    'asthma': 3, 'BreathingDiff': 2, 'diabetes': 2, 
                    'fever': 1, 'HyperTension': 2, 'SoreThroat': 1
                }
            },
            'clinical': {
                'description': 'Clinically-informed variants',
                'variants': ['wheeze_addition', 'reverb', 'resonance_boost', 'spectral_emphasis'],
                'augmentation_factors': {
                    'asthma': 4, 'BreathingDiff': 3, 'diabetes': 3, 
                    'fever': 2, 'HyperTension': 3, 'SoreThroat': 2
                }
            },
            'hybrid': {
                'description': 'Mixed basic and clinical variants',
                'variants': ['pitch_shift', 'time_stretch', 'wheeze_addition', 'reverb'],
                'augmentation_factors': {
                    'asthma': 4, 'BreathingDiff': 3, 'diabetes': 3, 
                    'fever': 2, 'HyperTension': 3, 'SoreThroat': 2
                }
            },
            'aggressive': {
                'description': 'Maximum augmentation for severe imbalance',
                'variants': ['pitch_shift', 'time_stretch', 'wheeze_addition', 'reverb', 
                           'background_noise', 'resonance_boost', 'spectral_emphasis'],
                'augmentation_factors': {
                    'asthma': 9, 'BreathingDiff': 6, 'diabetes': 6, 
                    'fever': 4, 'HyperTension': 6, 'SoreThroat': 5
                }
            }
        }

    def load_audio(self, file_path):
        audio, sr = librosa.load(file_path, sr=self.sr)
        audio = audio / (np.max(np.abs(audio)) + 1e-8)
        return audio, sr

    def save_audio(self, audio, output_path):
        audio = audio / (np.max(np.abs(audio)) + 1e-8)
        sf.write(output_path, audio, self.sr)

    # Variant implementations
    def variant_pitch_shift(self, audio, direction='random'):
        if direction == 'random':
            direction = random.choice(['up', 'down'])
        n_steps = 0.25 if direction == 'up' else -0.25
        return librosa.effects.pitch_shift(audio, sr=self.sr, n_steps=n_steps)

    def variant_time_stretch(self, audio, speed='random'):
        if speed == 'random':
            speed = random.choice(['fast', 'slow'])
        rate = 1.08 if speed == 'fast' else 0.92
        return librosa.effects.time_stretch(audio, rate=rate)

    def variant_wheeze_addition(self, audio):
        t = np.linspace(0, len(audio)/self.sr, len(audio))
        wheeze_freq = random.choice([400, 500, 600])  # Different wheeze frequencies
        wheeze = 0.08 * np.sin(2 * np.pi * wheeze_freq * t)
        wheeze *= np.hanning(len(wheeze))
        return audio + wheeze

    def variant_reverb(self, audio):
        reverb_len = int(0.08 * self.sr)
        impulse = np.random.normal(0, 0.2, reverb_len)
        impulse *= np.exp(-np.linspace(0, 4, reverb_len))
        return np.convolve(audio, impulse, mode='same')

    def variant_background_noise(self, audio):
        noise_level = random.uniform(0.005, 0.02)  # Variable noise levels
        noise = np.random.normal(0, noise_level, len(audio))
        return audio + noise

    def variant_resonance_boost(self, audio):
        # Boost different frequency ranges randomly
        freq_bands = [(100, 400), (400, 800), (800, 1500)]
        lowcut, highcut = random.choice(freq_bands)
        
        # Simple bandpass filter simulation
        from scipy import signal
        sos = signal.butter(2, [lowcut, highcut], 'bandpass', fs=self.sr, output='sos')
        resonant = signal.sosfilt(sos, audio)
        return audio + 0.3 * resonant

    def variant_spectral_emphasis(self, audio):
        emphasis_type = random.choice(['low', 'high'])
        from scipy import signal
        
        if emphasis_type == 'low':
            sos = signal.butter(2, 1000, 'low', fs=self.sr, output='sos')
        else:
            sos = signal.butter(2, 1000, 'high', fs=self.sr, output='sos')
        
        return signal.sosfilt(sos, audio)

    def apply_variant(self, audio, variant_name):
        """Apply a specific variant to audio"""
        if variant_name == 'pitch_shift':
            return self.variant_pitch_shift(audio)
        elif variant_name == 'time_stretch':
            return self.variant_time_stretch(audio)
        elif variant_name == 'wheeze_addition':
            return self.variant_wheeze_addition(audio)
        elif variant_name == 'reverb':
            return self.variant_reverb(audio)
        elif variant_name == 'background_noise':
            return self.variant_background_noise(audio)
        elif variant_name == 'resonance_boost':
            return self.variant_resonance_boost(audio)
        elif variant_name == 'spectral_emphasis':
            return self.variant_spectral_emphasis(audio)
        else:
            return audio

    def augment_for_strategy(self, strategy_name, condition, sound_type):
        """Augment files using a specific strategy"""
        strategy = self.strategies[strategy_name]
        input_dir = f"{self.base_path}/{sound_type}/high_quality/true_{condition}"
        output_dir = f"{self.output_base}-{strategy_name}/{sound_type}/true_{condition}_augmented"
        
        if not os.path.exists(input_dir):
            return 0
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        audio_files = [f for f in os.listdir(input_dir) if f.endswith('.wav')]
        if not audio_files:
            return 0
        
        augmentation_factor = strategy['augmentation_factors'][condition]
        variants = strategy['variants']
        files_generated = 0
        
        for audio_file in audio_files:
            input_path = os.path.join(input_dir, audio_file)
            base_name = os.path.splitext(audio_file)[0]
            
            # Load original audio
            original_audio, _ = self.load_audio(input_path)
            
            # Generate augmented variants
            for i in range(augmentation_factor):
                # Select random variant(s) - for basic strategy, use one variant per file
                if strategy_name == 'basic':
                    selected_variant = random.choice(variants)
                    augmented_audio = self.apply_variant(original_audio, selected_variant)
                    variant_suffix = selected_variant
                else:
                    # For other strategies, combine multiple variants
                    num_variants = min(len(variants), random.randint(1, 3))
                    selected_variants = random.sample(variants, num_variants)
                    
                    augmented_audio = original_audio.copy()
                    for variant in selected_variants:
                        augmented_audio = self.apply_variant(augmented_audio, variant)
                    variant_suffix = '_'.join(selected_variants)
                
                output_filename = f"{base_name}_{variant_suffix}_{i}.wav"
                output_path = os.path.join(output_dir, output_filename)
                self.save_audio(augmented_audio, output_path)
                files_generated += 1
            
            # Copy original to augmented directory
            original_output_path = os.path.join(output_dir, audio_file)
            self.save_audio(original_audio, original_output_path)
        
        return files_generated

    def create_strategy_dataset(self, strategy_name):
        """Create complete dataset for one strategy"""
        print(f"\n{'='*60}")
        print(f"Creating dataset: {strategy_name.upper()}")
        print(f"Description: {self.strategies[strategy_name]['description']}")
        print(f"{'='*60}")
        
        total_files = 0
        for condition in self.conditions:
            print(f"\nProcessing {condition}:")
            for sound_type in self.sound_types:
                files_generated = self.augment_for_strategy(strategy_name, condition, sound_type)
                if files_generated > 0:
                    print(f"  {sound_type}: {files_generated} files")
                    total_files += files_generated
        
        print(f"\nTotal files generated for {strategy_name}: {total_files}")
        return total_files

    def create_all_datasets(self):
        """Create all strategy datasets"""
        print("Creating multiple augmented datasets for research comparison...")
        
        results = {}
        for strategy_name in self.strategies.keys():
            total_files = self.create_strategy_dataset(strategy_name)
            results[strategy_name] = total_files
        
        # Create summary
        print(f"\n{'='*60}")
        print("DATASET CREATION SUMMARY")
        print(f"{'='*60}")
        for strategy_name, total_files in results.items():
            description = self.strategies[strategy_name]['description']
            print(f"{strategy_name:12} | {total_files:6} files | {description}")
        
        return results

    def create_dataset_comparison_table(self):
        """Create a comparison table of the different datasets"""
        comparison_data = []
        
        for strategy_name, strategy_info in self.strategies.items():
            for condition in self.conditions:
                original_count = 0
                augmented_count = 0
                
                # Count original files
                for sound_type in self.sound_types:
                    input_dir = f"{self.base_path}/{sound_type}/high_quality/true_{condition}"
                    if os.path.exists(input_dir):
                        original_count += len([f for f in os.listdir(input_dir) if f.endswith('.wav')])
                
                # Calculate expected augmented count
                aug_factor = strategy_info['augmentation_factors'][condition]
                expected_augmented = original_count * aug_factor
                
                comparison_data.append({
                    'strategy': strategy_name,
                    'condition': condition,
                    'original_files': original_count,
                    'expected_augmented': expected_augmented,
                    'augmentation_factor': aug_factor,
                    'description': strategy_info['description']
                })
        
        return pd.DataFrame(comparison_data)

def main():
    # Configuration
    BASE_DATA_PATH = "/home/amine/Coswara-Data"
    OUTPUT_BASE_PATH = "/home/amine/Coswara-Data"
    
    # Create augmenter instance
    augmenter = MultiStrategyAugmentation(BASE_DATA_PATH, OUTPUT_BASE_PATH)
    
    # Create comparison table first
    print("Creating dataset comparison table...")
    comparison_df = augmenter.create_dataset_comparison_table()
    print("\nDataset Comparison Plan:")
    print(comparison_df.to_string(index=False))
    
    # Save comparison table
    comparison_df.to_csv('augmentation_strategy_plan.csv', index=False)
    print("\nComparison plan saved to 'augmentation_strategy_plan.csv'")
    
    # Ask user which strategies to create
    print("\nAvailable strategies:")
    for i, strategy_name in enumerate(augmenter.strategies.keys(), 1):
        print(f"{i}. {strategy_name}: {augmenter.strategies[strategy_name]['description']}")
    
    choice = input("\nCreate all datasets? (y/n): ").lower().strip()
    
    if choice == 'y':
        # Create all datasets
        results = augmenter.create_all_datasets()
        
        # Save results summary
        with open('augmentation_results_summary.txt', 'w') as f:
            f.write("Augmentation Results Summary\n")
            f.write("=" * 50 + "\n")
            for strategy_name, total_files in results.items():
                f.write(f"{strategy_name}: {total_files} files generated\n")
        
        print("\nAll datasets created successfully!")
        print("You now have 4 different augmented datasets for comparison:")
        for strategy_name in augmenter.strategies.keys():
            print(f"  - {OUTPUT_BASE_PATH}-{strategy_name}/")
    
    else:
        # Create specific datasets
        strategies_to_create = input("Enter strategies to create (comma-separated, e.g., 'basic,clinical'): ")
        strategies_list = [s.strip() for s in strategies_to_create.split(',')]
        
        for strategy_name in strategies_list:
            if strategy_name in augmenter.strategies:
                augmenter.create_strategy_dataset(strategy_name)
            else:
                print(f"Unknown strategy: {strategy_name}")

if __name__ == "__main__":
    import pandas as pd
    main()
