import os
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
import random
from scipy import signal

class MedicalAudioAugmentation:
    def __init__(self, base_path, output_base):
        self.base_path = base_path
        self.output_base = output_base
        self.sr = 22050  # Target sample rate
        
        # Define all sound types and conditions
        self.sound_types = [
            'deep_coughs', 'shallow_coughs', 'deep_breathing', 
            'shallow_breathing', 'e_vowel', 'a_vowel', 'o_vowel'
        ]
        
        self.conditions = [
            'asthma', 'BreathingDiff', 'diabetes', 
            'fever', 'HyperTension', 'SoreThroat'
        ]
        
        # Condition-specific augmentation strategies
        self.condition_strategies = {
            'asthma': {'augmentation_factor': 9, 'focus_variants': ['wheeze', 'breathing_context']},
            'BreathingDiff': {'augmentation_factor': 5, 'focus_variants': ['stridor', 'respiration_mix']},
            'diabetes': {'augmentation_factor': 6, 'focus_variants': ['pitch_variation', 'time_variation']},
            'fever': {'augmentation_factor': 3, 'focus_variants': ['vowel_context', 'background_noise']},
            'HyperTension': {'augmentation_factor': 6, 'focus_variants': ['pitch_variation', 'combined_effects']},
            'SoreThroat': {'augmentation_factor': 4, 'focus_variants': ['vowel_context', 'spectral_changes']}
        }

    def load_audio(self, file_path):
        """Load and normalize audio file"""
        audio, sr = librosa.load(file_path, sr=self.sr)
        audio = audio / (np.max(np.abs(audio)) + 1e-8)
        return audio, sr

    def save_audio(self, audio, output_path):
        """Save audio with proper normalization"""
        audio = audio / (np.max(np.abs(audio)) + 1e-8)
        sf.write(output_path, audio, self.sr)

    # Basic Acoustic Variants
    def variant_pitch_shift(self, audio, direction='up'):
        """V1-2: Pitch variations simulating different vocal cord tensions"""
        n_steps = 0.3 if direction == 'up' else -0.3
        return librosa.effects.pitch_shift(audio, sr=self.sr, n_steps=n_steps)

    def variant_time_stretch(self, audio, speed='fast'):
        """V3-4: Time variations simulating different breathing rates"""
        rate = 1.1 if speed == 'fast' else 0.9
        return librosa.effects.time_stretch(audio, rate=rate)

    def variant_combined(self, audio):
        """V5: Combined pitch and time changes"""
        pitched = librosa.effects.pitch_shift(audio, sr=self.sr, n_steps=0.2)
        return librosa.effects.time_stretch(pitched, rate=1.05)

    # Clinical Context Variants
    def variant_cough_vowel_sequence(self, audio, vowel_audio, position='prepend'):
        """V6: Cough with vowel context (pre/post vocalization)"""
        vowel_segment = vowel_audio[:int(0.2 * self.sr)]  # 200ms of vowel
        if position == 'prepend':
            return np.concatenate([vowel_segment, audio])
        else:
            return np.concatenate([audio, vowel_segment])

    def variant_breathing_context(self, audio, breathing_audio):
        """V7: Cough in breathing cycle context"""
        breathing_segment = breathing_audio[:int(0.3 * self.sr)]  # 300ms breathing
        return np.concatenate([breathing_segment, audio])

    def variant_mixed_respiration(self, deep_audio, shallow_audio):
        """V8: Mixed breathing patterns"""
        min_len = min(len(deep_audio), len(shallow_audio))
        return 0.6 * deep_audio[:min_len] + 0.4 * shallow_audio[:min_len]

    # Pathological Simulation Variants
    def variant_wheeze_addition(self, audio):
        """V9: Add wheeze-like high frequency component"""
        # Create a wheeze-like sine wave
        t = np.linspace(0, len(audio)/self.sr, len(audio))
        wheeze = 0.1 * np.sin(2 * np.pi * 400 * t)  # 400 Hz wheeze
        wheeze *= np.hanning(len(wheeze))  # Apply window
        return audio + wheeze

    def variant_stridor_simulation(self, audio):
        """V10: Simulate stridor with inspiratory whistle"""
        t = np.linspace(0, len(audio)/self.sr, len(audio))
        # Create rising frequency for inspiratory stridor
        freq = np.linspace(800, 1200, len(t))
        stridor = 0.08 * np.sin(2 * np.pi * freq * t)
        return audio + stridor

    def variant_rhonchi_simulation(self, audio):
        """V11: Add low-frequency rumble for secretions"""
        t = np.linspace(0, len(audio)/self.sr, len(audio))
        rhonchi = 0.05 * np.sin(2 * np.pi * 150 * t)  # 150 Hz rumble
        return audio + rhonchi

    # Environmental Variants
    def variant_room_reverb(self, audio, room_size='small'):
        """V12: Simulate different room acoustics"""
        # Simple impulse response simulation
        reverb_length = int(0.1 * self.sr)  # 100ms reverb
        impulse_response = np.random.normal(0, 0.3, reverb_length)
        impulse_response *= np.exp(-np.linspace(0, 5, reverb_length))  # Decay
        return signal.convolve(audio, impulse_response, mode='same')

    def variant_background_noise(self, audio, noise_level=0.01):
        """V13: Add ambient background noise"""
        noise = np.random.normal(0, noise_level, len(audio))
        return audio + noise

    def variant_distance_effect(self, audio):
        """V14: Simulate microphone distance variations"""
        # Apply high-frequency rolloff
        sos = signal.butter(4, 4000, 'low', fs=self.sr, output='sos')
        return signal.sosfilt(sos, audio)

    def get_related_sounds(self, condition, sound_type, current_file):
        """Get related sounds from the same condition for contextual augmentation"""
        related_sounds = {}
        
        # Get vowel sounds for this condition
        for vowel in ['a_vowel', 'e_vowel', 'o_vowel']:
            if vowel != sound_type:
                vowel_path = f"{self.base_path}/{vowel}/high_quality/true_{condition}"
                if os.path.exists(vowel_path):
                    vowel_files = [f for f in os.listdir(vowel_path) if f.endswith('.wav')]
                    if vowel_files:
                        related_sounds[vowel] = os.path.join(vowel_path, random.choice(vowel_files))
        
        # Get breathing sounds for this condition
        for breathing in ['deep_breathing', 'shallow_breathing']:
            if breathing != sound_type:
                breath_path = f"{self.base_path}/{breathing}/high_quality/true_{condition}"
                if os.path.exists(breath_path):
                    breath_files = [f for f in os.listdir(breath_path) if f.endswith('.wav')]
                    if breath_files:
                        related_sounds[breathing] = os.path.join(breath_path, random.choice(breath_files))
        
        return related_sounds

    def augment_sound_type_for_condition(self, condition, sound_type):
        """Augment all files for a specific sound type and condition"""
        input_dir = f"{self.base_path}/{sound_type}/high_quality/true_{condition}"
        output_dir = f"{self.output_base}/{sound_type}/true_{condition}_augmented"
        
        if not os.path.exists(input_dir):
            print(f"Directory not found: {input_dir}")
            return
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        audio_files = [f for f in os.listdir(input_dir) if f.endswith('.wav')]
        if not audio_files:
            print(f"No audio files found in {input_dir}")
            return
        
        print(f"Augmenting {condition} - {sound_type}: {len(audio_files)} files")
        
        strategy = self.condition_strategies[condition]
        augmentation_factor = strategy['augmentation_factor']
        
        for audio_file in audio_files:
            input_path = os.path.join(input_dir, audio_file)
            base_name = os.path.splitext(audio_file)[0]
            
            # Load original audio
            original_audio, _ = self.load_audio(input_path)
            
            # Get related sounds for contextual augmentation
            related_sounds = self.get_related_sounds(condition, sound_type, audio_file)
            
            # Generate augmented variants
            variants = []
            
            # Basic acoustic variants (always included)
            variants.append(('pitch_up', self.variant_pitch_shift(original_audio, 'up')))
            variants.append(('pitch_down', self.variant_pitch_shift(original_audio, 'down')))
            variants.append(('time_fast', self.variant_time_stretch(original_audio, 'fast')))
            variants.append(('time_slow', self.variant_time_stretch(original_audio, 'slow')))
            variants.append(('combined', self.variant_combined(original_audio)))
            
            # Condition-specific focus variants
            focus_variants = strategy['focus_variants']
            
            if 'wheeze' in focus_variants and sound_type in ['deep_coughs', 'shallow_coughs']:
                variants.append(('wheeze', self.variant_wheeze_addition(original_audio)))
            
            if 'vowel_context' in focus_variants and any(vowel in related_sounds for vowel in ['a_vowel', 'e_vowel', 'o_vowel']):
                for vowel_key, vowel_path in related_sounds.items():
                    if 'vowel' in vowel_key:
                        vowel_audio, _ = self.load_audio(vowel_path)
                        variants.append((f'vowel_prepend', self.variant_cough_vowel_sequence(original_audio, vowel_audio, 'prepend')))
                        break
            
            if 'breathing_context' in focus_variants and any(breathe in related_sounds for breathe in ['deep_breathing', 'shallow_breathing']):
                for breath_key, breath_path in related_sounds.items():
                    if 'breathing' in breath_key:
                        breath_audio, _ = self.load_audio(breath_path)
                        variants.append(('breathing_context', self.variant_breathing_context(original_audio, breath_audio)))
                        break
            
            # Environmental variants
            variants.append(('reverb', self.variant_room_reverb(original_audio)))
            variants.append(('noise', self.variant_background_noise(original_audio)))
            
            # Save all variants (up to augmentation factor)
            for i, (variant_name, variant_audio) in enumerate(variants[:augmentation_factor]):
                output_filename = f"{base_name}_{variant_name}.wav"
                output_path = os.path.join(output_dir, output_filename)
                self.save_audio(variant_audio, output_path)
            
            # Also save original in augmented directory for completeness
            original_output_path = os.path.join(output_dir, audio_file)
            self.save_audio(original_audio, original_output_path)
        
        print(f"Completed {condition} - {sound_type}. Generated {len(audio_files) * augmentation_factor} new files")

    def run_complete_augmentation(self):
        """Run augmentation for all conditions and sound types"""
        print("Starting complete medical audio augmentation...")
        
        for condition in self.conditions:
            print(f"\n{'='*50}")
            print(f"Processing condition: {condition}")
            print(f"{'='*50}")
            
            for sound_type in self.sound_types:
                self.augment_sound_type_for_condition(condition, sound_type)
        
        print(f"\n{'='*50}")
        print("Augmentation complete!")
        print(f"Output directory: {self.output_base}")
        print(f"{'='*50}")

def main():
    # Configuration - UPDATE THESE PATHS
    BASE_DATA_PATH = "/home/amine/Coswara-Data"
    OUTPUT_BASE_PATH = "/home/amine/Coswara-Augmented"
    
    # Create augmenter instance
    augmenter = MedicalAudioAugmentation(BASE_DATA_PATH, OUTPUT_BASE_PATH)
    
    # Run complete augmentation
    augmenter.run_complete_augmentation()

if __name__ == "__main__":
    main()
