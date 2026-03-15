# Respiratory Sound Analysis with 3D Temporal CNNs

## Overview

This project investigates the use of deep learning for respiratory sound
classification using acoustic recordings from the Coswara dataset. The
goal is to explore whether respiratory sounds---such as coughs,
breathing patterns, and vowel phonations---can be used as non-invasive
biomarkers for health conditions.

The study evaluates multiple acoustic modalities and health conditions
using convolutional neural networks and introduces a hybrid temporal
modeling approach that treats spectrograms as short video sequences.

The work combines audio signal processing, deep learning, and
experimental design to evaluate the diagnostic potential of respiratory
sounds.

------------------------------------------------------------------------

## Key Contributions

-   Systematic evaluation of 84 respiratory sound classification tasks
-   Comparison of baseline 2D CNN models and 3D temporal CNN
    architectures
-   Temporal slicing of spectrograms to capture dynamic acoustic
    patterns
-   Implementation of lightweight temporal attention mechanisms
-   Targeted data augmentation strategies to address class imbalance
-   Exploratory data analysis in R for dataset validation and imbalance
    assessment

------------------------------------------------------------------------

## Dataset

This project uses the Coswara dataset, a large-scale collection of
respiratory audio recordings collected through crowd-sourced mobile
devices.

Acoustic modalities analyzed: - Deep cough - Shallow cough - Deep
breathing - Shallow breathing - Sustained vowel phonations: A, E, O

Health conditions evaluated: - Asthma - Breathing difficulty - Fever -
Diabetes - Hypertension - Sore throat

Raw dataset files are not included in this repository due to size and
licensing constraints.

Dataset source: https://github.com/iiscleap/Coswara-Data

------------------------------------------------------------------------

## Experimental Design

The project evaluates 7 acoustic modalities across 6 health conditions,
producing:

-   42 original classification tasks
-   42 augmented datasets

Total experiments:

**84 respiratory sound classification subtasks**

Each task represents a binary classification problem for a specific
condition--modality combination.

Participant-level splitting was used to prevent data leakage across
train, validation, and test sets.

------------------------------------------------------------------------

## Model Architectures

### Baseline Model: 2D CNN

-   Architecture: ResNet18
-   Pretraining: ImageNet
-   Input: Mel spectrograms resized to 224×224

Limitation: The model treats spectrograms as static images, ignoring
temporal acoustic dynamics.

------------------------------------------------------------------------

### Proposed Model: Hybrid 3D Temporal CNN

To capture the temporal evolution of respiratory sounds, spectrograms
are transformed into temporal sequences.

Pipeline: 1. Convert audio recordings to mel spectrograms 2. Resize
spectrograms to emphasize the time axis 3. Slice spectrogram into
overlapping temporal frames 4. Feed sequences into a 3D ResNet (r3d_18)
pretrained on Kinetics-400

This approach allows the network to learn both: - Frequency patterns -
Temporal evolution of respiratory signals

------------------------------------------------------------------------

### Temporal Attention Mechanism

A lightweight temporal attention module highlights informative acoustic
segments such as cough bursts or peak breathing phases.

------------------------------------------------------------------------

## Data Augmentation

To address class imbalance, targeted augmentation was applied to
minority classes.

Waveform-level augmentations: - Additive Gaussian noise - Time shifting

Spectrogram-level augmentations: - Frequency perturbation - Minor
temporal distortion

Augmentation was applied only to training data to avoid data leakage.

------------------------------------------------------------------------

## Training Configuration

-   Optimizer: Adam
-   Learning rate: 1e-4
-   Scheduler: ReduceLROnPlateau
-   Early stopping based on validation performance
-   Batch size:
    -   32 for 2D CNN
    -   8 for 3D CNN

------------------------------------------------------------------------

## Results

Top-performing subtasks:

  Condition              Modality         Accuracy
  ---------------------- ---------------- ----------
  Asthma                 A vowel          95.43%
  Asthma                 Deep cough       95.29%
  Breathing difficulty   Deep breathing   94.20%
  Fever                  Shallow cough    92.23%

Temporal modeling significantly improved detection of dynamic
respiratory events.

------------------------------------------------------------------------

## Exploratory Data Analysis

Exploratory analysis was conducted in R to: - validate metadata
integrity - analyze class imbalance - visualize condition
distributions - guide augmentation strategies

------------------------------------------------------------------------

## Repository Structure

    respiratory-sound-analysis
    │
    ├── src/
    │   ├── preprocessing/
    │   ├── augmentation/
    │   ├── training/
    │   └── evaluation/
    │
    ├── r_analysis/
    ├── scripts/
    ├── results/
    │   ├── figures/
    │   ├── tables/
    │   └── sample_runs/
    │
    ├── paper/
    ├── presentation/
    └── data/

------------------------------------------------------------------------

## Technologies Used

-   Python
-   PyTorch
-   R
-   NumPy
-   Pandas
-   Librosa
-   Matplotlib
-   Linux / Bash

------------------------------------------------------------------------

## Potential Applications

-   Mobile respiratory screening
-   Remote health monitoring
-   Early detection of respiratory disorders
-   Audio-based digital health diagnostics

------------------------------------------------------------------------

## Author

Mohamed Amine Saoud
