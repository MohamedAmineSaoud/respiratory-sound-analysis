#!/bin/bash

mkdir -p filtered_high_quality_deep_breathing

echo "Filtering cough files (with .wav extension fix)..."

counter=0
while IFS= read -r filename; do
    # Add .wav extension if not present
    if [[ "$filename" != *.wav ]]; then
        filename="${filename}.wav"
    fi
    
    if [ -f "$filename" ]; then
        cp "$filename" filtered_high_quality_deep_breathing/
        echo "✓ Copied: $filename"
        ((counter++))
    else
        echo "✗ Missing: $filename"
    fi
done < good_quality_coughs_list3.txt

echo "Files successfully copied: $counter"
