import os
import random
import shutil

wav_dir = "LJSpeech-1.1/wavs"
output_dir = "LJSpeech-1.1/wavs_sampled"
metadata_file = "LJSpeech-1.1/training.txt"
output_file = "LJSpeech-1.1/training_sampled.txt"

wav_files = sorted([
    f for f in os.listdir(wav_dir)
    if f.endswith(".wav")
])

sampled_files = random.sample(
    wav_files,
    max(1, int(len(wav_files) * 0.1))
)

sampled_ids = {
    os.path.splitext(f)[0]
    for f in sampled_files
}

with open(metadata_file, "r", encoding="utf-8") as f:
    metadata = f.readlines()

with open(output_file, "w", encoding="utf-8") as f:
    for line in metadata:
        parts = line.strip().split("|")
        if len(parts) == 3 and parts[0] in sampled_ids:
            f.write(line)

print(f"Total WAV files: {len(wav_files)}")
print(f"Sampled WAV files: {len(sampled_files)}")
print(f"Training entries: {len(sampled_ids)}")
