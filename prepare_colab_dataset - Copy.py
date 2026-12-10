from pathlib import Path
import shutil
import pandas as pd

DATASET_ROOT = Path(r"C:\Users\Admin\Downloads\UCF101\UCF-101")
PROJECT_ROOT = Path(r"C:\Users\Admin\Downloads\Self-Supervised-Video-Learning")

PATHS_FILE = PROJECT_ROOT / "outputs" / "pretraining_video_paths.txt"
SPLIT_FILE = PROJECT_ROOT / "outputs" / "controlled_split.csv"

OUTPUT_ROOT = PROJECT_ROOT / "colab_dataset"

# Read pretraining video paths
with open(PATHS_FILE, "r", encoding="utf-8") as f:
    pretraining_paths = [
        Path(line.strip()) for line in f if line.strip()
    ]

# Read fixed evaluation split
split_df = pd.read_csv(SPLIT_FILE)

# Collect unique videos from both sources
all_paths = set(pretraining_paths)

for path in split_df["path"]:
    all_paths.add(Path(path))

print("Pretraining videos:", len(pretraining_paths))
print("Unique videos to prepare:", len(all_paths))

# Check that every video exists before copying anything
missing = [p for p in all_paths if not p.is_file()]

if missing:
    print("Missing videos:", len(missing))
    for path in missing[:10]:
        print(path)
    raise FileNotFoundError("Some video files are missing. No copy started.")

# Copy videos into class-named folders
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

copied = 0

for source in sorted(all_paths):
    class_name = source.parent.name
    destination_folder = OUTPUT_ROOT / class_name
    destination_folder.mkdir(parents=True, exist_ok=True)

    destination = destination_folder / source.name

    if not destination.exists():
        shutil.copy2(source, destination)
        copied += 1

print("\nDataset preparation complete!")
print("New videos copied:", copied)
print("Dataset location:", OUTPUT_ROOT)
print("Total video files:", sum(1 for p in OUTPUT_ROOT.rglob("*.avi")))