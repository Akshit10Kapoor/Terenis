import shutil
from pathlib import Path

import kagglehub

print("Downloading dataset...")

# Download latest version (cached by kagglehub)
cache_path = Path(
    kagglehub.dataset_download(
        "eyantraiit/semantic-segmentation-datasets-of-indian-roads"
    )
)

print(f"\nDownloaded to cache:\n{cache_path}")

# Copy it into our project
destination = Path("dataset/IndianRoadSegmentation")

if destination.exists():
    print(f"\nDataset already exists at {destination}")
else:
    shutil.copytree(cache_path, destination)
    print(f"\nDataset copied to:\n{destination.resolve()}")