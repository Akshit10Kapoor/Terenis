from pathlib import Path
from collections import Counter
import cv2

DATASET_PATH = Path("/Users/akshitkapoor/Documents/terenis_training/dataset/BharatPotHole/BharatPotHole")


def count_images(folder: Path) -> int:
    image_extensions = {".jpg", ".jpeg", ".png"}

    return sum(
        1
        for file in folder.rglob("*")
        if file.is_file() and file.suffix.lower() in image_extensions
    )


def count_labels(folder: Path) -> int:
    return sum(
        1
        for file in folder.rglob("*.txt")
        if file.name != "README.roboflow.txt"
    )


def inspect_images(folder: Path):
    image_extensions = {".jpg", ".jpeg", ".png"}

    widths = []
    heights = []
    file_sizes = []

    corrupted_images = []

    resolution_counter = Counter()
    format_counter = Counter()

    largest_image = None
    smallest_image = None

    max_pixels = -1
    min_pixels = float("inf")

    for file in folder.rglob("*"):

        if not file.is_file():
            continue

        if file.suffix.lower() not in image_extensions:
            continue

        image = cv2.imread(str(file))

        if image is None:
            corrupted_images.append(file.name)
            continue

        height, width = image.shape[:2]

        widths.append(width)
        heights.append(height)

        file_sizes.append(file.stat().st_size)

        resolution_counter[f"{width}x{height}"] += 1
        format_counter[file.suffix.lower()] += 1

        pixels = width * height

        if pixels > max_pixels:
            max_pixels = pixels
            largest_image = file.name

        if pixels < min_pixels:
            min_pixels = pixels
            smallest_image = file.name

    return {
        "total_images": len(widths),
        "avg_width": sum(widths) / len(widths),
        "avg_height": sum(heights) / len(heights),
        "min_width": min(widths),
        "max_width": max(widths),
        "min_height": min(heights),
        "max_height": max(heights),
        "avg_file_size_mb": (sum(file_sizes) / len(file_sizes)) / (1024 * 1024),
        "largest_file_mb": max(file_sizes) / (1024 * 1024),
        "smallest_file_mb": min(file_sizes) / (1024 * 1024),
        "largest_image": largest_image,
        "smallest_image": smallest_image,
        "resolution_distribution": resolution_counter,
        "format_distribution": format_counter,
        "corrupted_images": corrupted_images,
    }


def print_split(split_name: str):

    image_folder = DATASET_PATH / split_name / "images"
    label_folder = DATASET_PATH / split_name / "labels"

    print(f"\n========== {split_name.upper()} ==========")
    print(f"Images : {count_images(image_folder)}")
    print(f"Labels : {count_labels(label_folder)}")

    stats = inspect_images(image_folder)

    print("\nImage Statistics")
    print("----------------")
    print(f"Average Resolution : {stats['avg_width']:.1f} x {stats['avg_height']:.1f}")
    print(f"Minimum Width      : {stats['min_width']}")
    print(f"Maximum Width      : {stats['max_width']}")
    print(f"Minimum Height     : {stats['min_height']}")
    print(f"Maximum Height     : {stats['max_height']}")

    print("\nFile Statistics")
    print("----------------")
    print(f"Average Size : {stats['avg_file_size_mb']:.2f} MB")
    print(f"Largest Size : {stats['largest_file_mb']:.2f} MB")
    print(f"Smallest Size: {stats['smallest_file_mb']:.2f} MB")

    print("\nFormats")
    print("-------")
    for fmt, cnt in stats["format_distribution"].items():
        print(f"{fmt}: {cnt}")

    print("\nTop Resolutions")
    print("----------------")
    for res, cnt in stats["resolution_distribution"].most_common(5):
        print(f"{res} : {cnt}")

    print("\nCorrupted Images")
    print("----------------")
    print(len(stats["corrupted_images"]))


def main():

    if not DATASET_PATH.exists():
        print("Dataset path does not exist.")
        return

    if not DATASET_PATH.is_dir():
        print("Dataset path is not a directory.")
        return

    print("Dataset found successfully.")

    total_images = 0
    total_labels = 0

    for split in ["train", "valid", "test"]:

        image_folder = DATASET_PATH / split / "images"
        label_folder = DATASET_PATH / split / "labels"

        total_images += count_images(image_folder)
        total_labels += count_labels(label_folder)

        print_split(split)

    print("\n========== SUMMARY ==========")
    print(f"Total Images : {total_images}")
    print(f"Total Labels : {total_labels}")


if __name__ == "__main__":
    main()