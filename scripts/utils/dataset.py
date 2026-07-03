from pathlib import Path
import random

def get_dataset_root():
    """
    Returns the BharatPotHole dataset root.
    """

    return Path("../dataset/BharatPotHole/BharatPotHole")


def get_random_image(dataset_root, split="train"):
    """
    Returns a random image from the requested split.
    """

    image_directory = dataset_root / split / "images"

    image_files = list(image_directory.glob("*.jpg"))

    return random.choice(image_files)

def get_label_path(image_path):
    """
    Returns the corresponding YOLO label file.
    """

    return (
        image_path.parent.parent
        / "labels"
        / f"{image_path.stem}.txt"
    )

def load_image(image_path):
    """
    Loads an image using OpenCV.
    """

    import cv2

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Unable to load image:\n{image_path}"
        )

    return image

def get_all_images(dataset_root, split="train"):
    """
    Returns all images from the requested split.
    """

    image_directory = dataset_root / split / "images"

    image_files = sorted(
        image_directory.glob("*.jpg")
    )

    return image_files


def get_random_annotated_image(dataset_root, split="train"):
    """
    Returns a random image that contains at least one annotation.
    """

    while True:

        image_path = get_random_image(
            dataset_root,
            split,
        )

        label_path = get_label_path(image_path)

        if not label_path.exists():
            continue

        with open(label_path) as file:

            if file.read().strip():
                return image_path