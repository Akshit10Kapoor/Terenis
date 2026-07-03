from pathlib import Path


def get_dataset_root():
    """
    Returns the root directory of the BharatPotHole dataset.
    """

    return Path("../dataset/BharatPotHole/BharatPotHole")

def find_images(dataset_root):
    """
    Finds all images in the dataset.
    """

    image_extensions = {".jpg", ".jpeg", ".png"}

    images = []

    for file in dataset_root.rglob("*"):

        if file.suffix.lower() in image_extensions:
            images.append(file)

    return sorted(images)

def find_labels(dataset_root):
    """
    Finds all valid YOLO label files.
    """

    labels = []

    for file in dataset_root.rglob("*.txt"):

        # Skip Roboflow metadata files
        if file.stem.startswith("README"):
            continue

        labels.append(file)

    return sorted(labels)

def match_pairs(images, labels):
    """
    Verifies that every image has a corresponding label file.
    """

    image_names = {image.stem for image in images}
    label_names = {label.stem for label in labels}

    images_without_labels = sorted(image_names - label_names)
    labels_without_images = sorted(label_names - image_names)

    print("\nPair Verification")
    print("-" * 50)

    print(f"Images without labels : {len(images_without_labels)}")
    print(f"Labels without images : {len(labels_without_images)}")

    if not images_without_labels and not labels_without_images:
        print("\n✅ Dataset pairing verified.")
        return

    if images_without_labels:
        print("\nImages missing labels:")
        for name in images_without_labels:
            print(f"  {name}")

    if labels_without_images:
        print("\nLabels missing images:")
        for name in labels_without_images:
            print(f"  {name}")

def dataset_statistics(labels):
    """
    Computes statistics about the dataset annotations.
    """

    total_objects = 0
    background_images = 0
    max_objects = 0
    min_objects = float("inf")

    for label_file in labels:

        with open(label_file, "r") as file:
            lines = [line.strip() for line in file.readlines() if line.strip()]

        object_count = len(lines)

        total_objects += object_count

        if object_count == 0:
            background_images += 1
        else:
            min_objects = min(min_objects, object_count)

        max_objects = max(max_objects, object_count)

    annotated_images = len(labels) - background_images

    average_objects = (
        total_objects / annotated_images
        if annotated_images > 0
        else 0
    )

    print("\nDataset Statistics")
    print("-" * 50)
    print(f"Total Images           : {len(labels)}")
    print(f"Background Images      : {background_images}")
    print(f"Annotated Images       : {annotated_images}")
    print(f"Total Potholes         : {total_objects}")
    print(f"Average Potholes/Image : {average_objects:.2f}")
    print(f"Maximum in One Image   : {max_objects}")
    print(f"Minimum in One Image   : {0 if min_objects == float('inf') else min_objects}")

def find_extreme_samples(labels):
    """
    Finds interesting samples in the dataset.

    Reports:
    - Image with the maximum number of potholes
    - Number of background images
    - Number of images with exactly one pothole
    """

    max_objects = -1
    max_image = None

    background_images = 0
    single_object_images = 0

    for label_file in labels:

        with open(label_file, "r") as file:
            lines = [line.strip() for line in file.readlines() if line.strip()]

        object_count = len(lines)

        # Background image
        if object_count == 0:
            background_images += 1

        # Exactly one pothole
        elif object_count == 1:
            single_object_images += 1

        # Image with maximum potholes
        if object_count > max_objects:
            max_objects = object_count
            max_image = label_file

    print("\nExtreme Samples")
    print("-" * 50)

    print(f"Image with Maximum Potholes : {max_image.stem}")
    print(f"Maximum Potholes            : {max_objects}")

    print()

    print(f"Background Images           : {background_images}")
    print(f"Single Pothole Images       : {single_object_images}")


def main():

    dataset_root = get_dataset_root()

    images = find_images(dataset_root)

    labels = find_labels(dataset_root)

    dataset_statistics(labels)
    find_extreme_samples(labels)

    print(f"Images : {len(images)}")
    print(f"Labels : {len(labels)}")

    match_pairs(images, labels)


if __name__ == "__main__":
    main()