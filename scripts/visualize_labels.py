from pathlib import Path
import random

import cv2

DATASET_PATH = Path(
    "/Users/akshitkapoor/Documents/terenis_training/dataset/BharatPotHole/BharatPotHole"
)

def read_label_file(label_path: Path):
    """
    Reads one YOLO label file.
    """

    annotations = []

    with open(label_path, "r") as file:

        for line_number, line in enumerate(file, start=1):

            line = line.strip()

            if not line:
                continue

            values = line.split()

            if len(values) != 5:
                print(
                    f"Warning: Invalid annotation in {label_path.name} "
                    f"(Line {line_number})"
                )
                continue

            try:
                class_id = int(values[0])
                center_x = float(values[1])
                center_y = float(values[2])
                width = float(values[3])
                height = float(values[4])

            except ValueError:
                print(
                    f"Warning: Unable to parse annotation in "
                    f"{label_path.name} (Line {line_number})"
                )
                continue

            annotation = {
                "class_id": class_id,
                "center_x": center_x,
                "center_y": center_y,
                "width": width,
                "height": height,
            }

            annotations.append(annotation)

    return annotations

def yolo_to_pixel(annotation, image_width, image_height):
    """
    Convert YOLO normalized coordinates to OpenCV pixel coordinates.

    Returns:
        (x1, y1, x2, y2)
    """

    center_x = annotation["center_x"] * image_width
    center_y = annotation["center_y"] * image_height

    width = annotation["width"] * image_width
    height = annotation["height"] * image_height

    x1 = int(center_x - width / 2)
    y1 = int(center_y - height / 2)

    x2 = int(center_x + width / 2)
    y2 = int(center_y + height / 2)

    return x1, y1, x2, y2

def draw_boxes(image, annotations):
    """
    Draw all bounding boxes on an image.

    Returns:
        Annotated image
    """

    image_height, image_width = image.shape[:2]

    for annotation in annotations:

        x1, y1, x2, y2 = yolo_to_pixel(
            annotation,
            image_width,
            image_height
        )

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

    return image

def get_random_image(image_folder: Path):
    """
    Select a random image from a folder.

    Returns:
        Path object of the selected image.
    """

    image_extensions = {".jpg", ".jpeg", ".png"}

    images = [
        file
        for file in image_folder.rglob("*")
        if file.is_file() and file.suffix.lower() in image_extensions
    ]

    if not images:
        raise FileNotFoundError(f"No images found in {image_folder}")

    return random.choice(images)

def visualize_random_image():
    """
    Select a random training image, load its annotations,
    draw bounding boxes, and display it.
    """

    image_folder = DATASET_PATH / "train" / "images"
    label_folder = DATASET_PATH / "train" / "labels"

    # Select a random image
    image_path = get_random_image(image_folder)

    print(f"Selected Image: {image_path.name}")

    # Read the image
    image = cv2.imread(str(image_path))

    if image is None:
        print("Error: Unable to read image.")
        return

    # Find the corresponding label file
    label_path = (
        label_folder /
        f"{image_path.stem}.txt"
    )

    if not label_path.exists():
        print(f"No label file found for {image_path.name}")
        return

    # Read annotations
    annotations = read_label_file(label_path)

    print(f"Objects Found: {len(annotations)}")

    # Draw bounding boxes
    image = draw_boxes(image, annotations)

    # Display image
    cv2.imshow("YOLO Annotation Viewer", image)

    print("Press any key inside the image window to close...")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():

    print("=" * 60)
    print("YOLO Dataset Visualizer")
    print("=" * 60)

    if not DATASET_PATH.exists():
        print("Dataset not found.")
        return

    visualize_random_image()


if __name__ == "__main__":
    main()