from pathlib import Path


def read_segmentation_label(label_path):
    """
    Reads a YOLO segmentation label file.

    Returns:
        A list of annotations.
        Each annotation contains:
            - class_id
            - polygon (list of normalized (x, y) points)
    """

    annotations = []

    with open(label_path, "r") as file:
        for line in file:

            line = line.strip()

            if not line:
                continue

            values = list(map(float, line.split()))

            class_id = int(values[0])

            coordinates = values[1:]

            polygon = []

            for i in range(0, len(coordinates), 2):
                x = coordinates[i]
                y = coordinates[i + 1]

                polygon.append((x, y))

            annotations.append({
                "class_id": class_id,
                "polygon": polygon
            })

    return annotations


if __name__ == "__main__":

    sample_label = Path(
        "../dataset/BharatPotHole/BharatPotHole/train/labels"
    )

    label_file = next(sample_label.glob("*.txt"))

    annotations = read_segmentation_label(label_file)

    print(f"Label file: {label_file.name}")
    print(f"Number of annotations: {len(annotations)}")

    if annotations:
        print("\nFirst annotation:")
        print(annotations[0])
    print(label_file)

    with open(label_file) as f:
        print(f.read())