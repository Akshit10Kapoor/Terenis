from pathlib import Path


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


if __name__ == "__main__":

    sample = Path(
        "/Users/akshitkapoor/Documents/terenis_training/dataset/BharatPotHole/BharatPotHole/train/labels/YOUR_LABEL_FILE.txt"
    )

    annotations = read_label_file(sample)

    print(f"Total Objects: {len(annotations)}")

    print("\nFirst Annotation:")
    print(annotations[0])

    print("\nLast Annotation:")
    print(annotations[-1])