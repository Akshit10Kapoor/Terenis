import cv2

def read_label_file(label_path):
    """
    Reads a YOLO label file.
    """

    annotations = []

    with open(label_path, "r") as file:

        for line in file:

            values = line.strip().split()

            if len(values) != 5:
                continue

            annotations.append({
                "class_id": int(values[0]),
                "center_x": float(values[1]),
                "center_y": float(values[2]),
                "width": float(values[3]),
                "height": float(values[4]),
            })

    return annotations

def yolo_to_pixel(annotation, image_width, image_height):
    """
    Converts YOLO coordinates into pixel coordinates.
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

