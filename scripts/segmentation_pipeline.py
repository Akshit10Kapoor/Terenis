from utils.dataset import (
    get_dataset_root,
    get_random_image,
    get_label_path,
    load_image,
)

from utils.yolo import (
    read_label_file,
    yolo_to_pixel
)

def prepare_sam2_inputs(image, annotations):
    """
    Converts YOLO annotations into SAM2 bounding box prompts.

    Returns:
        List of SAM2 bounding boxes.
    """

    image_height, image_width = image.shape[:2]

    sam2_boxes = []

    for annotation in annotations:

        x1, y1, x2, y2 = yolo_to_pixel(
            annotation,
            image_width,
            image_height
        )

        sam2_boxes.append(
            [x1, y1, x2, y2]
        )

    return sam2_boxes


def main():

    dataset_root = get_dataset_root()

    image_path = get_random_image(dataset_root)

    label_path = get_label_path(image_path)

    image = load_image(image_path)

    annotations = read_label_file(label_path)

    sam2_boxes = prepare_sam2_inputs(
        image,
        annotations
    )

    print(f"SAM2 Prompts : {len(sam2_boxes)}")

    if sam2_boxes:
        print("First Prompt :", sam2_boxes[0])

    print(f"Image      : {image_path.name}")
    print(f"Labels     : {len(annotations)}")
    print(f"Resolution : {image.shape[1]} x {image.shape[0]}")


if __name__ == "__main__":
    main()