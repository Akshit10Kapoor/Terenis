from pathlib import Path

import cv2
import numpy as np
import torch

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from utils.mask_filters import validate_mask

from utils.dataset import (
    get_dataset_root,
    get_random_image,
    get_label_path,
    load_image,
)

from utils.yolo import (
    read_label_file,
    yolo_to_pixel,
)


def get_device():

    if torch.backends.mps.is_available():
        return "mps"

    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


def load_predictor():
    """
    Loads the SAM2 image predictor.
    """

    device = get_device()

    checkpoint = Path("../sam2/sam2.1_hiera_tiny.pt")

    config = "configs/sam2.1/sam2.1_hiera_t.yaml"

    model = build_sam2(
        config,
        checkpoint,
        device=device,
    )

    predictor = SAM2ImagePredictor(model)

    return predictor

def get_first_prompt(image, annotations):
    """
    Returns the first YOLO bounding box as a SAM2 prompt.
    """

    image_height, image_width = image.shape[:2]

    annotation = annotations[0]

    x1, y1, x2, y2 = yolo_to_pixel(
        annotation,
        image_width,
        image_height,
    )

    return np.array([x1, y1, x2, y2])


def prepare_image(image):
    """
    Converts OpenCV BGR image to RGB.
    """

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

def generate_masks(predictor, image, annotations):
    """
    Generates one segmentation mask for every YOLO annotation.
    Filters out low-quality masks.
    """

    image_height, image_width = image.shape[:2]

    masks = []

    accepted = 0
    rejected = 0

    for annotation in annotations:

        x1, y1, x2, y2 = yolo_to_pixel(
            annotation,
            image_width,
            image_height,
        )

        box = np.array([x1, y1, x2, y2])

        prediction, scores, logits = predictor.predict(
            box=box,
            multimask_output=False,
        )

        mask = prediction[0] > 0.5

        if not validate_mask(mask, box):
            rejected += 1
            continue

        accepted += 1

        masks.append(
            {
                "box": box,
                "mask": mask,
            }
        )

    print()
    print("Mask Filtering")
    print("----------------------------")
    print(f"Accepted : {accepted}")
    print(f"Rejected : {rejected}")

    return masks

def visualize_mask(mask):
    """
    Displays the generated binary mask.
    """

    mask_image = (mask.astype("uint8")) * 255

    cv2.imshow("SAM2 Mask", mask_image)

    cv2.waitKey(0)

    cv2.destroyAllWindows()

def overlay_mask(image, mask):
    """
    Overlays the segmentation mask on the original image.
    """

    overlay = image.copy()

    overlay[mask] = (0, 255, 0)

    blended = cv2.addWeighted(
        image,
        0.7,
        overlay,
        0.3,
        0,
    )

    cv2.imshow("SAM2 Overlay", blended)

    cv2.waitKey(0)

    cv2.destroyAllWindows()

def draw_bounding_box(image, box):
    """
    Draws the YOLO bounding box on the image.
    """

    output = image.copy()

    x1, y1, x2, y2 = map(int, box)

    cv2.rectangle(
        output,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        2,
    )

    return output

def overlay_mask(image, mask):
    """
    Overlays the segmentation mask on the image.
    """

    output = image.copy()

    output[mask] = (0, 255, 0)

    blended = cv2.addWeighted(
        image,
        0.7,
        output,
        0.3,
        0,
    )

    return blended

def visualize_prediction(image, predictions):
    """
    Displays every bounding box and segmentation mask.
    """

    output = image.copy()

    for prediction in predictions:

        box = prediction["box"]
        mask = prediction["mask"]

        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2,
        )

        output[mask] = (0, 255, 0)

    output = cv2.addWeighted(
        image,
        0.7,
        output,
        0.3,
        0,
    )

    cv2.imshow("SAM2 Prediction", output)

    cv2.waitKey(0)

    cv2.destroyAllWindows()


def main():

    # Load the SAM2 predictor
    predictor = load_predictor()

    # Dataset
    dataset_root = get_dataset_root()

    image_path = get_random_image(dataset_root)

    label_path = get_label_path(image_path)

    # Load image
    image = load_image(image_path)

    # Read YOLO labels
    annotations = read_label_file(label_path)

    # Skip background images
    if len(annotations) == 0:
        print("No potholes in this image.")
        return

    # Prepare image for SAM2
    rgb_image = prepare_image(image)

    predictor.set_image(rgb_image)

    print(f"Image      : {image_path.name}")
    print(f"Resolution : {image.shape[1]} x {image.shape[0]}")
    print(f"Labels     : {len(annotations)}")

    # Generate masks for every pothole
    predictions = generate_masks(
        predictor,
        image,
        annotations,
    )

    if len(predictions) == 0:
        print("No valid masks after filtering.")
        return

    print(f"Generated Masks : {len(predictions)}")

    # Visualize all predictions
    visualize_prediction(
        image,
        predictions,
    )


if __name__ == "__main__":
    main()