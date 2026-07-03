import cv2

from generate_mask import (
    load_predictor,
    prepare_image,
    generate_masks,
    visualize_prediction,
)

from utils.dataset import (
    get_dataset_root,
    get_random_annotated_image,
    get_label_path,
    load_image,
)

from utils.yolo import (
    read_label_file,
)


def generate_predictions(predictor, image, annotations):
    """
    Generates SAM2 predictions for every pothole.
    """

    rgb_image = prepare_image(image)

    predictor.set_image(rgb_image)

    predictions = generate_masks(
        predictor,
        image,
        annotations,
    )

    return predictions


def show_image_information(image_path, annotations, predictions):
    """
    Prints information about the current image.
    """

    print("\n" + "=" * 60)

    print(f"Image       : {image_path.name}")
    print(f"Potholes    : {len(annotations)}")
    print(f"Masks       : {len(predictions)}")

    print("=" * 60)


def validate_image(predictor):
    """
    Runs the complete validation pipeline for one image.
    """

    dataset_root = get_dataset_root()

    image_path = get_random_annotated_image(dataset_root)

    label_path = get_label_path(image_path)

    image = load_image(image_path)

    annotations = read_label_file(label_path)

    predictions = generate_predictions(
        predictor,
        image,
        annotations,
    )

    show_image_information(
        image_path,
        annotations,
        predictions,
    )

    visualize_prediction(
        image,
        predictions,
    )


def main():

    predictor = load_predictor()

    while True:

        validate_image(predictor)

        key = input(
            "\n[N] Next Image | [Q] Quit : "
        ).strip().lower()

        if key == "q":
            break


if __name__ == "__main__":
    main()