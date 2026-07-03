import numpy as np


def mask_area(mask):
    """
    Returns the number of foreground pixels.
    """

    return int(np.count_nonzero(mask))

def box_area(box):
    """
    Returns bounding box area.
    """

    x1, y1, x2, y2 = box

    return (x2 - x1) * (y2 - y1)

def mask_box_ratio(mask, box):
    """
    Returns the percentage of the YOLO box
    occupied by the segmentation mask.
    """

    m_area = mask_area(mask)
    b_area = box_area(box)

    if b_area == 0:
        return 0

    return m_area / b_area


def touches_border(mask):
    """
    Returns True if the mask touches
    any image border.
    """

    if np.any(mask[0]):
        return True

    if np.any(mask[-1]):
        return True

    if np.any(mask[:, 0]):
        return True

    if np.any(mask[:, -1]):
        return True

    return False


def validate_mask(mask, box):

    area = mask_area(mask)

    ratio = mask_box_ratio(mask, box)

    if area < 40:
        return False

    if ratio < 0.05:
        return False

    if touches_border(mask):
        return False

    return True