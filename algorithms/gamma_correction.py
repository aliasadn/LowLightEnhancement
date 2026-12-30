
import cv2
import numpy as np


def gamma_correction(image, gamma=0.5):
    """
    Improve image brightness using Gamma Correction.

    Parameters:
        image: Input image (uint8).
        gamma: Gamma value (must be greater than zero).

    Returns:
        Enhanced image.
    """

    if image is None:
        raise ValueError("Input image cannot be None.")

    if gamma <= 0:
        raise ValueError("Gamma must be greater than zero.")

    if image.dtype != np.uint8:
        raise ValueError("Input image must have uint8 data type.")

    # Create lookup table
    table = np.array([
        ((i / 255.0) ** gamma) * 255
        for i in range(256)
    ]).clip(0, 255).astype(np.uint8)

    # Apply Gamma Correction
    enhanced_image = cv2.LUT(image, table)

    return enhanced_image
