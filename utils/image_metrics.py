
import cv2
import numpy as np


def calculate_metrics(image):
    """
    Calculate image quality measurements.
    """

    if image is None:
        raise ValueError("Image cannot be None.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Average brightness
    brightness = np.mean(gray)

    # Global contrast
    contrast = np.std(gray)

    # Image entropy
    histogram = cv2.calcHist(
        [gray], [0], None, [256], [0, 256]
    )

    probabilities = histogram / histogram.sum()
    probabilities = probabilities[probabilities > 0]

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    # Laplacian variance (detail/sharpness indicator)
    sharpness = cv2.Laplacian(
        gray, cv2.CV_64F
    ).var()

    return {
        "Brightness": round(float(brightness), 2),
        "Contrast": round(float(contrast), 2),
        "Entropy": round(float(entropy), 2),
        "Sharpness": round(float(sharpness), 2)
    }
