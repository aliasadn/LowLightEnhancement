
import cv2
import numpy as np

def histogram_equalization(image):
    """
    Improve image contrast using Histogram Equalization.

    The operation is applied to the luminance channel
    to reduce unwanted color changes.

    Parameters:
        image: Input BGR image (uint8).

    Returns:
        Contrast-enhanced BGR image.
    """

    if image is None:
        raise ValueError("Input image cannot be None.")

    if image.dtype != np.uint8:
        raise ValueError("Input image must have uint8 data type.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Input must be a 3-channel BGR image.")

    # Convert BGR image to YCrCb color space
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)

    # Split luminance and chrominance channels
    y, cr, cb = cv2.split(ycrcb)

    # Apply Histogram Equalization to luminance
    equalized_y = cv2.equalizeHist(y)

    # Merge channels
    equalized_image = cv2.merge((equalized_y, cr, cb))

    # Convert back to BGR
    result = cv2.cvtColor(
        equalized_image,
        cv2.COLOR_YCrCb2BGR
    )

    return result