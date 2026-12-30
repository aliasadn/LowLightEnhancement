
import cv2
import numpy as np

def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Enhance image contrast using CLAHE.

    Parameters:
        image: Input BGR image (uint8).
        clip_limit: Contrast limiting threshold.
        tile_grid_size: Number of local regions.

    Returns:
        Enhanced BGR image.
    """

    if image is None:
        raise ValueError("Input image cannot be None.")

    if image.dtype != np.uint8:
        raise ValueError("Input image must be uint8.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Input must be a 3-channel BGR image.")

    if clip_limit <= 0:
        raise ValueError("Clip limit must be greater than zero.")

    # Convert BGR to YCrCb
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)

    # Split channels
    y, cr, cb = cv2.split(ycrcb)

    # Create CLAHE object
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size
    )

    # Apply CLAHE to luminance channel
    enhanced_y = clahe.apply(y)

    # Merge channels
    enhanced_ycrcb = cv2.merge((enhanced_y, cr, cb))

    # Convert back to BGR
    result = cv2.cvtColor(
        enhanced_ycrcb,
        cv2.COLOR_YCrCb2BGR
    )

    return result