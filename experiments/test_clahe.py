
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

from algorithms.clahe import apply_clahe
from algorithms.histogram_equalization import histogram_equalization

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_PATH = BASE_DIR / "assets" / "low_light.jpg"
RESULTS_DIR = BASE_DIR / "results" / "single_image"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

histogram_result = histogram_equalization(image)

clahe_result = apply_clahe(
    image,
    clip_limit=2.0,
    tile_grid_size=(8, 8)
)

cv2.imwrite(
    str(RESULTS_DIR / "clahe_result.jpg"),
    clahe_result
)

original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

histogram_rgb = cv2.cvtColor(
    histogram_result,
    cv2.COLOR_BGR2RGB
)

clahe_rgb = cv2.cvtColor(
    clahe_result,
    cv2.COLOR_BGR2RGB
)

plt.figure(figsize=(15, 6))

plt.subplot(1, 3, 1)
plt.imshow(original_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(histogram_rgb)
plt.title("Histogram Equalization")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(clahe_rgb)
plt.title("CLAHE")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    str(RESULTS_DIR / "clahe_comparison.png"),
    dpi=150
)

plt.show()
plt.close()

original_gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

histogram_gray = cv2.cvtColor(
    histogram_result,
    cv2.COLOR_BGR2GRAY
)

clahe_gray = cv2.cvtColor(
    clahe_result,
    cv2.COLOR_BGR2GRAY
)

print("-" * 45)
print("CLAHE EXPERIMENT RESULTS")
print("-" * 45)

print(f"Original brightness: {original_gray.mean():.2f}")
print(f"Histogram brightness: {histogram_gray.mean():.2f}")
print(f"CLAHE brightness: {clahe_gray.mean():.2f}")

print("-" * 45)
print("TEST COMPLETED SUCCESSFULLY")
print(f"Results saved in: {RESULTS_DIR}")
