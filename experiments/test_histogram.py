
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

from algorithms.histogram_equalization import histogram_equalization

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_PATH = BASE_DIR / "assets" / "low_light.jpg"
RESULTS_DIR = BASE_DIR / "results" / "single_image"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

result = histogram_equalization(image)

output_path = RESULTS_DIR / "histogram_equalized.jpg"
cv2.imwrite(str(output_path), result)

original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

original_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
result_gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)

plt.figure(figsize=(14, 8))

plt.subplot(2, 2, 1)
plt.imshow(original_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(result_rgb)
plt.title("Histogram Equalization")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.hist(original_gray.ravel(), 256, [0, 256])
plt.title("Original Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")

plt.subplot(2, 2, 4)
plt.hist(result_gray.ravel(), 256, [0, 256])
plt.title("Equalized Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")

plt.tight_layout()

comparison_path = RESULTS_DIR / "histogram_comparison.png"
plt.savefig(comparison_path, dpi=150)

plt.show()
plt.close()

print("Histogram Equalization Results")
print("-" * 40)
print(f"Original brightness: {original_gray.mean():.2f}")
print(f"Enhanced brightness: {result_gray.mean():.2f}")
print("TEST COMPLETED SUCCESSFULLY")
print(f"Results saved in: {RESULTS_DIR}")
