
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

from algorithms.gamma_correction import gamma_correction

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_PATH = BASE_DIR / "assets" / "low_light.jpg"
RESULTS_DIR = BASE_DIR / "results" / "single_image"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

gamma_values = [0.4, 0.6, 0.8, 1.0]

original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(14, 9))

plt.subplot(2, 3, 1)
plt.imshow(original_rgb)
plt.title("Original Image")
plt.axis("off")

print("Gamma Correction Results")
print("-" * 40)
print(f"Original brightness: {image.mean():.2f}")

for index, gamma in enumerate(gamma_values, start=2):

    enhanced = gamma_correction(image, gamma)

    output_path = RESULTS_DIR / f"gamma_{gamma}.jpg"
    cv2.imwrite(str(output_path), enhanced)

    enhanced_rgb = cv2.cvtColor(
        enhanced,
        cv2.COLOR_BGR2RGB
    )

    plt.subplot(2, 3, index)
    plt.imshow(enhanced_rgb)
    plt.title(f"Gamma = {gamma}")
    plt.axis("off")

    print(
        f"Gamma {gamma}: "
        f"Brightness = {enhanced.mean():.2f}"
    )

plt.tight_layout()

comparison_path = RESULTS_DIR / "gamma_comparison.png"

plt.savefig(comparison_path, dpi=150)
plt.show()
plt.close()

print("-" * 40)
print("TEST COMPLETED SUCCESSFULLY")
print(f"Results saved in: {RESULTS_DIR}")
