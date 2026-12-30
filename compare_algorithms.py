
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from algorithms.gamma_correction import gamma_correction
from algorithms.histogram_equalization import histogram_equalization
from algorithms.clahe import apply_clahe
from utils.image_metrics import calculate_metrics


# Project paths
BASE_DIR = Path(__file__).resolve().parent

IMAGE_PATH = BASE_DIR / "assets" / "low_light.jpg"
RESULTS_DIR = BASE_DIR / "results" / "single_image"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Read image
original = cv2.imread(str(IMAGE_PATH))

if original is None:
    raise FileNotFoundError(
        f"Input image not found: {IMAGE_PATH}"
    )


# Apply algorithms
gamma_result = gamma_correction(original, gamma=0.6)

histogram_result = histogram_equalization(original)

clahe_result = apply_clahe(
    original,
    clip_limit=2.0,
    tile_grid_size=(8, 8)
)


# Calculate metrics
images = {
    "Original": original,
    "Gamma Correction": gamma_result,
    "Histogram Equalization": histogram_result,
    "CLAHE": clahe_result
}

results = []

for name, image in images.items():
    metrics = calculate_metrics(image)

    results.append({
        "Algorithm": name,
        **metrics
    })


# Create comparison table
df = pd.DataFrame(results)

print("\nIMAGE QUALITY COMPARISON")
print("=" * 75)
print(df.to_string(index=False))


# Save results as CSV
csv_path = RESULTS_DIR / "algorithm_comparison.csv"

df.to_csv(
    csv_path,
    index=False,
    encoding="utf-8-sig"
)


# Plot comparison charts
metrics_names = [
    "Brightness",
    "Contrast",
    "Entropy",
    "Sharpness"
]

fig, axes = plt.subplots(
    2,
    2,
    figsize=(13, 9)
)

for ax, metric in zip(axes.flat, metrics_names):
    ax.bar(df["Algorithm"], df[metric])

    ax.set_title(metric)
    ax.set_ylabel("Value")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

plt.tight_layout()

chart_path = RESULTS_DIR / "metrics_comparison.png"

plt.savefig(
    chart_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


print("\nCOMPARISON COMPLETED SUCCESSFULLY")
print(f"CSV saved: {csv_path}")
print(f"Chart saved: {chart_path}")
