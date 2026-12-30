
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from algorithms.gamma_correction import gamma_correction
from algorithms.histogram_equalization import histogram_equalization
from algorithms.clahe import apply_clahe


# ==========================================
# Project Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

ASSETS_DIR = BASE_DIR / "assets"
RESULTS_DIR = BASE_DIR / "results" / "multiple_images"

GAMMA_VALUE = 0.5
CLAHE_CLIP_LIMIT = 2.0
CLAHE_GRID_SIZE = 8

IMAGE_FILES = [
    "low_light.jpg",
    "dark_ocean.webp",
    "night_city.webp",
    "indoor_low_light.webp"
]


# ==========================================
# Calculate Image Metrics
# ==========================================

def calculate_metrics(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    brightness = np.mean(gray)
    contrast = np.std(gray)

    # Entropy
    histogram = cv2.calcHist(
        [gray],
        [0],
        None,
        [256],
        [0, 256]
    ).flatten()

    probability = histogram / histogram.sum()
    probability = probability[probability > 0]

    entropy = -np.sum(
        probability * np.log2(probability)
    )

    # Sharpness
    sharpness = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    # Color saturation
    saturation = np.mean(hsv[:, :, 1])

    # High-frequency variation (MAD-based indicator)
    gray_float = gray.astype(np.float32)

    blurred = cv2.GaussianBlur(
        gray_float,
        (3, 3),
        0
    )

    residual = gray_float - blurred
    residual_median = np.median(residual)

    noise_indicator = (
        np.median(
            np.abs(residual - residual_median)
        ) / 0.6745
    )

    return {
        "Brightness": round(float(brightness), 2),
        "Contrast": round(float(contrast), 2),
        "Entropy": round(float(entropy), 2),
        "Sharpness": round(float(sharpness), 2),
        "Saturation": round(float(saturation), 2),
        "HF Variation": round(float(noise_indicator), 2)
    }


# ==========================================
# Apply Enhancement Algorithms
# ==========================================

def process_image(image):

    return {
        "Original": image,

        "Gamma Correction": gamma_correction(
            image,
            GAMMA_VALUE
        ),

        "Histogram Equalization": histogram_equalization(
            image
        ),

        "CLAHE": apply_clahe(
            image,
            clip_limit=CLAHE_CLIP_LIMIT,
            tile_grid_size=(
                CLAHE_GRID_SIZE,
                CLAHE_GRID_SIZE
            )
        )
    }


# ==========================================
# Create Results Directory
# ==========================================

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# Main Experiment
# ==========================================

all_results = []

print("\nLOW-LIGHT IMAGE ENHANCEMENT")
print("MULTI-IMAGE EXPERIMENT")
print("=" * 60)

for image_file in IMAGE_FILES:

    image_path = ASSETS_DIR / image_file

    if not image_path.exists():
        print(f"\nWARNING: Image not found: {image_path}")
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"\nWARNING: Cannot read image: {image_file}")
        continue

    image_name = image_path.stem

    print(f"\nProcessing: {image_file}")

    image_results_dir = RESULTS_DIR / image_name

    image_results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    processed_images = process_image(image)

    for algorithm_name, processed_image in processed_images.items():

        metrics = calculate_metrics(processed_image)

        metrics["Image"] = image_name
        metrics["Algorithm"] = algorithm_name

        all_results.append(metrics)

        output_name = (
            algorithm_name.lower().replace(" ", "_") + ".png"
        )

        output_path = image_results_dir / output_name

        success = cv2.imwrite(
            str(output_path),
            processed_image
        )

        if not success:
            raise OSError(f"Could not save image: {output_path}")

        print(
            f"  {algorithm_name}: "
            f"Brightness={metrics['Brightness']}, "
            f"Contrast={metrics['Contrast']}, "
            f"Entropy={metrics['Entropy']}, "
            f"Sharpness={metrics['Sharpness']}, "
            f"Saturation={metrics['Saturation']}, "
            f"HF Variation={metrics['HF Variation']}"
        )


# ==========================================
# Save Experiment Results
# ==========================================

if not all_results:
    raise RuntimeError("No images were processed.")

df = pd.DataFrame(all_results)

df = df[
    [
        "Image",
        "Algorithm",
        "Brightness",
        "Contrast",
        "Entropy",
        "Sharpness",
        "Saturation",
        "HF Variation"
    ]
]

csv_path = RESULTS_DIR / "multi_image_comparison.csv"

df.to_csv(
    csv_path,
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# Generate Comparison Charts
# ==========================================

metrics_list = [
    "Brightness",
    "Contrast",
    "Entropy",
    "Sharpness",
    "Saturation",
    "HF Variation"
]

for metric in metrics_list:

    pivot_df = df.pivot(
        index="Image",
        columns="Algorithm",
        values=metric
    )

    ax = pivot_df.plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8
    )

    ax.set_title(
        f"{metric} Comparison Across Images"
    )

    ax.set_xlabel("Test Images")
    ax.set_ylabel(metric)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    plt.xticks(rotation=0)
    plt.legend(title="Algorithm")
    plt.tight_layout()

    chart_path = RESULTS_DIR / (
        f"{metric.lower().replace(' ', '_')}_comparison.png"
    )

    plt.savefig(
        chart_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================
# Final Report
# ==========================================

print("\n" + "=" * 60)
print("EXPERIMENT COMPLETED SUCCESSFULLY")

print("\nResults Table:")
print(df.to_string(index=False))

print("\nSaved Files:")
print(f"CSV: {csv_path}")
print(f"Charts: {RESULTS_DIR}")

print("\nAll experiments finished.")
