# Low-Light Image Enhancement System 🌙

A Python-based image processing application designed to improve low-light images using classical image enhancement algorithms.

## Application Preview

### Image Enhancement Comparison

![Image Comparison](screenshots/demo.png)

### Performance Analysis

![Performance Metrics](screenshots/metrics.png)

### Color and Noise Analysis

![Color and Noise Analysis](screenshots/charts.png)

## Features

- Upload low-light images.
- Apply three image enhancement algorithms.
- Adjust algorithm parameters.
- Compare original and enhanced images.
- Calculate image quality metrics.
- Visualize image histograms.
- Analyze color saturation and high-frequency variation.
- Download enhanced images.
- Run experiments on multiple images.

## Implemented Algorithms

### 1. Gamma Correction

Adjusts image brightness using a gamma transformation.

### 2. Histogram Equalization

Enhances image contrast by redistributing intensity values.

### 3. CLAHE

Contrast Limited Adaptive Histogram Equalization improves local contrast while limiting excessive amplification.

## Evaluation Metrics

The application calculates:

- Brightness
- Contrast
- Entropy
- Sharpness
- Saturation
- High-Frequency Variation

**Note:** High-Frequency Variation is a statistical indicator, not a direct measurement of image noise. Image texture and edges can also affect it.

PSNR and SSIM are not used because the experiments do not include corresponding ground-truth reference images.

## Technologies

- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Streamlit

## Project Structure

```text
LowLightEnhancement/
├── algorithms/
├── assets/
├── experiments/
├── results/
│   ├── single_image/
│   └── multiple_images/
├── screenshots/
├── utils/
├── app.py
├── compare_algorithms.py
├── compare_multiple_images.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

```bash
git clone https://github.com/aliasadn/LowLightEnhancement.git
cd LowLightEnhancement
```

Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

## Run Experiments

Single-image comparison:

```bash
python compare_algorithms.py
```

Multiple-image comparison:

```bash
python compare_multiple_images.py
```

## Results

Generated images and experiment outputs are stored in:

- `results/single_image/`
- `results/multiple_images/`

## Project Goal

The goal of this project is to implement and compare classical image processing techniques for low-light image enhancement and analyze their effects on brightness, contrast, image details, and color.
