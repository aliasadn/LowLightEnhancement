
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from algorithms.gamma_correction import gamma_correction
from algorithms.histogram_equalization import histogram_equalization
from algorithms.clahe import apply_clahe


# ==================================
# Page Configuration
# ==================================

st.set_page_config(
    page_title="LowLight Enhancement",
    page_icon="🌙",
    layout="wide"
)

st.title("🌙 LowLight Enhancement")
st.caption("Professional Low-Light Image Enhancement System")


# ==================================
# Image Metrics
# ==================================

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

    sharpness = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    # Mean color saturation
    saturation = np.mean(hsv[:, :, 1])

    # High-frequency residual MAD (noise indicator)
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


# ==================================
# Image Upload
# ==================================

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:
        st.error("Invalid image file.")
        st.stop()


    # ==================================
    # Algorithm Settings
    # ==================================

    st.header("⚙️ Algorithm Settings")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("Gamma Correction")

        gamma = st.slider(
            "Gamma Value",
            min_value=0.1,
            max_value=2.0,
            value=0.5,
            step=0.1
        )

    with col2:

        st.subheader("Histogram Equalization")

        st.info(
            "Standard Histogram Equalization "
            "does not require a user-defined parameter."
        )

    with col3:

        st.subheader("CLAHE")

        clahe_clip = st.slider(
            "Clip Limit",
            min_value=1.0,
            max_value=5.0,
            value=2.0,
            step=0.5
        )

        clahe_grid = st.slider(
            "Tile Grid Size",
            min_value=2,
            max_value=16,
            value=8,
            step=2
        )


    # ==================================
    # Apply Algorithms
    # ==================================

    original = image

    gamma_img = gamma_correction(
        image,
        gamma
    )

    histogram_img = histogram_equalization(
        image
    )

    clahe_img = apply_clahe(
        image,
        clip_limit=clahe_clip,
        tile_grid_size=(clahe_grid, clahe_grid)
    )


    # ==================================
    # Image Comparison
    # ==================================

    st.divider()

    st.header("🖼️ Image Comparison")

    images = {
        "Original": original,
        "Gamma Correction": gamma_img,
        "Histogram Equalization": histogram_img,
        "CLAHE": clahe_img
    }

    cols = st.columns(4)

    for col, (name, img) in zip(cols, images.items()):

        with col:

            st.subheader(name)

            rgb_image = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )

            st.image(
                rgb_image,
                use_container_width=True
            )

            success, encoded = cv2.imencode(
                ".png",
                img
            )

            if success:

                st.download_button(
                    label=f"Download {name}",
                    data=encoded.tobytes(),
                    file_name=(
                        f"{name.lower().replace(' ', '_')}.png"
                    ),
                    mime="image/png",
                    key=name
                )


    # ==================================
    # Histogram Analysis
    # ==================================

    st.divider()

    st.header("📉 Histogram Analysis")

    st.write(
        "Comparison of brightness intensity distributions "
        "before and after image enhancement."
    )

    st.caption(
        "Histograms are calculated from the Y (luminance) "
        "channel of the YCrCb color space."
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    for name, img in images.items():

        y_channel = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2YCrCb
        )[:, :, 0]

        ax.hist(
            y_channel.ravel(),
            bins=256,
            range=(0, 256),
            density=True,
            histtype="step",
            linewidth=1.8,
            label=name
        )

    ax.set_title("Brightness Histogram Comparison")
    ax.set_xlabel("Pixel Intensity (0-255)")
    ax.set_ylabel("Probability Density")
    ax.set_xlim(0, 255)
    ax.legend()
    ax.grid(
        linestyle="--",
        alpha=0.3
    )

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


    # ==================================
    # Performance Analysis
    # ==================================

    st.divider()

    st.header("📈 Performance Analysis")

    results = []

    for name, img in images.items():

        metrics_result = calculate_metrics(img)
        metrics_result["Algorithm"] = name
        results.append(metrics_result)

    df = pd.DataFrame(results)

    df = df[
        [
            "Algorithm",
            "Brightness",
            "Contrast",
            "Entropy",
            "Sharpness",
            "Saturation",
            "HF Variation"
        ]
    ]

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


    # ==================================
    # Color and Noise Analysis
    # ==================================

    st.divider()

    st.header("🎨 Color and Noise Analysis")

    st.write(
        "Color saturation and high-frequency variation "
        "are compared across the original and enhanced images."
    )

    st.info(
        "HF Variation is a statistical indicator based on "
        "the median absolute deviation of high-frequency "
        "residuals. Image texture and edges can also affect it; "
        "therefore, it is not a direct measurement of noise."
    )

    analysis_cols = st.columns(2)

    with analysis_cols[0]:

        st.subheader("Color Saturation")

        fig, ax = plt.subplots(figsize=(7, 4))

        bars = ax.barh(
            df["Algorithm"],
            df["Saturation"]
        )

        ax.invert_yaxis()
        ax.set_xlabel("Mean Saturation (0-255)")
        ax.set_xlim(
            0,
            max(float(df["Saturation"].max()) * 1.2, 1)
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=4
        )

        ax.grid(
            axis="x",
            linestyle="--",
            alpha=0.3
        )

        ax.set_axisbelow(True)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with analysis_cols[1]:

        st.subheader("High-Frequency Variation")

        fig, ax = plt.subplots(figsize=(7, 4))

        bars = ax.barh(
            df["Algorithm"],
            df["HF Variation"]
        )

        ax.invert_yaxis()
        ax.set_xlabel("HF Variation (MAD-based)")

        ax.set_xlim(
            0,
            max(float(df["HF Variation"].max()) * 1.2, 1)
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=4
        )

        ax.grid(
            axis="x",
            linestyle="--",
            alpha=0.3
        )

        ax.set_axisbelow(True)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


    # ==================================
    # Visual Metrics Comparison
    # ==================================

    st.divider()

    st.header("📊 Visual Metrics Comparison")

    metrics_list = [
        ("Brightness", "Brightness Comparison"),
        ("Contrast", "Contrast Comparison"),
        ("Entropy", "Entropy Comparison"),
        ("Sharpness", "Sharpness Comparison")
    ]

    for i in range(0, len(metrics_list), 2):

        col1, col2 = st.columns(2)

        for col, (metric, title) in zip(
            [col1, col2],
            metrics_list[i:i + 2]
        ):

            with col:

                st.subheader(title)

                fig, ax = plt.subplots(
                    figsize=(8, 4)
                )

                bars = ax.barh(
                    df["Algorithm"],
                    df[metric]
                )

                ax.invert_yaxis()

                ax.set_xlabel(metric)
                ax.set_ylabel("Algorithm")

                ax.bar_label(
                    bars,
                    fmt="%.2f",
                    padding=5,
                    fontsize=9
                )

                max_value = float(df[metric].max())

                ax.set_xlim(
                    0,
                    max_value * 1.20 if max_value > 0 else 1
                )

                ax.grid(
                    axis="x",
                    linestyle="--",
                    alpha=0.3
                )

                ax.set_axisbelow(True)

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)


    # ==================================
    # Completion Message
    # ==================================

    st.divider()

    st.success(
        "Image enhancement and performance analysis "
        "completed successfully!"
    )


else:

    st.info(
        "Please upload an image to start enhancement."
    )
