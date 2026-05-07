from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from config import get_config
from predict import load_model_for_inference, predict_from_array, save_prediction_assets
from utils.helpers import format_device_name, get_device


st.set_page_config(
    page_title="Structural Fault Detection Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            .stApp {
                background: radial-gradient(circle at top left, #102b43, #07131d 55%, #040b12 100%);
                color: #eff7ff;
            }
            .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2rem;
            }
            .hero-panel {
                padding: 1.6rem 1.8rem;
                border-radius: 24px;
                background: rgba(10, 23, 36, 0.72);
                border: 1px solid rgba(114, 167, 210, 0.18);
                box-shadow: 0 20px 60px rgba(0, 0, 0, 0.25);
                backdrop-filter: blur(14px);
            }
            .metric-card {
                padding: 1rem;
                border-radius: 18px;
                background: rgba(13, 31, 45, 0.85);
                border: 1px solid rgba(102, 217, 255, 0.16);
                text-align: center;
            }
            .metric-label {
                font-size: 0.8rem;
                letter-spacing: 0.1em;
                text-transform: uppercase;
                color: #81c7eb;
            }
            .metric-value {
                font-size: 1.45rem;
                font-weight: 700;
                color: #f6fbff;
                margin-top: 0.35rem;
            }
            .panel-label {
                font-size: 0.82rem;
                letter-spacing: 0.1em;
                text-transform: uppercase;
                color: #69d9ff;
                margin-bottom: 0.25rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_inference_bundle(checkpoint_path: str):
    device = get_device()
    model, checkpoint = load_model_for_inference(checkpoint_path, device)
    return model, checkpoint, device


def metric_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_styles()
    config = get_config()

    st.markdown(
        """
        <div class="hero-panel">
            <div class="panel-label">Modified U-Net Final-Year Project</div>
            <h1 style="margin:0 0 0.6rem 0;">Automated Pixel-Level Detection of Structural Faults</h1>
            <p style="margin:0;color:#c9dceb;line-height:1.7;">
                Upload an infrastructure surface image and the dashboard will run ResU-Net segmentation locally,
                then present the source frame, predicted crack mask, overlay visualization, and key inference metrics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.header("Inference Settings")
    checkpoint_path = st.sidebar.text_input("Checkpoint path", value=str(config.checkpoint_path))
    image_size = st.sidebar.selectbox("Input size", options=[256, 512], index=0 if config.image_size == 256 else 1)
    threshold = st.sidebar.slider("Mask threshold", min_value=0.10, max_value=0.90, value=float(config.threshold), step=0.01)
    st.sidebar.caption("The app uses CUDA automatically when available, otherwise CPU fallback is used.")

    uploaded_file = st.file_uploader("Upload a concrete or infrastructure image", type=["jpg", "jpeg", "png"])
    if uploaded_file is None:
        st.info("Upload an image to start the local demo.")
        return

    try:
        model, checkpoint, device = get_inference_bundle(checkpoint_path)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.caption("Train the model first or point the sidebar to a valid checkpoint file.")
        return

    image = Image.open(uploaded_file).convert("RGB")
    image_rgb = np.array(image)
    mode_label = f"ResU-Net ({format_device_name(device)})"

    with st.spinner("Running pixel-level crack segmentation..."):
        result = predict_from_array(
            model=model,
            image_rgb=image_rgb,
            device=device,
            image_size=image_size,
            threshold=threshold,
            mode_label=mode_label,
            source_name=uploaded_file.name,
        )
        saved_assets = save_prediction_assets(result, config.output_root, Path(uploaded_file.name).stem)

    metric_columns = st.columns(5)
    with metric_columns[0]:
        metric_card("Confidence", f"{result.confidence * 100:.2f}%")
    with metric_columns[1]:
        metric_card("Crack Area", f"{result.crack_area_percentage:.2f}%")
    with metric_columns[2]:
        metric_card("Mask Pixels", f"{result.mask_pixels:,}")
    with metric_columns[3]:
        metric_card("Latency", f"{result.latency_ms:.2f} ms")
    with metric_columns[4]:
        metric_card("Mode", result.mode)

    image_columns = st.columns(3)
    with image_columns[0]:
        st.markdown('<div class="panel-label">Source frame</div>', unsafe_allow_html=True)
        st.image(result.original_rgb, use_container_width=True)
    with image_columns[1]:
        st.markdown('<div class="panel-label">Predicted crack mask</div>', unsafe_allow_html=True)
        st.image(result.binary_mask, use_container_width=True, clamp=True)
    with image_columns[2]:
        st.markdown('<div class="panel-label">Highlighted crack regions</div>', unsafe_allow_html=True)
        st.image(result.overlay_rgb, use_container_width=True)

    st.success(
        "Outputs saved locally:\n"
        f"- Mask: {saved_assets['mask_path']}\n"
        f"- Overlay: {saved_assets['overlay_path']}\n"
        f"- Panel: {saved_assets['panel_path']}"
    )
    st.caption(f"Loaded checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
