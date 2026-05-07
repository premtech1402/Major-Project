from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from utils.helpers import ensure_dir


def mask_to_display(mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 2:
        return np.stack([mask, mask, mask], axis=-1)
    return mask


def create_overlay(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    color: tuple[int, int, int] = (24, 216, 255),
    alpha: float = 0.5,
) -> np.ndarray:
    mask = (binary_mask > 0).astype(np.uint8)
    overlay = image_rgb.copy().astype(np.float32)
    color_array = np.array(color, dtype=np.float32)

    overlay[mask == 1] = (1.0 - alpha) * overlay[mask == 1] + alpha * color_array
    overlay = overlay.clip(0, 255).astype(np.uint8)

    contours, _ = cv2.findContours((mask * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_canvas = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    cv2.drawContours(contour_canvas, contours, -1, color=(0, 186, 255), thickness=1)
    return cv2.cvtColor(contour_canvas, cv2.COLOR_BGR2RGB)


def save_prediction_panel(
    output_path: Path | str,
    original_rgb: np.ndarray,
    binary_mask: np.ndarray,
    overlay_rgb: np.ndarray,
    summary: dict[str, str],
) -> Path:
    path = Path(output_path)
    ensure_dir(path.parent)

    figure = plt.figure(figsize=(15, 8), facecolor="#07131d")
    grid = figure.add_gridspec(2, 3, height_ratios=[0.32, 1.0], hspace=0.18, wspace=0.06)

    top_axis = figure.add_subplot(grid[0, :])
    top_axis.set_facecolor("#0d1f2d")
    top_axis.axis("off")
    top_axis.text(
        0.02,
        0.78,
        "Automated Pixel-Level Detection of Structural Faults",
        color="#f3f8ff",
        fontsize=20,
        fontweight="bold",
    )
    top_axis.text(
        0.02,
        0.48,
        "ResU-Net inference output",
        color="#66d9ff",
        fontsize=11,
        fontweight="bold",
    )

    card_positions = [0.02, 0.23, 0.44, 0.65, 0.82]
    card_widths = [0.17, 0.17, 0.17, 0.15, 0.15]
    for (label, value), x_pos, width in zip(summary.items(), card_positions, card_widths):
        top_axis.add_patch(
            plt.Rectangle(
                (x_pos, 0.02),
                width,
                0.34,
                transform=top_axis.transAxes,
                facecolor="#0f2536",
                edgecolor="#1f4d66",
                linewidth=1.1,
            )
        )
        top_axis.text(x_pos + 0.02, 0.26, label.upper(), transform=top_axis.transAxes, color="#6da9c7", fontsize=9)
        top_axis.text(
            x_pos + 0.02,
            0.1,
            value,
            transform=top_axis.transAxes,
            color="#f4fbff",
            fontsize=14,
            fontweight="bold",
        )

    panels = [
        ("Original image", original_rgb),
        ("Predicted crack mask", mask_to_display(binary_mask)),
        ("Highlighted crack regions", overlay_rgb),
    ]

    for index, (title, image) in enumerate(panels):
        axis = figure.add_subplot(grid[1, index])
        axis.set_facecolor("#091621")
        axis.imshow(image, cmap="gray" if image.ndim == 2 else None)
        axis.set_title(title, color="#e7f5ff", fontsize=14, fontweight="bold", pad=12)
        axis.axis("off")

    figure.savefig(path, dpi=180, facecolor=figure.get_facecolor(), bbox_inches="tight")
    plt.close(figure)
    return path
