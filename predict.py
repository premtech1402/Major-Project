from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2

from config import ProjectConfig, get_config
from models.resunet import ResUNet
from utils.helpers import ensure_dirs, format_device_name, get_device, list_image_files, load_rgb_image, save_rows_to_csv
from utils.visualize import create_overlay, save_prediction_panel


@dataclass
class PredictionResult:
    source_name: str
    original_rgb: np.ndarray
    probability_mask: np.ndarray
    binary_mask: np.ndarray
    overlay_rgb: np.ndarray
    confidence: float
    crack_area_percentage: float
    mask_pixels: int
    latency_ms: float
    mode: str


def build_inference_transform(image_size: int) -> A.Compose:
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


def load_model_for_inference(
    checkpoint_path: Path | str,
    device: torch.device,
    default_config: ProjectConfig | None = None,
) -> tuple[ResUNet, dict]:
    config = default_config or get_config()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint_config = checkpoint.get("config", {})

    encoder_channels = tuple(checkpoint_config.get("encoder_channels", list(config.encoder_channels)))
    model = ResUNet(
        in_channels=int(checkpoint_config.get("in_channels", config.in_channels)),
        out_channels=int(checkpoint_config.get("out_channels", config.out_channels)),
        encoder_channels=encoder_channels,
    ).to(device)

    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    return model, checkpoint


def predict_from_array(
    model: ResUNet,
    image_rgb: np.ndarray,
    device: torch.device,
    image_size: int,
    threshold: float,
    mode_label: str,
    source_name: str = "uploaded_image",
) -> PredictionResult:
    original_height, original_width = image_rgb.shape[:2]
    transformed = build_inference_transform(image_size)(image=image_rgb)
    tensor = transformed["image"].unsqueeze(0).to(device)

    started = time.perf_counter()
    with torch.no_grad():
        probability_mask = model(tensor)[0, 0].detach().cpu().numpy()
    latency_ms = (time.perf_counter() - started) * 1000.0

    probability_mask = cv2.resize(probability_mask, (original_width, original_height), interpolation=cv2.INTER_LINEAR)
    probability_mask = np.clip(probability_mask, 0.0, 1.0)
    binary_mask = (probability_mask >= threshold).astype(np.uint8) * 255
    overlay_rgb = create_overlay(image_rgb, binary_mask)

    mask_pixels = int(binary_mask.sum() // 255)
    area_percentage = (mask_pixels / float(original_height * original_width)) * 100.0
    active_probabilities = probability_mask[binary_mask > 0]
    confidence = float(active_probabilities.mean()) if active_probabilities.size else float(probability_mask.mean())

    return PredictionResult(
        source_name=source_name,
        original_rgb=image_rgb,
        probability_mask=probability_mask,
        binary_mask=binary_mask,
        overlay_rgb=overlay_rgb,
        confidence=confidence,
        crack_area_percentage=area_percentage,
        mask_pixels=mask_pixels,
        latency_ms=latency_ms,
        mode=mode_label,
    )


def predict_image_path(
    model: ResUNet,
    image_path: Path,
    device: torch.device,
    image_size: int,
    threshold: float,
    mode_label: str,
) -> PredictionResult:
    image_rgb = load_rgb_image(image_path)
    return predict_from_array(
        model=model,
        image_rgb=image_rgb,
        device=device,
        image_size=image_size,
        threshold=threshold,
        mode_label=mode_label,
        source_name=image_path.name,
    )


def save_prediction_assets(result: PredictionResult, output_root: Path, stem: str) -> dict[str, Path]:
    masks_dir = output_root / "masks"
    overlays_dir = output_root / "overlays"
    reports_dir = output_root / "reports"
    panels_dir = reports_dir / "panels"
    ensure_dirs([masks_dir, overlays_dir, reports_dir, panels_dir])

    safe_stem = Path(stem).stem.replace(" ", "_")
    mask_path = masks_dir / f"{safe_stem}_mask.png"
    overlay_path = overlays_dir / f"{safe_stem}_overlay.png"
    panel_path = panels_dir / f"{safe_stem}_panel.png"

    cv2.imwrite(str(mask_path), result.binary_mask)
    cv2.imwrite(str(overlay_path), cv2.cvtColor(result.overlay_rgb, cv2.COLOR_RGB2BGR))

    summary = {
        "Confidence": f"{result.confidence * 100:.2f}%",
        "Crack Area": f"{result.crack_area_percentage:.2f}%",
        "Mask Pixels": f"{result.mask_pixels:,}",
        "Latency": f"{result.latency_ms:.2f} ms",
        "Mode": result.mode,
    }
    save_prediction_panel(panel_path, result.original_rgb, result.binary_mask, result.overlay_rgb, summary)

    return {
        "mask_path": mask_path,
        "overlay_path": overlay_path,
        "panel_path": panel_path,
    }


def parse_args() -> argparse.Namespace:
    config = get_config()
    parser = argparse.ArgumentParser(description="Run ResU-Net prediction on one image or a folder of images.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Path to a single image.")
    group.add_argument("--input-dir", type=str, help="Directory containing JPG/JPEG/PNG images.")

    parser.add_argument("--checkpoint", type=str, default=str(config.checkpoint_path))
    parser.add_argument("--output-root", type=str, default=str(config.output_root))
    parser.add_argument("--image-size", type=int, default=config.image_size, choices=[256, 512])
    parser.add_argument("--threshold", type=float, default=config.threshold)
    return parser.parse_args()


def collect_prediction_inputs(args: argparse.Namespace, config: ProjectConfig) -> list[Path]:
    if args.image:
        image_path = Path(args.image)
        if not image_path.exists():
            raise FileNotFoundError(f"Input image not found: {image_path}")
        return [image_path]

    image_dir = Path(args.input_dir)
    image_paths = list_image_files(image_dir, config.supported_extensions)
    if not image_paths:
        raise FileNotFoundError(f"No supported images found in directory: {image_dir}")
    return image_paths


def main() -> None:
    args = parse_args()
    config = get_config()
    config.output_root = Path(args.output_root)
    config.image_size = args.image_size
    config.threshold = args.threshold
    config.refresh_paths()

    device = get_device()
    model, checkpoint = load_model_for_inference(args.checkpoint, device, config)
    checkpoint_config = checkpoint.get("config", {})
    image_size = int(checkpoint_config.get("image_size", config.image_size))
    threshold = float(args.threshold if args.threshold is not None else checkpoint_config.get("threshold", config.threshold))
    mode_label = f"ResU-Net ({format_device_name(device)})"

    image_paths = collect_prediction_inputs(args, config)
    rows: list[dict[str, str | float | int]] = []

    for image_path in image_paths:
        result = predict_image_path(
            model=model,
            image_path=image_path,
            device=device,
            image_size=image_size,
            threshold=threshold,
            mode_label=mode_label,
        )
        saved_assets = save_prediction_assets(result, config.output_root, image_path.stem)
        rows.append(
            {
                "image_name": image_path.name,
                "confidence": round(result.confidence, 6),
                "crack_area_percentage": round(result.crack_area_percentage, 4),
                "mask_pixels": result.mask_pixels,
                "latency_ms": round(result.latency_ms, 2),
                "mode": result.mode,
                "mask_path": str(saved_assets["mask_path"]),
                "overlay_path": str(saved_assets["overlay_path"]),
                "panel_path": str(saved_assets["panel_path"]),
            }
        )

        print(
            f"{image_path.name} | confidence={result.confidence * 100:.2f}% | "
            f"crack_area={result.crack_area_percentage:.2f}% | mask_pixels={result.mask_pixels} | "
            f"latency={result.latency_ms:.2f} ms"
        )

    save_rows_to_csv(rows, config.prediction_csv_path)
    print(f"Prediction report saved to {config.prediction_csv_path}")


if __name__ == "__main__":
    main()
