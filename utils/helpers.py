from __future__ import annotations

import base64
import csv
import io
import json
import random
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image

try:
    import torch
except Exception:  # pragma: no cover - optional dependency for archived PyTorch utilities
    torch = None


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def ensure_dir(path: Path | str) -> Path:
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def ensure_directory(path: Path | str) -> Path:
    return ensure_dir(path)


def ensure_dirs(paths: Iterable[Path | str]) -> None:
    for path in paths:
        ensure_dir(path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is None:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch is None:
        raise RuntimeError("PyTorch is not installed. Device helpers are only available for the archived PyTorch utilities.")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def format_device_name(device: torch.device) -> str:
    if torch is None:
        return "CPU"

    if device.type == "cuda":
        return f"CUDA ({torch.cuda.get_device_name(0)})"
    return "CPU"


def list_image_files(directory: Path | str, extensions: Iterable[str] = IMAGE_EXTENSIONS) -> list[Path]:
    image_dir = Path(directory)
    if not image_dir.exists():
        return []

    allowed = {extension.lower() for extension in extensions}
    files = [path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in allowed]
    return sorted(files)


def find_corresponding_mask(image_path: Path, masks_dir: Path, extensions: Iterable[str] = IMAGE_EXTENSIONS) -> Path | None:
    allowed = {extension.lower() for extension in extensions}
    for extension in allowed:
        candidate = masks_dir / f"{image_path.stem}{extension}"
        if candidate.exists():
            return candidate
    return None


def is_negative_sample(image_path: Path, negative_keywords: Iterable[str]) -> bool:
    haystack = f"{image_path.parent.name} {image_path.stem}".lower()
    return any(keyword.lower() in haystack for keyword in negative_keywords)


def load_rgb_image(image_path: Path | str) -> np.ndarray:
    path = Path(image_path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Unable to read image file: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_grayscale_mask(mask_path: Path | str) -> np.ndarray:
    path = Path(mask_path)
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Unable to read mask file: {path}")
    return mask


def save_json(data: dict, output_path: Path | str) -> None:
    path = Path(output_path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def load_json(input_path: Path | str) -> dict:
    path = Path(input_path)
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def pil_to_data_uri(image: Image.Image, format_name: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=format_name)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    mime_type = f"image/{format_name.lower()}"
    return f"data:{mime_type};base64,{encoded}"


def save_rows_to_csv(rows: list[dict], output_path: Path | str) -> None:
    path = Path(output_path)
    ensure_dir(path.parent)
    if not rows:
        return

    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(
    checkpoint_path: Path | str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_score: float,
    config: dict,
) -> None:
    if torch is None:
        raise RuntimeError("PyTorch is not installed. Checkpoint helpers are only available for the archived PyTorch utilities.")

    path = Path(checkpoint_path)
    ensure_dir(path.parent)
    torch.save(
        {
            "epoch": epoch,
            "best_score": best_score,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
        },
        path,
    )


def load_checkpoint(
    checkpoint_path: Path | str,
    model: torch.nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    if torch is None:
        raise RuntimeError("PyTorch is not installed. Checkpoint helpers are only available for the archived PyTorch utilities.")

    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint
