from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

from config import ProjectConfig
from utils.helpers import find_corresponding_mask, is_negative_sample, list_image_files, load_grayscale_mask, load_rgb_image


@dataclass
class SegmentationSample:
    image_path: Path
    mask_path: Path | None
    is_negative: bool


def build_transforms(image_size: int, is_train: bool) -> A.Compose:
    if is_train:
        return A.Compose(
            [
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.2),
                A.RandomRotate90(p=0.3),
                A.Affine(
                    translate_percent={"x": (-0.03, 0.03), "y": (-0.03, 0.03)},
                    scale=(0.92, 1.08),
                    rotate=(-15, 15),
                    border_mode=cv2.BORDER_REFLECT_101,
                    p=0.4,
                ),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )

    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


def collect_split_samples(config: ProjectConfig, split: str) -> list[SegmentationSample]:
    split = split.lower()
    image_dir = config.dataset_root / split / "images"
    masks_dir = config.dataset_root / split / "masks"

    image_files = list_image_files(image_dir, config.supported_extensions)
    if not image_files:
        raise FileNotFoundError(
            f"No images found for split '{split}'. Expected files under: {image_dir}"
        )

    samples: list[SegmentationSample] = []
    for image_path in image_files:
        mask_path = find_corresponding_mask(image_path, masks_dir, config.supported_extensions)
        negative = is_negative_sample(image_path, config.negative_keywords)

        if mask_path is None and not negative:
            raise FileNotFoundError(
                "Missing mask for a non-negative sample. "
                f"Image: {image_path}. Place a matching mask in {masks_dir}."
            )

        samples.append(SegmentationSample(image_path=image_path, mask_path=mask_path, is_negative=negative))

    return samples


class CrackSegmentationDataset(Dataset):
    def __init__(self, samples: list[SegmentationSample], image_size: int, is_train: bool = False) -> None:
        self.samples = samples
        self.transforms = build_transforms(image_size=image_size, is_train=is_train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | bool]:
        sample = self.samples[index]
        image = load_rgb_image(sample.image_path)

        if sample.mask_path is not None:
            mask = load_grayscale_mask(sample.mask_path)
        else:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)

        augmented = self.transforms(image=image, mask=mask)
        image_tensor = augmented["image"].float()
        mask_tensor = augmented["mask"]

        if mask_tensor.ndim == 2:
            mask_tensor = mask_tensor.unsqueeze(0)
        elif mask_tensor.ndim == 3:
            mask_tensor = mask_tensor[:1]

        mask_tensor = (mask_tensor.float() / 255.0).clamp(0.0, 1.0)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_path": str(sample.image_path),
            "mask_path": str(sample.mask_path) if sample.mask_path else "",
            "is_negative": sample.is_negative,
        }


def create_dataloader(config: ProjectConfig, split: str, is_train: bool) -> DataLoader:
    samples = collect_split_samples(config, split)
    dataset = CrackSegmentationDataset(samples=samples, image_size=config.image_size, is_train=is_train)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=is_train,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
