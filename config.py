from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"


@dataclass
class ProjectConfig:
    project_root: Path = PROJECT_ROOT
    dataset_root: Path = DATASET_ROOT
    output_root: Path = OUTPUT_ROOT

    image_size: int = 256
    batch_size: int = 8
    epochs: int = 40
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    threshold: float = 0.5
    seed: int = 42
    num_workers: int = 0

    scheduler_factor: float = 0.5
    scheduler_patience: int = 3
    early_stopping_patience: int = 8
    min_delta: float = 1e-4

    in_channels: int = 3
    out_channels: int = 1
    encoder_channels: tuple[int, ...] = (32, 64, 128, 256, 512)
    checkpoint_name: str = "best_resunet.pth"

    supported_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png")
    negative_keywords: tuple[str, ...] = field(
        default_factory=lambda: ("negative", "neg", "background", "no_crack", "noncrack")
    )

    train_images_dir: Path = field(init=False)
    train_masks_dir: Path = field(init=False)
    val_images_dir: Path = field(init=False)
    val_masks_dir: Path = field(init=False)
    test_images_dir: Path = field(init=False)
    test_masks_dir: Path = field(init=False)

    checkpoints_dir: Path = field(init=False)
    masks_output_dir: Path = field(init=False)
    overlays_output_dir: Path = field(init=False)
    reports_output_dir: Path = field(init=False)
    checkpoint_path: Path = field(init=False)
    history_csv_path: Path = field(init=False)
    history_json_path: Path = field(init=False)
    evaluation_csv_path: Path = field(init=False)
    prediction_csv_path: Path = field(init=False)
    prediction_panels_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.refresh_paths()

    def refresh_paths(self) -> None:
        self.project_root = Path(self.project_root)
        self.dataset_root = Path(self.dataset_root)
        self.output_root = Path(self.output_root)

        self.train_images_dir = self.dataset_root / "train" / "images"
        self.train_masks_dir = self.dataset_root / "train" / "masks"
        self.val_images_dir = self.dataset_root / "val" / "images"
        self.val_masks_dir = self.dataset_root / "val" / "masks"
        self.test_images_dir = self.dataset_root / "test" / "images"
        self.test_masks_dir = self.dataset_root / "test" / "masks"

        self.checkpoints_dir = self.output_root / "checkpoints"
        self.masks_output_dir = self.output_root / "masks"
        self.overlays_output_dir = self.output_root / "overlays"
        self.reports_output_dir = self.output_root / "reports"
        self.prediction_panels_dir = self.reports_output_dir / "panels"

        self.checkpoint_path = self.checkpoints_dir / self.checkpoint_name
        self.history_csv_path = self.reports_output_dir / "training_history.csv"
        self.history_json_path = self.reports_output_dir / "training_history.json"
        self.evaluation_csv_path = self.reports_output_dir / "evaluation_metrics.csv"
        self.prediction_csv_path = self.reports_output_dir / "prediction_report.csv"

    def to_dict(self) -> dict[str, Any]:
        serializable: dict[str, Any] = {}
        for key, value in self.__dict__.items():
            if isinstance(value, Path):
                serializable[key] = str(value)
            elif isinstance(value, tuple):
                serializable[key] = list(value)
            else:
                serializable[key] = value
        return serializable


def get_config() -> ProjectConfig:
    return ProjectConfig()
