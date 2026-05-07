from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from config import ProjectConfig, get_config
from models.resunet import ResUNet
from utils.dataset import create_dataloader
from utils.helpers import format_device_name, get_device, load_checkpoint, save_rows_to_csv
from utils.losses import BCEDiceLoss
from utils.metrics import MetricAccumulator


def parse_args() -> argparse.Namespace:
    config = get_config()
    parser = argparse.ArgumentParser(description="Evaluate the trained ResU-Net model.")
    parser.add_argument("--dataset-root", type=str, default=str(config.dataset_root))
    parser.add_argument("--output-root", type=str, default=str(config.output_root))
    parser.add_argument("--checkpoint", type=str, default=str(config.checkpoint_path))
    parser.add_argument("--image-size", type=int, default=config.image_size, choices=[256, 512])
    parser.add_argument("--batch-size", type=int, default=config.batch_size)
    parser.add_argument("--threshold", type=float, default=config.threshold)
    parser.add_argument("--num-workers", type=int, default=config.num_workers)
    parser.add_argument("--split", type=str, default="all", choices=["val", "test", "all"])
    return parser.parse_args()


def apply_overrides(config: ProjectConfig, args: argparse.Namespace) -> ProjectConfig:
    config.dataset_root = Path(args.dataset_root)
    config.output_root = Path(args.output_root)
    config.image_size = args.image_size
    config.batch_size = args.batch_size
    config.threshold = args.threshold
    config.num_workers = args.num_workers
    config.refresh_paths()
    return config


def evaluate_split(
    model: ResUNet,
    loader: torch.utils.data.DataLoader,
    criterion: BCEDiceLoss,
    device: torch.device,
    threshold: float,
    split_name: str,
) -> dict[str, float | str]:
    model.eval()
    metric_accumulator = MetricAccumulator(threshold=threshold)
    running_loss = 0.0

    with torch.no_grad():
        progress_bar = tqdm(loader, desc=f"Evaluating {split_name}", leave=False)
        for batch in progress_bar:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            predictions = model(images)
            loss = criterion(predictions, masks)
            running_loss += loss.item() * images.size(0)
            metric_accumulator.update(predictions, masks)
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    metrics = metric_accumulator.compute()
    metrics["split"] = split_name
    metrics["loss"] = running_loss / len(loader.dataset)
    return metrics


def main() -> None:
    args = parse_args()
    config = apply_overrides(get_config(), args)
    device = get_device()

    model = ResUNet(
        in_channels=config.in_channels,
        out_channels=config.out_channels,
        encoder_channels=config.encoder_channels,
    ).to(device)
    load_checkpoint(args.checkpoint, model, device)
    criterion = BCEDiceLoss()

    print(f"Using device: {format_device_name(device)}")
    print(f"Loaded checkpoint: {args.checkpoint}")

    requested_splits = ["val", "test"] if args.split == "all" else [args.split]
    rows: list[dict[str, float | str]] = []

    for split_name in requested_splits:
        image_dir = config.dataset_root / split_name / "images"
        if not image_dir.exists():
            print(f"Skipping split '{split_name}' because {image_dir} does not exist.")
            continue

        loader = create_dataloader(config, split=split_name, is_train=False)
        metrics = evaluate_split(model, loader, criterion, device, config.threshold, split_name)
        rows.append(metrics)
        print(
            f"{split_name.upper()} | loss={metrics['loss']:.4f} | iou={metrics['iou']:.4f} | "
            f"dice={metrics['dice']:.4f} | precision={metrics['precision']:.4f} | "
            f"recall={metrics['recall']:.4f} | f1={metrics['f1_score']:.4f} | accuracy={metrics['accuracy']:.4f}"
        )

    save_rows_to_csv(rows, config.evaluation_csv_path)
    print(f"Saved evaluation results to {config.evaluation_csv_path}")


if __name__ == "__main__":
    main()
