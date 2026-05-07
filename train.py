from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from config import ProjectConfig, get_config
from models.resunet import ResUNet, count_trainable_parameters
from utils.dataset import create_dataloader
from utils.helpers import ensure_dirs, format_device_name, get_device, save_checkpoint, save_json, save_rows_to_csv, set_seed
from utils.losses import BCEDiceLoss
from utils.metrics import MetricAccumulator


def parse_args() -> argparse.Namespace:
    config = get_config()
    parser = argparse.ArgumentParser(description="Train the ResU-Net crack segmentation model.")
    parser.add_argument("--dataset-root", type=str, default=str(config.dataset_root))
    parser.add_argument("--output-root", type=str, default=str(config.output_root))
    parser.add_argument("--image-size", type=int, default=config.image_size, choices=[256, 512])
    parser.add_argument("--batch-size", type=int, default=config.batch_size)
    parser.add_argument("--epochs", type=int, default=config.epochs)
    parser.add_argument("--learning-rate", type=float, default=config.learning_rate)
    parser.add_argument("--threshold", type=float, default=config.threshold)
    parser.add_argument("--num-workers", type=int, default=config.num_workers)
    parser.add_argument("--seed", type=int, default=config.seed)
    return parser.parse_args()


def apply_overrides(config: ProjectConfig, args: argparse.Namespace) -> ProjectConfig:
    config.dataset_root = Path(args.dataset_root)
    config.output_root = Path(args.output_root)
    config.image_size = args.image_size
    config.batch_size = args.batch_size
    config.epochs = args.epochs
    config.learning_rate = args.learning_rate
    config.threshold = args.threshold
    config.num_workers = args.num_workers
    config.seed = args.seed
    config.refresh_paths()
    return config


def run_epoch(
    model: ResUNet,
    loader: torch.utils.data.DataLoader,
    criterion: BCEDiceLoss,
    device: torch.device,
    threshold: float,
    optimizer: torch.optim.Optimizer | None = None,
    description: str = "Epoch",
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)

    metric_accumulator = MetricAccumulator(threshold=threshold)
    running_loss = 0.0
    progress_bar = tqdm(loader, desc=description, leave=False)

    for batch in progress_bar:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            predictions = model(images)
            loss = criterion(predictions, masks)

            if training:
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * images.size(0)
        metric_accumulator.update(predictions.detach(), masks.detach())
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    epoch_metrics = metric_accumulator.compute()
    epoch_metrics["loss"] = running_loss / len(loader.dataset)
    return epoch_metrics


def main() -> None:
    args = parse_args()
    config = apply_overrides(get_config(), args)

    ensure_dirs(
        [
            config.checkpoints_dir,
            config.masks_output_dir,
            config.overlays_output_dir,
            config.reports_output_dir,
            config.prediction_panels_dir,
        ]
    )
    set_seed(config.seed)
    device = get_device()

    print(f"Using device: {format_device_name(device)}")
    print(f"Training images: {config.train_images_dir}")
    print(f"Validation images: {config.val_images_dir}")

    train_loader = create_dataloader(config, split="train", is_train=True)
    val_loader = create_dataloader(config, split="val", is_train=False)

    model = ResUNet(
        in_channels=config.in_channels,
        out_channels=config.out_channels,
        encoder_channels=config.encoder_channels,
    ).to(device)
    print(f"Trainable parameters: {count_trainable_parameters(model):,}")

    criterion = BCEDiceLoss()
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
    )

    best_val_dice = float("-inf")
    epochs_without_improvement = 0
    history_rows: list[dict[str, float | int]] = []

    for epoch in range(1, config.epochs + 1):
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            threshold=config.threshold,
            optimizer=optimizer,
            description=f"Train {epoch}/{config.epochs}",
        )
        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            threshold=config.threshold,
            optimizer=None,
            description=f"Val   {epoch}/{config.epochs}",
        )

        scheduler.step(val_metrics["loss"])
        learning_rate = optimizer.param_groups[0]["lr"]

        epoch_row = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_metrics["loss"],
            "train_iou": train_metrics["iou"],
            "train_dice": train_metrics["dice"],
            "val_loss": val_metrics["loss"],
            "val_iou": val_metrics["iou"],
            "val_dice": val_metrics["dice"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1_score": val_metrics["f1_score"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history_rows.append(epoch_row)

        print(
            f"Epoch {epoch:02d}/{config.epochs} | "
            f"train_loss={train_metrics['loss']:.4f} | train_dice={train_metrics['dice']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | val_dice={val_metrics['dice']:.4f} | "
            f"val_iou={val_metrics['iou']:.4f} | lr={learning_rate:.6f}"
        )

        if val_metrics["dice"] > best_val_dice + config.min_delta:
            best_val_dice = val_metrics["dice"]
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_path=config.checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_score=best_val_dice,
                config=config.to_dict(),
            )
            print(f"Saved new best checkpoint to {config.checkpoint_path}")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.early_stopping_patience:
            print("Early stopping triggered.")
            break

    save_rows_to_csv(history_rows, config.history_csv_path)
    save_json({"history": history_rows, "best_val_dice": best_val_dice}, config.history_json_path)

    print(f"Training history saved to {config.history_csv_path}")
    print(f"Best checkpoint saved to {config.checkpoint_path}")


if __name__ == "__main__":
    main()
