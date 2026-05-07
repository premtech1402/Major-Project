from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.helpers import load_json, save_json

try:
    import tensorflow as tf
except Exception as exc:  # pragma: no cover - depends on local environment
    tf = None
    TENSORFLOW_IMPORT_ERROR = exc
else:
    TENSORFLOW_IMPORT_ERROR = None

try:
    from model.resunet_builder import build_resunet, save_resunet_skeleton
except Exception as exc:  # pragma: no cover - depends on local environment
    build_resunet = None
    save_resunet_skeleton = None
    MODEL_BUILDER_IMPORT_ERROR = exc
else:
    MODEL_BUILDER_IMPORT_ERROR = None


DEFAULT_MODEL_PATH = PROJECT_ROOT / "model" / "resunet.h5"
DEFAULT_META_PATH = PROJECT_ROOT / "model" / "resunet.meta.json"


@dataclass
class ModelBundle:
    model: object | None
    model_path: Path
    metadata_path: Path
    backend: str
    status: str
    ready_for_inference: bool
    message: str
    metadata: dict


def _read_metadata(model_path: Path, metadata_path: Path) -> dict:
    metadata = load_json(metadata_path)

    if not metadata:
        return {}

    if metadata.get("status") == "skeleton" and model_path.exists() and metadata_path.exists():
        if model_path.stat().st_mtime > metadata_path.stat().st_mtime:
            return {"status": "trained", "source": "external weights"}

    return metadata


def _default_bundle(
    model_path: Path,
    metadata_path: Path,
    message: str,
    status: str = "unavailable",
    metadata: dict | None = None,
) -> ModelBundle:
    return ModelBundle(
        model=None,
        model_path=model_path,
        metadata_path=metadata_path,
        backend="heuristic",
        status=status,
        ready_for_inference=False,
        message=message,
        metadata=metadata or {},
    )


def _resolve_status(metadata: dict, model_exists: bool) -> tuple[str, bool]:
    if not model_exists:
        return "missing", False

    status = metadata.get("status", "trained")
    return status, status not in {"skeleton", "missing", "unavailable"}


def get_model_bundle(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_META_PATH,
    auto_build: bool = True,
) -> ModelBundle:
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)

    if tf is None:
        return _default_bundle(
            model_path=model_path,
            metadata_path=metadata_path,
            message=f"TensorFlow is unavailable. Falling back to heuristic inference: {TENSORFLOW_IMPORT_ERROR}",
            status="tensorflow-missing",
        )

    if not model_path.exists():
        if auto_build and save_resunet_skeleton is not None:
            try:
                save_resunet_skeleton(save_path=model_path, metadata_path=metadata_path)
            except Exception as exc:
                return _default_bundle(
                    model_path=model_path,
                    metadata_path=metadata_path,
                    message=f"Could not auto-generate a ResU-Net artifact. Falling back to heuristic inference: {exc}",
                    status="build-failed",
                )
        else:
            return _default_bundle(
                model_path=model_path,
                metadata_path=metadata_path,
                message="Model file is missing. Falling back to heuristic inference.",
                status="missing",
            )

    metadata = _read_metadata(model_path, metadata_path)
    status, ready_for_inference = _resolve_status(metadata, model_exists=model_path.exists())

    try:
        custom_objects = {}
        if build_resunet is not None:
            from model.resunet_builder import bce_dice_loss, dice_coefficient

            custom_objects = {
                "dice_coefficient": dice_coefficient,
                "bce_dice_loss": bce_dice_loss,
            }

        model = tf.keras.models.load_model(
            model_path,
            custom_objects=custom_objects,
            compile=False,
        )
    except Exception as exc:
        return _default_bundle(
            model_path=model_path,
            metadata_path=metadata_path,
            message=f"Could not load model weights. Falling back to heuristic inference: {exc}",
            status="load-failed",
            metadata=metadata,
        )

    if not metadata:
        metadata = {"status": "trained", "source": "local weights"}
        save_json(metadata_path, metadata)
        status = "trained"
        ready_for_inference = True

    return ModelBundle(
        model=model,
        model_path=model_path,
        metadata_path=metadata_path,
        backend="resunet" if ready_for_inference else "resunet-skeleton",
        status=status,
        ready_for_inference=ready_for_inference,
        message=f"Loaded model from {model_path.name} with status '{status}'.",
        metadata=metadata,
    )
