from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
try:
    import pillow_avif  # noqa: F401
except ImportError:  # pragma: no cover - optional runtime dependency
    pillow_avif = None

from PIL import Image, ImageOps, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.model_loader import ModelBundle
from utils.helpers import pil_to_data_uri


class CrackDetectionService:
    def __init__(
        self,
        model_bundle: ModelBundle,
        input_size: int = 256,
        threshold: float = 0.20,
    ) -> None:
        self.model_bundle = model_bundle
        self.input_size = input_size
        self.threshold = threshold

    def predict(self, image_bytes: bytes, sensitivity: str = "auto") -> dict[str, Any]:
        original_image = self._load_image(image_bytes)
        original_array = np.array(original_image)
        resized_batch = self._prepare_batch(original_image)

        heuristic_mask = self._heuristic_probability_mask(original_array)
        combined_probability = heuristic_mask
        inference_mode = "heuristic-fallback"

        if self.model_bundle.model is not None and self.model_bundle.ready_for_inference:
            try:
                prediction = self.model_bundle.model.predict(resized_batch, verbose=0)
                model_probability = prediction[0, :, :, 0]
                model_probability = cv2.resize(
                    model_probability,
                    (original_array.shape[1], original_array.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
                model_probability = np.clip(model_probability, 0.0, 1.0)
                if self._model_output_is_usable(model_probability):
                    combined_probability = np.clip(0.55 * model_probability + 0.45 * heuristic_mask, 0.0, 1.0)
                    inference_mode = "resunet-hybrid"
                else:
                    inference_mode = "heuristic-calibrated"
            except Exception:
                inference_mode = "heuristic-fallback"

        requested_sensitivity = sensitivity
        binary_mask, used_sensitivity = self._select_mask_strategy(combined_probability, requested_sensitivity)
        mask_image = Image.fromarray(binary_mask, mode="L")
        overlay_image = self._create_overlay(original_array, binary_mask)

        crack_ratio = float(binary_mask.mean() / 255.0)
        confidence = self._estimate_confidence(combined_probability, binary_mask)
        runtime_message = self._build_runtime_message(binary_mask, requested_sensitivity, used_sensitivity)

        return {
            "original_image": pil_to_data_uri(original_image),
            "predicted_mask": pil_to_data_uri(mask_image),
            "overlay_image": pil_to_data_uri(overlay_image),
            "confidence": confidence,
            "crack_ratio": crack_ratio,
            "inference_mode": inference_mode,
            "requested_sensitivity": requested_sensitivity,
            "sensitivity": used_sensitivity,
            "model_backend": self.model_bundle.backend,
            "model_status": self.model_bundle.status,
            "model_ready": self.model_bundle.ready_for_inference,
            "message": runtime_message,
            "mask_pixels": int(binary_mask.sum() // 255),
        }

    def _select_mask_strategy(self, probability_mask: np.ndarray, sensitivity: str) -> tuple[np.ndarray, str]:
        if sensitivity != "auto":
            return self._binarize_mask(probability_mask, sensitivity=sensitivity), sensitivity

        precise_mask = self._binarize_mask(probability_mask, sensitivity="precise")
        precise_confidence = self._estimate_confidence(probability_mask, precise_mask)
        if self._should_accept_precise_auto_candidate(precise_mask, precise_confidence):
            return precise_mask, "precise"

        balanced_mask = self._binarize_mask(probability_mask, sensitivity="balanced")
        balanced_confidence = self._estimate_confidence(probability_mask, balanced_mask)
        if self._should_accept_balanced_auto_candidate(balanced_mask, balanced_confidence):
            return balanced_mask, "balanced"

        faint_mask = self._binarize_mask(probability_mask, sensitivity="faint")
        faint_confidence = self._estimate_confidence(probability_mask, faint_mask)
        if self._should_accept_faint_auto_candidate(faint_mask, faint_confidence):
            return faint_mask, "faint"

        return np.zeros_like(precise_mask), "auto"

    def _model_output_is_usable(self, model_probability: np.ndarray) -> bool:
        mean_value = float(model_probability.mean())
        std_value = float(model_probability.std())
        active_ratio = float((model_probability >= 0.5).mean())

        return 0.01 <= mean_value <= 0.42 and std_value >= 0.04 and active_ratio <= 0.25

    def _load_image(self, image_bytes: bytes) -> Image.Image:
        try:
            image = Image.open(io.BytesIO(image_bytes))
            image.load()
            image = ImageOps.exif_transpose(image)
            return image.convert("RGB")
        except UnidentifiedImageError as exc:
            image_array = np.frombuffer(image_bytes, dtype=np.uint8)
            decoded = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            if decoded is None:
                raise ValueError(
                    "Unsupported or unreadable image format. Supported formats include JPG, PNG, WEBP, and AVIF."
                ) from exc

            rgb_image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
            return Image.fromarray(rgb_image)

    def _prepare_batch(self, image: Image.Image) -> np.ndarray:
        resized = image.resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)
        image_array = np.asarray(resized, dtype=np.float32) / 255.0
        return np.expand_dims(image_array, axis=0)

    def _heuristic_probability_mask(self, original_rgb: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.bilateralFilter(gray, 7, 40, 40)
        clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8)).apply(gray)
        blur = cv2.GaussianBlur(clahe, (0, 0), 1.0)

        blackhat_responses = []
        for kernel_size in (5, 7, 9):
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            blackhat_responses.append(
                cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, kernel).astype(np.float32) / 255.0
            )

        blackhat = np.max(np.stack(blackhat_responses, axis=0), axis=0)
        laplacian = np.abs(cv2.Laplacian(blur, cv2.CV_32F, ksize=3))
        laplacian = cv2.normalize(laplacian, None, 0, 1, cv2.NORM_MINMAX)
        inverted = cv2.normalize((255 - blur).astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)

        probability = 0.72 * blackhat + 0.18 * laplacian + 0.10 * inverted
        probability = cv2.GaussianBlur(probability.astype(np.float32), (0, 0), sigmaX=0.8)
        return np.clip(probability, 0.0, 1.0)

    def _binarize_mask(self, probability_mask: np.ndarray, sensitivity: str = "balanced") -> np.ndarray:
        profile = self._get_sensitivity_profile(sensitivity)
        candidates = probability_mask[probability_mask > max(0.06, float(probability_mask.mean()) * 1.4)]
        if candidates.size:
            base_threshold = float(np.percentile(candidates, 76))
        else:
            base_threshold = 0.24

        dynamic_threshold = float(
            np.clip(max(self.threshold, base_threshold * 0.9) + profile["threshold_bias"], 0.16, 0.38)
        )
        base_mask = (probability_mask >= dynamic_threshold).astype(np.uint8) * 255

        base_mask = cv2.morphologyEx(
            base_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )
        base_mask = self._clean_crack_components(base_mask)
        binary_mask = self._expand_connected_cracks(
            probability_mask,
            base_mask,
            dynamic_threshold,
            weak_scale=profile["weak_scale"],
        )
        binary_mask = self._suppress_false_positives(
            probability_mask,
            binary_mask,
            dynamic_threshold=dynamic_threshold,
            sensitivity=sensitivity,
        )
        binary_mask = cv2.dilate(
            binary_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)),
            iterations=1,
        )
        return binary_mask

    def _get_sensitivity_profile(self, sensitivity: str) -> dict[str, float]:
        profiles = {
            "precise": {"threshold_bias": 0.04, "weak_scale": 0.82},
            "balanced": {"threshold_bias": 0.01, "weak_scale": 0.74},
            "faint": {"threshold_bias": -0.02, "weak_scale": 0.66},
        }
        return profiles.get(sensitivity, profiles["balanced"])

    def _largest_component_summary(self, binary_mask: np.ndarray) -> dict[str, float] | None:
        component_count, _, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
        if component_count <= 1:
            return None

        largest_index = max(range(1, component_count), key=lambda component_index: stats[component_index, cv2.CC_STAT_AREA])
        area = int(stats[largest_index, cv2.CC_STAT_AREA])
        width = int(stats[largest_index, cv2.CC_STAT_WIDTH])
        height = int(stats[largest_index, cv2.CC_STAT_HEIGHT])
        long_side = max(width, height)
        short_side = max(1, min(width, height))

        return {
            "area": float(area),
            "width": float(width),
            "height": float(height),
            "long_side": float(long_side),
            "aspect_ratio": float(long_side / short_side),
        }

    def _should_accept_faint_auto_candidate(self, binary_mask: np.ndarray, confidence: float) -> bool:
        active_pixels = int(binary_mask.sum() // 255)
        if active_pixels < 700 or confidence < 0.82:
            return False

        summary = self._largest_component_summary(binary_mask)
        if summary is None:
            return False

        return (
            (summary["long_side"] >= 90 and summary["aspect_ratio"] >= 2.0)
            or (summary["long_side"] >= 120 and summary["area"] >= 700)
            or (
                active_pixels >= 1200
                and confidence >= 0.85
                and summary["area"] >= 450
                and summary["aspect_ratio"] >= 3.0
            )
            or (
                active_pixels >= 1800
                and confidence >= 0.86
                and summary["long_side"] >= 90
                and summary["area"] >= 900
            )
        )

    def _should_accept_precise_auto_candidate(self, binary_mask: np.ndarray, confidence: float) -> bool:
        active_pixels = int(binary_mask.sum() // 255)
        if active_pixels == 0 or confidence < 0.82:
            return False

        summary = self._largest_component_summary(binary_mask)
        if summary is None:
            return False

        return summary["long_side"] >= 22 or active_pixels >= 160

    def _should_accept_balanced_auto_candidate(self, binary_mask: np.ndarray, confidence: float) -> bool:
        active_pixels = int(binary_mask.sum() // 255)
        if active_pixels == 0 or confidence < 0.84:
            return False

        summary = self._largest_component_summary(binary_mask)
        if summary is None:
            return False

        return (
            summary["long_side"] >= 60
            or (summary["aspect_ratio"] >= 3.0 and summary["area"] >= 260)
            or active_pixels >= 700
            or (
                active_pixels <= 350
                and summary["area"] >= 160
                and summary["aspect_ratio"] >= 2.3
                and summary["long_side"] >= 28
            )
        )

    def _clean_crack_components(self, binary_mask: np.ndarray) -> np.ndarray:
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
        cleaned = np.zeros_like(binary_mask)
        for component_index in range(1, component_count):
            area = stats[component_index, cv2.CC_STAT_AREA]
            width = stats[component_index, cv2.CC_STAT_WIDTH]
            height = stats[component_index, cv2.CC_STAT_HEIGHT]
            long_side = max(width, height)
            short_side = max(1, min(width, height))
            aspect_ratio = long_side / short_side

            if area >= 6 and (area >= 20 or long_side >= 12 or aspect_ratio >= 2.2):
                cleaned[labels == component_index] = 255

        return cleaned

    def _expand_connected_cracks(
        self,
        probability_mask: np.ndarray,
        base_mask: np.ndarray,
        strong_threshold: float,
        weak_scale: float = 0.72,
    ) -> np.ndarray:
        weak_threshold = max(0.10, strong_threshold * weak_scale)
        weak_mask = (probability_mask >= weak_threshold).astype(np.uint8) * 255
        weak_mask = cv2.morphologyEx(
            weak_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )

        seed_mask = cv2.dilate(
            base_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )

        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(weak_mask, connectivity=8)
        expanded = base_mask.copy()

        for component_index in range(1, component_count):
            component_pixels = labels == component_index
            if not np.any(seed_mask[component_pixels] > 0):
                continue

            area = stats[component_index, cv2.CC_STAT_AREA]
            width = stats[component_index, cv2.CC_STAT_WIDTH]
            height = stats[component_index, cv2.CC_STAT_HEIGHT]
            long_side = max(width, height)
            short_side = max(1, min(width, height))
            aspect_ratio = long_side / short_side
            mean_probability = float(probability_mask[component_pixels].mean())

            if area <= 2500 and mean_probability >= weak_threshold + 0.01 and (long_side >= 10 or aspect_ratio >= 1.8):
                expanded[component_pixels] = 255

        return expanded

    def _suppress_false_positives(
        self,
        probability_mask: np.ndarray,
        binary_mask: np.ndarray,
        dynamic_threshold: float,
        sensitivity: str,
    ) -> np.ndarray:
        profiles = {
            "precise": {
                "min_long_side": 18,
                "min_aspect_ratio": 2.7,
                "min_area": 20,
                "peak_margin": 0.05,
                "min_coverage": 0.0012,
                "mean_scale": 0.88,
            },
            "balanced": {
                "min_long_side": 14,
                "min_aspect_ratio": 2.2,
                "min_area": 12,
                "peak_margin": 0.035,
                "min_coverage": 0.0008,
                "mean_scale": 0.875,
            },
            "faint": {
                "min_long_side": 10,
                "min_aspect_ratio": 1.7,
                "min_area": 8,
                "peak_margin": 0.02,
                "min_coverage": 0.0005,
                "mean_scale": 0.84,
            },
        }
        profile = profiles.get(sensitivity, profiles["balanced"])

        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
        kept = np.zeros_like(binary_mask)
        component_summaries: list[dict[str, float]] = []

        for component_index in range(1, component_count):
            component_pixels = labels == component_index
            area = int(stats[component_index, cv2.CC_STAT_AREA])
            width = int(stats[component_index, cv2.CC_STAT_WIDTH])
            height = int(stats[component_index, cv2.CC_STAT_HEIGHT])
            long_side = max(width, height)
            short_side = max(1, min(width, height))
            aspect_ratio = long_side / short_side
            mean_probability = float(probability_mask[component_pixels].mean())
            peak_probability = float(probability_mask[component_pixels].max())

            keep_component = (
                (long_side >= profile["min_long_side"] and aspect_ratio >= profile["min_aspect_ratio"])
                or (area >= profile["min_area"] and peak_probability >= dynamic_threshold + profile["peak_margin"])
            )
            keep_component = keep_component and mean_probability >= dynamic_threshold * profile["mean_scale"]

            if keep_component:
                kept[component_pixels] = 255
                component_summaries.append(
                    {
                        "area": float(area),
                        "long_side": float(long_side),
                        "aspect_ratio": float(aspect_ratio),
                        "mean_probability": mean_probability,
                        "peak_probability": peak_probability,
                    }
                )

        if not component_summaries:
            return kept

        active_pixels = int(kept.sum() // 255)
        coverage = active_pixels / float(kept.size)
        strongest = max(
            component_summaries,
            key=lambda item: (item["peak_probability"], item["long_side"], item["area"]),
        )
        elongated_component_present = any(
            item["aspect_ratio"] >= 2.0 and item["long_side"] >= 24 for item in component_summaries
        )

        if coverage < profile["min_coverage"] and strongest["mean_probability"] < dynamic_threshold + 0.045:
            return np.zeros_like(binary_mask)

        if sensitivity != "faint" and coverage < 0.012 and not elongated_component_present:
            return np.zeros_like(binary_mask)

        if strongest["aspect_ratio"] < 1.7 and coverage < 0.012:
            return np.zeros_like(binary_mask)

        return kept

    def _create_overlay(self, original_rgb: np.ndarray, binary_mask: np.ndarray) -> Image.Image:
        overlay = original_rgb.copy()
        crack_pixels = binary_mask > 0

        accent = np.array([41, 196, 255], dtype=np.uint8)
        overlay[crack_pixels] = (
            0.42 * overlay[crack_pixels].astype(np.float32) + 0.58 * accent.astype(np.float32)
        ).astype(np.uint8)

        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour_image = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        cv2.drawContours(contour_image, contours, -1, color=(255, 196, 41), thickness=1)
        contour_image = cv2.cvtColor(contour_image, cv2.COLOR_BGR2RGB)

        return Image.fromarray(contour_image)

    def _estimate_confidence(self, probability_mask: np.ndarray, binary_mask: np.ndarray) -> float:
        active_pixels = probability_mask[binary_mask > 0]
        if active_pixels.size == 0:
            return float(np.clip(probability_mask.mean() * 0.1, 0.02, 0.12))

        component_count, _, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
        largest_area = 0
        largest_width = 0
        largest_height = 0
        for component_index in range(1, component_count):
            area = int(stats[component_index, cv2.CC_STAT_AREA])
            if area > largest_area:
                largest_area = area
                largest_width = int(stats[component_index, cv2.CC_STAT_WIDTH])
                largest_height = int(stats[component_index, cv2.CC_STAT_HEIGHT])

        long_side = max(largest_width, largest_height)
        short_side = max(1, min(largest_width, largest_height))
        aspect_ratio = long_side / short_side
        active_count = max(1, active_pixels.size)
        largest_share = largest_area / float(active_count)
        coverage = active_count / float(binary_mask.size)
        peak_probability = float(np.percentile(active_pixels, 90))

        probability_score = float(np.clip((peak_probability - 0.16) / 0.10, 0.0, 1.0))
        structure_score = (
            0.5 * np.clip((aspect_ratio - 1.8) / 2.2, 0.0, 1.0)
            + 0.3 * np.clip((long_side - 18.0) / 80.0, 0.0, 1.0)
            + 0.2 * np.clip((largest_share - 0.35) / 0.45, 0.0, 1.0)
        )

        if 0.001 <= coverage <= 0.08:
            coverage_score = 1.0
        elif coverage < 0.001:
            coverage_score = coverage / 0.001
        else:
            coverage_score = max(0.25, 1.0 - (coverage - 0.08) / 0.18)

        evidence = float(np.clip(0.2 * probability_score + 0.5 * structure_score + 0.3 * coverage_score, 0.0, 1.0))
        if evidence >= 0.65:
            confidence = 0.85 + 0.13 * ((evidence - 0.65) / 0.35)
        else:
            confidence = 0.35 + 0.50 * evidence

        return float(np.clip(confidence, 0.02, 0.98))

    def _build_runtime_message(
        self,
        binary_mask: np.ndarray,
        requested_sensitivity: str,
        used_sensitivity: str,
    ) -> str:
        crack_pixels = int(binary_mask.sum() // 255)
        if crack_pixels == 0:
            if requested_sensitivity == "auto":
                return "No significant crack pattern detected after automatic sensitivity selection."
            return f"No significant crack pattern detected using {used_sensitivity} sensitivity."

        if requested_sensitivity == "auto":
            return f"Segmentation completed using automatic mode with {used_sensitivity} sensitivity."

        return f"Segmentation completed using {used_sensitivity} sensitivity."
