import logging
from contextlib import nullcontext
from threading import Lock
from time import perf_counter
from typing import Any, Mapping

import numpy as np
import torch

from deployment.config import (
    CLASS_NAMES,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    should_use_cuda_autocast,
)
from deployment.model_loader import load_model
from deployment.postprocessing import postprocess
from deployment.preprocessing import load_grayscale_image, normalize_image
from deployment.visualization import combined_mask, individual_class_masks, overlay_image


logger = logging.getLogger(__name__)
_INFERENCE_LOCK = Lock()


class InferenceError(RuntimeError):
    """Raised when Model3 cannot produce valid predictions."""


class Model3Predictor:
    def __init__(
        self,
        params: Mapping[str, object],
        model: torch.nn.Module | None = None,
        device: torch.device | None = None,
    ) -> None:
        if model is None or device is None:
            loaded_model, loaded_device = load_model()
            model = loaded_model
            device = loaded_device
        self.model = model
        self.device = device
        self.params = params

    def predict(self, image_path: Any) -> dict[str, Any]:
        started = perf_counter()
        grayscale = load_grayscale_image(image_path)
        normalized = normalize_image(grayscale)
        model_dtype = next(self.model.parameters()).dtype
        image_tensor = torch.from_numpy(normalized[None, None]).to(
            self.device,
            dtype=model_dtype,
            memory_format=torch.channels_last,
        )

        try:
            with _INFERENCE_LOCK, torch.inference_mode():
                probabilities = self._predict_probabilities(image_tensor)
                masks = postprocess(probabilities, self.params)
        except torch.cuda.OutOfMemoryError as error:
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            logger.exception("CUDA ran out of memory while running Model3.")
            raise InferenceError(
                "The inspection could not finish because the GPU ran out of memory."
            ) from error
        except InferenceError:
            raise
        except Exception as error:
            logger.exception("Model3 inference failed.")
            raise InferenceError("The inspection failed. Please try another image.") from error

        elapsed_ms = (perf_counter() - started) * 1000
        class_masks = individual_class_masks(masks)

        pixel_total = IMAGE_HEIGHT * IMAGE_WIDTH
        summary = {
            "model": "Model3",
            "input_size": [IMAGE_HEIGHT, IMAGE_WIDTH],
            "inference_time_ms": round(elapsed_ms, 2),
            "detection_status": (
                "Defects detected" if masks.any() else "No defects detected above configured thresholds"
            ),
            "classes": [
                {
                    "class": class_name,
                    "pixels": int(masks[index].sum()),
                    "area_percentage": round(
                        float(masks[index].sum()) * 100.0 / pixel_total,
                        6,
                    ),
                    "detected": bool(masks[index].any()),
                    "probability_threshold": float(self.params[class_name]["tau"]),
                }
                for index, class_name in enumerate(CLASS_NAMES)
            ],
        }
        return {
            "grayscale": grayscale,
            "original_rgb": np.repeat(grayscale[..., None], 3, axis=2),
            "combined_mask": combined_mask(masks),
            "overlay": overlay_image(grayscale, masks),
            "class_masks": class_masks,
            "summary": summary,
        }

    def _predict_probabilities(self, image_tensor: torch.Tensor) -> np.ndarray:
        total: torch.Tensor | None = None
        autocast_enabled = should_use_cuda_autocast(self.device.type == "cuda")
        for flip_dims in (None, (3,), (2,)):
            model_input = image_tensor if flip_dims is None else torch.flip(image_tensor, flip_dims)
            autocast = (
                torch.autocast(device_type="cuda")
                if autocast_enabled
                else nullcontext()
            )
            with autocast:
                logits = self.model(model_input).float()
            if logits.shape != (1, 5, IMAGE_HEIGHT, IMAGE_WIDTH):
                raise InferenceError(
                    "Model3 returned an unexpected output shape; expected [1, 5, 128, 800]."
                )
            class_probabilities = logits.softmax(dim=1)[:, 1:]
            if flip_dims is not None:
                class_probabilities = torch.flip(class_probabilities, flip_dims)
            total = class_probabilities if total is None else total + class_probabilities

        if total is None:
            raise InferenceError("Model3 did not produce prediction probabilities.")
        probabilities = (total / 3.0)[0].cpu().numpy()
        if not np.isfinite(probabilities).all():
            raise InferenceError("Model3 produced non-finite probability values.")
        return probabilities

