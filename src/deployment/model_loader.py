import json
import logging
from pathlib import Path
from threading import Lock
from typing import Any

import torch
import segmentation_models_pytorch as smp
from huggingface_hub import hf_hub_download

from deployment.config import HubSettings, MODEL_DIR, model_device_name


logger = logging.getLogger(__name__)
_MODEL_LOCK = Lock()
_CACHED_MODEL: torch.nn.Module | None = None
_CACHED_DEVICE: torch.device | None = None


class ModelLoadError(RuntimeError):
    """Raised when Model3 cannot be reconstructed or loaded."""


def _model_device() -> torch.device:
    return torch.device(model_device_name(torch.cuda.is_available()))


def _validate_model_config(config: dict[str, Any]) -> None:
    required = {
        "architecture": "smp.FPN",
        "encoder": "efficientnet-b3",
        "resolution": "128x800",
        "head": "5 output classes",
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ModelLoadError(
                f"Model config mismatch for {key!r}: expected {expected!r}, "
                f"received {config.get(key)!r}."
            )


def _resolve_model_files(settings: HubSettings) -> tuple[Path, Path]:
    if settings.repo_id:
        try:
            checkpoint_path = hf_hub_download(
                repo_id=settings.repo_id,
                filename=settings.checkpoint_filename,
                token=settings.token,
                repo_type="model",
            )
            config_path = hf_hub_download(
                repo_id=settings.repo_id,
                filename=settings.config_filename,
                token=settings.token,
                repo_type="model",
            )
        except Exception as error:
            logger.exception("Failed to download the Model3 files from Hugging Face Hub.")
            raise ModelLoadError(
                "Could not download Model3. Check HF_MODEL_REPO, repository access, "
                "filenames, and Space Secrets."
            ) from error
        return Path(checkpoint_path), Path(config_path)

    checkpoint_path = MODEL_DIR / settings.checkpoint_filename
    config_path = MODEL_DIR / settings.config_filename
    if not checkpoint_path.is_file() or not config_path.is_file():
        raise ModelLoadError(
            "HF_MODEL_REPO is not configured and no local models/best.pt plus "
            "models/config.json files were found."
        )
    return checkpoint_path, config_path


def load_model(settings: HubSettings | None = None) -> tuple[torch.nn.Module, torch.device]:
    global _CACHED_MODEL, _CACHED_DEVICE
    settings = settings or HubSettings.from_environment()
    with _MODEL_LOCK:
        if _CACHED_MODEL is not None and _CACHED_DEVICE is not None:
            return _CACHED_MODEL, _CACHED_DEVICE

        checkpoint_path, config_path = _resolve_model_files(settings)
        try:
            with config_path.open(encoding="utf-8") as file:
                model_config = json.load(file)
            if not isinstance(model_config, dict):
                raise ModelLoadError("Model config must contain a JSON object.")
            _validate_model_config(model_config)
            device = _model_device()
            model = smp.FPN(
                encoder_name="efficientnet-b3",
                encoder_weights=None,
                in_channels=1,
                classes=5,
                activation=None,
            )
            checkpoint = torch.load(
                checkpoint_path,
                map_location=device,
                weights_only=True,
            )
            if not isinstance(checkpoint, dict):
                raise ModelLoadError("Checkpoint does not contain a state dictionary.")
            model.load_state_dict(checkpoint, strict=True)
            model = model.to(device).to(memory_format=torch.channels_last).eval()
        except ModelLoadError:
            raise
        except Exception as error:
            logger.exception("Failed to reconstruct or load the Model3 checkpoint.")
            raise ModelLoadError(
                "Model3 could not be loaded. Verify that the checkpoint and config "
                "belong to the Model3 FPN EfficientNet-B3 run."
            ) from error

        _CACHED_MODEL = model
        _CACHED_DEVICE = device
        logger.info("Loaded Model3 from %s on %s.", checkpoint_path, device)
        return model, device


def clear_model_cache() -> None:
    global _CACHED_MODEL, _CACHED_DEVICE
    with _MODEL_LOCK:
        _CACHED_MODEL = None
        _CACHED_DEVICE = None

