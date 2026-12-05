import os
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models"
CLASS_NAMES = ("defect_a", "defect_b", "defect_c", "defect_d")
OUTPUT_CLASS_NAMES = ("background",) + CLASS_NAMES
IMAGE_HEIGHT = 128
IMAGE_WIDTH = 800
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG"}
CLASS_COLORS = (
    (0, 0, 0),
    (255, 60, 60),
    (60, 220, 60),
    (60, 120, 255),
    (255, 200, 0),
)


def is_zero_gpu() -> bool:
    return os.getenv("SPACES_ZERO_GPU", "").strip().lower() in {"1", "t", "true"}


def model_device_name(cuda_available: bool) -> str:
    if is_zero_gpu() or cuda_available:
        return "cuda"
    return "cpu"


def should_use_cuda_autocast(cuda_device: bool) -> bool:
    return cuda_device and not is_zero_gpu()


@dataclass(frozen=True)
class HubSettings:
    repo_id: str | None
    token: str | None
    checkpoint_filename: str
    config_filename: str

    @classmethod
    def from_environment(cls) -> "HubSettings":
        import os

        return cls(
            repo_id=(os.getenv("HF_MODEL_REPO") or "").strip() or None,
            token=(os.getenv("HF_TOKEN") or "").strip() or None,
            checkpoint_filename=(os.getenv("HF_MODEL_FILENAME", "best.pt") or "").strip(),
            config_filename=(os.getenv("HF_CONFIG_FILENAME", "config.json") or "").strip(),
        )

