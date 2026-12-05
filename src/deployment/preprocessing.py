from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from deployment.config import (
    ALLOWED_IMAGE_FORMATS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MAX_UPLOAD_BYTES,
)


class ImageInputError(ValueError):
    """Raised when an uploaded image cannot be used by the trained model."""


def load_grayscale_image(source: Any) -> np.ndarray:
    if not isinstance(source, (str, Path)):
        raise ImageInputError("Upload an image file in PNG, JPG, or JPEG format.")

    path = Path(source)
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ImageInputError("Only PNG, JPG, and JPEG images are supported.")

    try:
        file_size = path.stat().st_size
        if file_size <= 0 or file_size > MAX_UPLOAD_BYTES:
            raise ImageInputError("Image files must be between 1 byte and 15 MB.")
        image_bytes = path.read_bytes()
    except OSError as error:
        raise ImageInputError("The uploaded image could not be read.") from error

    try:
        with Image.open(path) as image:
            if image.format not in ALLOWED_IMAGE_FORMATS:
                raise ImageInputError("Only PNG, JPG, and JPEG images are supported.")
            if image.size != (IMAGE_WIDTH, IMAGE_HEIGHT):
                raise ImageInputError(
                    f"Model3 requires native-size {IMAGE_WIDTH} x {IMAGE_HEIGHT} images; "
                    f"received {image.width} x {image.height}. Images are not resized."
                )
            image.verify()
    except ImageInputError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ImageInputError("The uploaded file is not a valid image.") from error

    gray = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_GRAYSCALE,
    )
    if gray is None or gray.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ImageInputError("The image could not be decoded at the required dimensions.")
    return np.ascontiguousarray(gray)


def normalize_image(image: np.ndarray) -> np.ndarray:
    if image.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError(
            f"Expected a {IMAGE_HEIGHT} x {IMAGE_WIDTH} grayscale image, got {image.shape}."
        )
    values = image.astype(np.float32) / 255.0
    return ((values - values.mean()) / max(float(values.std()), 0.05)).astype(np.float32)

