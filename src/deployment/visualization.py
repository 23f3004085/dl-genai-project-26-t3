import numpy as np

from deployment.config import CLASS_COLORS, CLASS_NAMES


def individual_class_masks(masks: np.ndarray) -> list[np.ndarray]:
    if masks.ndim != 3 or masks.shape[0] != len(CLASS_NAMES):
        raise ValueError("Expected one 2D binary mask for each defect class.")
    return [np.where(mask > 0, 255, 0).astype(np.uint8) for mask in masks]


def combined_mask(masks: np.ndarray) -> np.ndarray:
    if masks.ndim != 3 or masks.shape[0] != len(CLASS_NAMES):
        raise ValueError("Expected one 2D binary mask for each defect class.")
    active = masks.astype(bool)
    colors = np.asarray(CLASS_COLORS[1:], dtype=np.float32)
    color_sum = np.einsum("khw,kc->hwc", active, colors)
    active_count = active.sum(axis=0)
    combined = np.zeros((*masks.shape[1:], 3), dtype=np.uint8)
    np.divide(
        color_sum,
        active_count[..., None],
        out=combined,
        where=active_count[..., None] > 0,
        casting="unsafe",
    )
    return combined


def overlay_image(grayscale_image: np.ndarray, masks: np.ndarray) -> np.ndarray:
    palette_mask = combined_mask(masks)
    rgb_image = np.repeat(grayscale_image[..., None], 3, axis=2)
    class_map = masks.any(axis=0)
    overlay = (0.5 * rgb_image + 0.5 * palette_mask).astype(np.uint8)
    return np.where(class_map[..., None], overlay, rgb_image)

