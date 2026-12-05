from collections.abc import Mapping

import cv2
import numpy as np

from deployment.config import CLASS_NAMES, IMAGE_HEIGHT, IMAGE_WIDTH


def validate_postprocessing_params(params: Mapping[str, object]) -> None:
    if set(params) != set(CLASS_NAMES):
        raise ValueError(
            "Post-processing settings must define each Model3 defect class exactly once."
        )
    for class_name in CLASS_NAMES:
        setting = params[class_name]
        if not isinstance(setting, Mapping):
            raise ValueError(f"Invalid post-processing settings for {class_name}.")
        if set(setting) != {"gate", "tau", "min_comp", "min_total"}:
            raise ValueError(f"Incomplete post-processing settings for {class_name}.")
        if not isinstance(setting["gate"], bool):
            raise ValueError(f"The argmax gate setting for {class_name} must be boolean.")
        tau = setting["tau"]
        if not isinstance(tau, (int, float)) or not 0 <= tau <= 1:
            raise ValueError(f"The probability threshold for {class_name} must be in [0, 1].")
        for key in ("min_comp", "min_total"):
            value = setting[key]
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{key} for {class_name} must be a non-negative integer.")


def argmax_gate(probabilities: np.ndarray) -> np.ndarray:
    if probabilities.ndim != 3 or probabilities.shape != (
        len(CLASS_NAMES),
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
    ):
        raise ValueError("Expected class probabilities shaped [4, 128, 800].")
    background = 1.0 - probabilities.sum(axis=0, keepdims=True)
    return np.concatenate((background, probabilities), axis=0).argmax(axis=0)


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0 or not mask.any():
        return mask.astype(np.uint8, copy=False)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8,
    )
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels].astype(np.uint8)


def postprocess(probabilities: np.ndarray, params: Mapping[str, object]) -> np.ndarray:
    validate_postprocessing_params(params)
    if probabilities.shape != (len(CLASS_NAMES), IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError("Probability map dimensions do not match the Model3 output.")

    argmax_map = argmax_gate(probabilities)
    masks = np.zeros((len(CLASS_NAMES), IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.uint8)
    for index, class_name in enumerate(CLASS_NAMES):
        setting = params[class_name]
        mask = probabilities[index] >= float(setting["tau"])
        if setting["gate"]:
            mask &= argmax_map == index + 1
        mask = remove_small_components(mask, int(setting["min_comp"]))
        if int(mask.sum()) >= max(int(setting["min_total"]), 1):
            masks[index] = mask
    return masks

