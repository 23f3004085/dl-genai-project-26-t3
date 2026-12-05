import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from deployment.config import (
    CLASS_NAMES,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    is_zero_gpu,
    model_device_name,
    should_use_cuda_autocast,
)
from deployment.postprocessing import postprocess, validate_postprocessing_params
from deployment.preprocessing import ImageInputError, load_grayscale_image, normalize_image
from deployment.visualization import combined_mask, individual_class_masks, overlay_image


PARAMS = {
    "defect_a": {"gate": False, "tau": 0.2, "min_comp": 0, "min_total": 0},
    "defect_b": {"gate": False, "tau": 0.2, "min_comp": 0, "min_total": 0},
    "defect_c": {"gate": False, "tau": 0.2, "min_comp": 0, "min_total": 0},
    "defect_d": {"gate": False, "tau": 0.2, "min_comp": 0, "min_total": 0},
}


class PreprocessingTests(unittest.TestCase):
    def test_normalization_matches_per_image_standardization(self) -> None:
        image = np.arange(IMAGE_HEIGHT * IMAGE_WIDTH, dtype=np.uint32)
        image = (image % 256).astype(np.uint8).reshape(IMAGE_HEIGHT, IMAGE_WIDTH)
        normalized = normalize_image(image)

        expected = image.astype(np.float32) / 255.0
        expected = (expected - expected.mean()) / max(float(expected.std()), 0.05)
        np.testing.assert_allclose(normalized, expected, rtol=0, atol=1e-6)

    def test_rejects_non_native_image_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wrong-size.png"
            Image.new("L", (32, 32)).save(path)

            with self.assertRaisesRegex(ImageInputError, "does not resize|requires native-size"):
                load_grayscale_image(path)

    def test_loads_supported_native_grayscale_image(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "surface.png"
            Image.fromarray(np.full((IMAGE_HEIGHT, IMAGE_WIDTH), 37, dtype=np.uint8)).save(path)

            image = load_grayscale_image(path)

        self.assertEqual(image.shape, (IMAGE_HEIGHT, IMAGE_WIDTH))
        self.assertEqual(int(image[0, 0]), 37)


class ModelDeviceTests(unittest.TestCase):
    def test_selects_cuda_for_zero_gpu_even_without_local_cuda(self) -> None:
        for value in ("1", "t", "true"):
            with self.subTest(value=value), patch.dict(os.environ, {"SPACES_ZERO_GPU": value}):
                self.assertEqual(model_device_name(cuda_available=False), "cuda")
                self.assertTrue(is_zero_gpu())

    def test_selects_cuda_when_available_outside_zero_gpu(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(model_device_name(cuda_available=True), "cuda")
            self.assertTrue(should_use_cuda_autocast(cuda_device=True))

    def test_selects_cpu_when_cuda_is_unavailable_outside_zero_gpu(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(model_device_name(cuda_available=False), "cpu")
            self.assertFalse(should_use_cuda_autocast(cuda_device=False))

    def test_disables_cuda_autocast_for_zero_gpu(self) -> None:
        with patch.dict(os.environ, {"SPACES_ZERO_GPU": "true"}):
            self.assertFalse(should_use_cuda_autocast(cuda_device=True))


class MaskPipelineTests(unittest.TestCase):
    def test_postprocessing_applies_thresholds_and_minimum_component_area(self) -> None:
        params = {name: dict(setting) for name, setting in PARAMS.items()}
        params["defect_a"].update(tau=0.5, min_comp=4)
        probabilities = np.zeros((len(CLASS_NAMES), IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.float32)
        probabilities[0, 0:2, 0:2] = 0.7
        probabilities[0, 10:11, 10:13] = 0.7

        masks = postprocess(probabilities, params)

        self.assertEqual(int(masks[0].sum()), 4)
        self.assertFalse(masks[0, 10, 10])

    def test_visualizations_preserve_palette_dimensions(self) -> None:
        grayscale = np.full((IMAGE_HEIGHT, IMAGE_WIDTH), 100, dtype=np.uint8)
        masks = np.zeros((len(CLASS_NAMES), IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.uint8)
        masks[0, 2:4, 3:5] = 1

        result = combined_mask(masks)
        individual = individual_class_masks(masks)
        overlay = overlay_image(grayscale, masks)

        self.assertEqual(result.shape, (IMAGE_HEIGHT, IMAGE_WIDTH, 3))
        self.assertEqual(len(individual), len(CLASS_NAMES))
        self.assertEqual(individual[0].shape, (IMAGE_HEIGHT, IMAGE_WIDTH))
        self.assertEqual(overlay.shape, (IMAGE_HEIGHT, IMAGE_WIDTH, 3))
        self.assertFalse(np.array_equal(overlay[2, 3], np.repeat(grayscale[2, 3], 3)))

    def test_combined_mask_blends_overlapping_classes_without_dropping_masks(self) -> None:
        masks = np.zeros((len(CLASS_NAMES), IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.uint8)
        masks[0, 0, 0] = 1
        masks[1, 0, 0] = 1

        result = combined_mask(masks)

        np.testing.assert_array_equal(result[0, 0], np.array([157, 140, 60], dtype=np.uint8))

    def test_rejects_missing_class_parameters(self) -> None:
        with self.assertRaisesRegex(ValueError, "each Model3 defect class"):
            validate_postprocessing_params({"defect_a": PARAMS["defect_a"]})


if __name__ == "__main__":
    unittest.main()
