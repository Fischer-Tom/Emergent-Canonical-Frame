import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image

from emergent_canonical_frame import PoseEstimator, PosePrediction


class FixtureModel(torch.nn.Module):
    """Provide sparse matches without downloading any weights."""

    def __init__(self, xy=(), xyz=()):
        super().__init__()
        self.matches = {
            "feat_hw": (64, 64),
            "yx_sel": torch.tensor(xy, dtype=torch.long).reshape(-1, 2).flip(1),
            "m_v3d": torch.tensor(xyz, dtype=torch.float32).reshape(-1, 3),
        }

    def infer(self, batch):
        assert batch.image_rgb.shape == (1, 3, 256, 256)
        assert not self.training and not torch.is_grad_enabled()
        return self.matches


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((360, 480, 3), dtype=np.uint8)
        self.K = np.array([[505., 0, 201.], [0, 470., 145.], [0, 0, 1.]])
        self.R = cv2.Rodrigues(np.array([0.24, -0.3, 0.1]))[0]
        self.t = np.array([0.1, 0.05, 1.45])

    def test_calibrated_recovery(self):
        # Independent inverse projection for known resized extents and padding.
        for box, resized, pad in [
            ((92, 63, 393, 234), (256, 145), (0, 55)),
            ((128, 12, 299, 313), (145, 256), (55, 0)),
            ((0, 0, 480, 360), (256, 192), (0, 32)),
        ]:
            with self.subTest(box=box):
                xy = np.mgrid[19:46:3, 19:46:3].reshape(2, -1).T
                crop_wh = np.subtract(box[2:], box[:2])
                pixels = ((xy * 4 + 2 - pad) * crop_wh / resized) + box[:2] - 0.5
                rays = np.column_stack((pixels, np.ones(len(xy)))) @ np.linalg.inv(self.K).T
                depth = np.random.default_rng(42).uniform(1.3, 1.6, (len(xy), 1))
                xyz = (rays * depth - self.t) @ self.R
                estimator = PoseEstimator(FixtureModel(xy, xyz), (256, 256), "cpu")
                result = estimator.predict(self.rgb, bbox=box, intrinsics=self.K)
                self.assertIsInstance(result, PosePrediction)
                self.assertTrue(result.success)
                np.testing.assert_allclose(result.rotation, self.R, atol=1e-5)
                np.testing.assert_allclose(result.translation, self.t, atol=1e-5)
                self.assertEqual(result.inlier_ratio, 1)
                self.assertEqual(result.mask.shape, self.rgb.shape[:2])
                self.assertEqual(result.coordinates.shape, self.rgb.shape)
                x, y = np.rint(pixels).astype(int).T
                self.assertTrue(result.mask[y, x].all())
                np.testing.assert_allclose(result.coordinates[y, x], xyz, atol=1e-6)
                self.assertFalse(result.coordinates[~result.mask].any())
                overlay = np.asarray(result.visualize())
                self.assertEqual(overlay.shape, self.rgb.shape)
                self.assertTrue(overlay.any())
                self.assertFalse(self.rgb.any())

    def test_padding_and_box_exclusion(self):
        model = FixtureModel([[1, 1], [32, 32]], [[1, 0, 0], [0, 1, 0]])
        result = PoseEstimator(model, (256, 256), "cpu").predict(
            Image.fromarray(self.rgb), bbox=(10, 20, 138, 84)
        )
        expected = np.zeros((360, 480), dtype=bool)
        expected[52:54, 74:76] = True
        np.testing.assert_array_equal(result.mask, expected)
        self.assertFalse(result.success)
        self.assertIsNone(result.rotation)
        self.assertIsNone(result.translation)
        self.assertEqual(result.inlier_ratio, 0)
        np.testing.assert_array_equal(np.asarray(result.visualize()), self.rgb)

    def test_no_matches_and_horizontal_fov(self):
        estimator = PoseEstimator(FixtureModel(), (256, 256), "cpu")
        result = estimator.predict(self.rgb.astype(np.float32), fov_deg=90)
        self.assertFalse(result.success)
        self.assertFalse(result.mask.any())
        np.testing.assert_allclose(
            result.intrinsics, [[240, 0, 239.5], [0, 240, 179.5], [0, 0, 1]]
        )

    def test_invalid_inputs(self):
        estimator = PoseEstimator(FixtureModel(), (256, 256), "cpu")
        for kwargs in [
            {"bbox": (10, 0, 10, 20)}, {"bbox": (-1, 0, 1, 20)},
            {"intrinsics": np.zeros((3, 3))}, {"intrinsics": np.eye(4)},
            {"intrinsics": self.K, "fov_deg": 90}, {"fov_deg": 180},
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                estimator.predict(self.rgb, **kwargs)
        with self.assertRaises(ValueError):
            estimator.predict(self.rgb[:, :, 0])

    @patch("emergent_canonical_frame.inference.estimate_absolute_pose")
    def test_solver_failure_retains_maps(self, solver):
        solver.side_effect = RuntimeError("failed fit")
        xy = [[x, 20] for x in range(10, 25)]
        xyz = np.random.default_rng(1).normal(size=(len(xy), 3))
        estimator = PoseEstimator(FixtureModel(xy, xyz), (256, 256), "cpu")
        result = estimator.predict(self.rgb)
        solver.assert_called_once()
        self.assertFalse(result.success)
        self.assertTrue(result.mask.any())
