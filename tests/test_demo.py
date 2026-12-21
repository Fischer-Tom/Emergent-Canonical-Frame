import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from emergent_canonical_frame import PosePrediction
from emergent_canonical_frame.demo import (
    EXAMPLE_FILES,
    build_demo,
    pose_data,
    select_corner,
)
from scripts.demo import EXAMPLES, IMAGENET3D_FILES, UCO3D_IMAGES, imagenet3d_examples


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.photo = Image.new("RGB", (100, 80))
        self.result = PosePrediction(
            np.eye(3), np.array([0., 0., 1.]), 0.9,
            np.zeros((80, 100), bool), np.zeros((80, 100, 3)),
            np.eye(3), np.array(self.photo),
        )

    def test_bundled_examples(self):
        self.assertEqual(set(EXAMPLE_FILES), {p.name for p in UCO3D_IMAGES.glob("*.jpg")})
        credits = (EXAMPLES / "README.md").read_text()
        for name in EXAMPLE_FILES:
            with self.subTest(name=name), Image.open(UCO3D_IMAGES / name) as example:
                self.assertIn(name, credits)
                example.verify()

    def test_optional_imagenet3d_examples(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "imagenet3d" / "imagenet3d_v1"
            local = Path(tmp) / "local"
            with (
                patch.dict("os.environ", {"ECF_DATA_ROOT": tmp}),
                patch("scripts.demo.IMAGENET3D_IMAGES", local),
            ):
                self.assertEqual(imagenet3d_examples(), [])
                photo = root / "images" / IMAGENET3D_FILES[0]
                photo.parent.mkdir(parents=True)
                self.photo.save(photo)
                self.photo.save(photo.parent / "unlisted.JPEG")
                self.assertEqual(imagenet3d_examples(), [str(photo)])
                local.mkdir()
                self.photo.save(local / photo.name)
                self.assertEqual(imagenet3d_examples(), [str(local / photo.name)])
                self.assertEqual(imagenet3d_examples(root), [str(photo)])
                self.assertEqual(imagenet3d_examples(Path(tmp)), [])

    def test_reverse_selection_and_restart(self):
        first, point, _ = select_corner(self.photo, (), (99, 79))
        preview, box, _ = select_corner(self.photo, point, (20, 10))
        self.assertEqual(box, (20, 10, 100, 80))
        self.assertIsNotNone(first.getbbox())
        self.assertIsNotNone(preview.getbbox())
        self.assertIsNone(self.photo.getbbox())
        _, point, _ = select_corner(self.photo, box, (5, 6))
        self.assertEqual(point, (5, 6))

    def test_pose_json(self):
        data = json.loads(json.dumps(pose_data(self.result, (1, 2, 20, 40))))
        self.assertEqual(data["image_size_hw"], [80, 100])
        self.assertEqual(data["bbox_xyxy_exclusive"], [1, 2, 20, 40])
        self.assertEqual(data["rotation"], np.eye(3).tolist())
        self.assertEqual(data["translation"], [0, 0, 1])

    @unittest.skipUnless(importlib.util.find_spec("gradio"), "optional demo dependency")
    def test_camera_and_selection_callbacks(self):
        import gradio as gr

        estimator = Mock()
        estimator.predict.return_value = self.result
        app = build_demo(estimator)
        callbacks = {event.name: event.fn for event in app.fns.values()}
        original, selection, *_ = callbacks["new_photo"](self.photo)
        predict = callbacks["estimate"]
        for point in [(20, 15), (90, 75)]:
            event = gr.SelectData(None, {"index": point, "value": None})
            _, selection, _ = callbacks["choose"](original, selection, event)
            if len(selection) == 2:
                with self.assertRaises(gr.Error):
                    predict(original, selection, False, 60, None, None, None, None)
        _, _, data, download = predict(original, selection, True, 60, 110, 115, 49, 39)
        estimator.predict.assert_called_once_with(
            self.photo, bbox=(20, 15, 91, 76),
            intrinsics=[[110, 0, 49], [0, 115, 39], [0, 0, 1]],
        )
        self.assertIsNone(original.getbbox())
        self.assertEqual(json.loads(Path(download["value"]).read_text()), data)
        self.result.rotation = self.result.translation = None
        image, _, data, download = predict(original, (), False, 75, None, None, None, None)
        estimator.predict.assert_called_with(self.photo, bbox=None, fov_deg=75)
        self.assertIsNone(image)
        self.assertIsNone(data)
        self.assertFalse(download["visible"])
