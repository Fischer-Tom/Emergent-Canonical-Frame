import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from emergent_canonical_frame.demo import EXAMPLE_FILES
from scripts.demo import UCO3D_IMAGES

SPACE_DIR = Path(__file__).resolve().parents[1] / "space"


class SpaceTests(unittest.TestCase):
    def test_public_examples_match_local_frames(self):
        assets = SPACE_DIR / "assets"
        self.assertEqual(
            {p.relative_to(assets).as_posix() for p in assets.rglob("*") if p.is_file()},
            {f"examples/{name}" for name in EXAMPLE_FILES},
        )
        for name in EXAMPLE_FILES:
            self.assertEqual(
                (assets / "examples" / name).read_bytes(),
                (UCO3D_IMAGES / name).read_bytes(),
            )

    @unittest.skipUnless(importlib.util.find_spec("gradio"), "optional demo dependency")
    def test_space_uses_hub_model_and_only_public_examples(self):
        from space import app

        with (
            patch.dict(os.environ, {"ECF_MODEL_ID": "test/model", "ECF_MODEL_REVISION": "v1"}),
            patch.object(app, "hf_hub_download", return_value="cached.pt") as download,
            patch.object(app.PoseEstimator, "from_pretrained") as load,
        ):
            demo = app.create_demo()
        download.assert_called_once_with(
            repo_id="test/model", filename="ecf-vitl.pt", revision="v1"
        )
        load.assert_called_once_with("cached.pt")
        galleries = [
            c["props"]["samples"]
            for c in demo.config["components"]
            if c["type"] == "dataset"
        ]
        self.assertEqual([len(gallery) for gallery in galleries], [len(EXAMPLE_FILES)])

    @unittest.skipUnless(importlib.util.find_spec("huggingface_hub"), "optional Hub client")
    def test_missing_model_id(self):
        from space import app

        with patch.dict(os.environ, {"ECF_MODEL_ID": ""}):
            with self.assertRaisesRegex(RuntimeError, "ECF_MODEL_ID"):
                app.create_demo()
