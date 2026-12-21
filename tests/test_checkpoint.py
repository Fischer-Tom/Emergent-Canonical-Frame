import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from emergent_canonical_frame.checkpoint import load_model, read_checkpoint
from scripts.export_checkpoint import export_checkpoint


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "latest.pt"
        self.output = Path(tmp.name) / "release" / "ecf.pt"
        self.training = {
            "model": {"V": torch.randn(4, 3)},
            "optimizer": {"state": {}},
            "scaler_state_dict": {},
            "lora_frozen": True,
            "config": {
                "model": {
                    "_target_": "unused.Model",
                    "weights_path": "/private/weights",
                    "repo_path": "/private/repo",
                    "d_model": 128,
                },
                "dataset": {"data_root": "/private/data"},
                "training": {"image_size": [256, 256], "batch_size": 16},
            },
        }
        torch.save(self.training, self.source)

    def test_export_preserves_tensors_and_removes_training_metadata(self):
        export_checkpoint(self.source, self.output)
        data = torch.load(self.output, weights_only=True)
        self.assertEqual(
            set(data), {"format", "model_config", "image_size", "lora_frozen", "model"}
        )
        self.assertEqual(data["model_config"], {"d_model": 128})
        self.assertEqual(data["image_size"], (256, 256))
        self.assertTrue(data["lora_frozen"])
        self.assertTrue(torch.equal(data["model"]["V"], self.training["model"]["V"]))
        original = read_checkpoint(self.source)
        exported = read_checkpoint(self.output)
        torch.testing.assert_close(
            original.pop("model"), exported.pop("model"), rtol=0, atol=0
        )
        self.assertEqual(original, exported)

    def test_no_overwrite(self):
        with self.assertRaises(FileExistsError):
            export_checkpoint(self.source, self.source)
        self.assertIn("optimizer", torch.load(self.source, weights_only=True))

    def test_unknown_format(self):
        torch.save({"format": "unknown"}, self.source)
        with self.assertRaisesRegex(ValueError, "Unsupported checkpoint format"):
            read_checkpoint(self.source)

    @patch("emergent_canonical_frame.checkpoint.Model")
    def test_loader_ignores_saved_paths_and_restores_eval_mode(self, constructor):
        model = constructor.return_value
        model.to.return_value = model
        model.eval.return_value = model
        loaded, size = load_model(self.source)
        constructor.assert_called_once_with(repo_path=None, d_model=128)
        model.load_state_dict.assert_called_once()
        model.eval.assert_called_once()
        self.assertIs(loaded, model)
        self.assertIs(model.backbone.lora_frozen, True)
        self.assertEqual(size, (256, 256))
