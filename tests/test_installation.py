"""Protect the inference import path even when every extra is installed."""

import subprocess
import sys
import unittest


class InstallationTests(unittest.TestCase):
    def test_api_import_without_optional_dependencies(self):
        # Use a new interpreter so an earlier test cannot satisfy an import.
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
import sys
for name in (
    'hydra', 'omegaconf', 'gradio', 'nvdiffrast', 'uco3d',
    'sqlalchemy', 'scipy', 'pandas',
):
    sys.modules[name] = None
from emergent_canonical_frame import PoseEstimator, PosePrediction
from emergent_canonical_frame.checkpoint import read_checkpoint
""",
            ],
            check=True,
        )
