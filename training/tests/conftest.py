import sys
from pathlib import Path

import pytest

TRAINING_DIR = Path(__file__).resolve().parent.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from synth import generate_dataset  # noqa: E402


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory):
    """Small reproducible synthetic dataset (train=64, val=24) shared by tests."""
    root = tmp_path_factory.mktemp("fim_data")
    manifest = generate_dataset(root, n_train=64, n_val=24, seed=7, overwrite=True)
    return root, manifest
