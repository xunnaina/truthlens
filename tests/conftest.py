import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402


@pytest.fixture(scope="session")
def model_available():
    if not config.MODEL_FILES[config.PRIMARY_MODEL].exists():
        pytest.skip("Trained model not found - run `python -m src.train` first")
    return True


@pytest.fixture(scope="session")
def processed_available():
    if not (config.TRAIN_CSV.exists() and config.TEST_CSV.exists() and config.VAL_CSV.exists()):
        pytest.skip("Processed data not found - run `python -m src.preprocess` first")
    return True
