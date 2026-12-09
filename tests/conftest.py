import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from config import Settings
from core.analysis_engine import AnalysisEngine
from providers.mock_provider import MockProvider


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture
def engine(settings):
    return AnalysisEngine(settings, MockProvider())
