"""Keep optional depth model loading explicit in automated tests."""
import pytest

@pytest.fixture(autouse=True)
def optional_depth_is_opt_in(monkeypatch):
    monkeypatch.setenv('ENABLE_DEPTH', 'false')
    monkeypatch.setenv('WARM_SPEECH', 'false')
    monkeypatch.setenv('WARM_VISION', 'false')
