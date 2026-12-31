"""The tests run on toy models and never need the released weights: a test that would download a checkpoint gets the
path it would have had instead. Tests that do read released weights look for them under pytorch/ and are skipped
without them."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solstice_hub  # noqa: E402


@pytest.fixture(autouse=True)
def no_weight_downloads(request, monkeypatch):
    if request.module.__name__ == "test_hub":   # tests the lookup itself, on a fake hub
        return
    find = solstice_hub.checkpoint

    def checkpoint(name=None):
        path = solstice_hub.hub_path(name or solstice_hub.DEFAULT_CHECKPOINT)
        if path and not Path(name or path).is_file() and not (solstice_hub.ROOT / path).is_file():
            return solstice_hub.ROOT / path
        return find(name)
    monkeypatch.setattr(solstice_hub, "checkpoint", checkpoint)
