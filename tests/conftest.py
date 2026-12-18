# Author: David Li, SISHK

"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from domain import settings as settings_module


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    """Keep every test away from the real user config file.

    Assistant.apply_settings() saves as part of applying settings, and the
    settings-dialog test clicks Save, so without this a test run would rewrite
    ~/Library/Application Support/vision-assist/settings.json.
    """
    target = tmp_path / "settings.json"
    monkeypatch.setattr(settings_module, "default_path", lambda: target)
    yield target


@pytest.fixture(scope="session")
def clip_search():
    """One MobileCLIP2 session for the whole test run.

    Creating several ONNX sessions of the same model made the colour/gallery
    scores drift under load; the app only ever creates one, so the tests should
    do the same.
    """
    from adapters.models.clip import ClipSearch

    clip = ClipSearch(threads=1)
    if not clip.available():
        pytest.skip(clip.error or "MobileCLIP2 bundle missing")
    clip.load()
    return clip
