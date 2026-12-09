"""Shared fixtures of the CPU unit suite: the stored reference samples.

tests/data/reference_samples.json holds stored reference values (protocol records, jitter,
dynamics and visual samples of fixed seeds, summarize and shard_range outputs). A test that compares against it
pins a random stream or a format of published data; do not regenerate it to make a test pass.

    pytest -m "not gpu"        # the whole CPU suite, seconds; no GPU, no runtime assets
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def reference() -> dict:
    return json.loads((Path(__file__).parent / "data" / "reference_samples.json").read_text())
