from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tfacd.data.preprocess import _write_session_split_manifest


def test_session_split_manifest_is_order_independent_and_does_not_publish_session_ids(tmp_path: Path) -> None:
    metadata = pd.DataFrame(
        {
            "session_id": ["flow-A/session-1", "flow-A/session-1", "flow-B/session-1", "flow-C/session-2", "flow-C/session-2", "flow-D/session-1"],
        }
    )
    parameters = {
        "seed": 42,
        "split_strategy": "session_temporal",
        "test_size": 0.15,
        "validation_size": 0.15,
        "chronological_split": True,
    }
    first = _write_session_split_manifest(
        tmp_path,
        metadata,
        np.asarray([0, 1, 2]),
        np.asarray([3, 4]),
        np.asarray([5]),
        split_parameters=parameters,
    )
    second = _write_session_split_manifest(
        tmp_path,
        metadata,
        np.asarray([2, 1, 0]),
        np.asarray([4, 3]),
        np.asarray([5]),
        split_parameters=parameters,
    )
    assert first["session_split_sha256"] == second["session_split_sha256"]
    assert first["sessions_per_split"] == {"train": 2, "validation": 1, "test": 1}
    serialized = (tmp_path / "session_split_manifest.json").read_text(encoding="utf-8")
    assert "flow-A/session-1" not in serialized
    assert json.loads(serialized)["session_split_sha256"] == first["session_split_sha256"]
