"""Prepared-array loading with the same source identity checks as the FT harness.

No preprocessing is added. This module supports additional isolated runners;
the already deployed frozen FT implementation is intentionally not rewritten.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from protocol_io import file_sha256


def subject_arrays(rows, data_dir, position_column):
    rows = sorted(rows, key=lambda r: int(r[position_column]))
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[row["source_file_name"]].append((i, row))
    inputs = np.empty((len(rows), 1, 1000), dtype=np.float32)
    targets = np.asarray([[float(r["sbp"]), float(r["dbp"])] for r in rows], dtype=np.float32)
    for filename, selected in grouped.items():
        path = Path(data_dir) / filename
        if {row["source_file_sha256"] for _, row in selected} != {file_sha256(path)}:
            raise ValueError("Prepared source changed: " + filename)
        frame = pd.read_pickle(path)
        for i, row in selected:
            raw = frame.iloc[int(row["source_row_iloc"])]
            if str(raw["subject_id"]) != row["subject_id"] or not np.allclose(
                    [float(raw["sbp_fix"]), float(raw["dbp_fix"])], [float(row["sbp"]), float(row["dbp"])], rtol=0, atol=1e-10):
                raise ValueError("Manifest/source row identity mismatch")
            waveform = np.asarray(raw["ppg_filter_norm"], dtype=np.float32)
            if waveform.shape != (1000,) or not np.isfinite(waveform).all():
                raise ValueError("Invalid prepared waveform")
            inputs[i, 0] = waveform
        del frame
    return rows, inputs, targets
