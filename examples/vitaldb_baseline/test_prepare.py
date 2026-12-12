"""Check waveform alignment, window selection and the local-only data boundary."""

import io
from contextlib import contextmanager
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import prepare


def synthetic_track(contents):
    @contextmanager
    def open_track(_name):
        yield io.BytesIO(contents.encode("ascii"))

    return patch.object(prepare, "open_csv", open_track)


class PreparationTests(unittest.TestCase):
    def test_native_samples_keep_their_place_when_a_value_is_missing(self):
        # VitalDB waveform CSVs mark the first two sample times. Each later
        # row still occupies one slot, even if its time and value are missing.
        # At 500 Hz the first five samples form one 100 Hz bin.
        contents = (
            "Time,abc\n"
            "0,0\n0.002,1\n,2\n,3\n,4\n"
            ",5\n,6\n\n,8\n,9\n"
            ",10\n,11\n,12\n,13\n,14\n,15\n,16\n"
        )
        with synthetic_track(contents):
            downsampled, _digest = prepare.read_prefix_on_common_grid("abc")
        # The gap spoils only its own bin. The next bin is still aligned to
        # its original time, and the final two unpaired native samples drop out.
        np.testing.assert_allclose(downsampled, [2.0, np.nan, 12.0], equal_nan=True)

    def test_inconsistent_time_anchor_is_rejected(self):
        # The fourth native row should be near 0.006 s; a new timestamp of
        # 0.8 s cannot be dropped without moving this waveform relative to PPG.
        with synthetic_track("Time,abc\n0,0\n0.002,1\n,2\n0.8,3\n,4\n"):
            with self.assertRaisesRegex(ValueError, "time anchor"):
                prepare.read_prefix_on_common_grid("abc")

    def test_only_the_final_anchor_may_be_rounded(self):
        # The final sample at 126 × 0.002 s can be printed as 0.3 s.
        # It must not stretch the grid or license an internal time discontinuity.
        rows = ["Time,abc", "0,0", "0.002,1"]
        rows.extend(f",{sample}" for sample in range(2, 126))
        rows.append("0.3,126")
        with synthetic_track("\n".join(rows) + "\n"):
            signal, _ = prepare.read_prefix_on_common_grid("abc")
        np.testing.assert_allclose(signal, np.arange(2, 125, 5))
        with synthetic_track("\n".join(rows + [",127"]) + "\n"):
            with self.assertRaisesRegex(ValueError, "time anchor"):
                prepare.read_prefix_on_common_grid("abc")

    def test_gap_in_either_track_excludes_only_its_window(self):
        # The candidate windows are 0–10 s and 60–70 s. Differing frequencies
        # and pressures make it possible to identify which one was retained.
        t = np.arange(70 * prepare.HZ) / prepare.HZ
        pulse = np.where(t < 60, np.sin(2 * np.pi * t), np.sin(4 * np.pi * t))
        pressure = np.where(t < 60, 100 + 20 * np.sin(2 * np.pi * t),
                            90 + 15 * np.sin(2 * np.pi * t))
        expected_width = prepare.HZ * prepare.WINDOW_SECONDS
        for track in ("PPG", "ART"):
            with self.subTest(gapped_track=track):
                optical, arterial = pulse.copy(), pressure.copy()
                gapped = optical if track == "PPG" else arterial
                gapped[62 * prepare.HZ] = np.nan
                waveforms, labels = prepare.select_windows(optical, arterial)
                self.assertEqual(waveforms.shape, (1, expected_width))
                np.testing.assert_allclose(waveforms[0], pulse[:expected_width], atol=1e-6)
                np.testing.assert_allclose(labels, [[120.0, 80.0]])

    def test_labels_use_complete_beats_and_resist_one_distorted_peak(self):
        t = np.arange(1000) / prepare.HZ
        arterial = 100 + 20 * np.sin(2 * np.pi * t)
        # One peak is spuriously large, while the median complete beat is
        # still 120/80 mmHg. The largest sample would give the wrong SBP.
        arterial[325] = 160
        np.testing.assert_allclose(prepare.pressure_label(arterial), [120.0, 80.0])
        self.assertIsNone(prepare.pressure_label(np.full_like(arterial, 100)))

    def test_repository_data_directory_is_refused_before_network_access(self):
        repository = Path(prepare.__file__).resolve().parents[2]
        with patch.object(prepare, "list_candidates") as network:
            with self.assertRaisesRegex(ValueError, "outside the repository"):
                prepare.prepare(repository / "private-test-data", participants=12)
        network.assert_not_called()


if __name__ == "__main__":
    unittest.main()
