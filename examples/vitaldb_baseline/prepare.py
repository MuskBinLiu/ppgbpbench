"""Prepare a small, paired VitalDB waveform cohort in a private work directory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gzip
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


API = "https://api.vitaldb.net/"
PPG_TRACK = "SNUADC/PLETH"
PRESSURE_TRACK = "SNUADC/ART"
HZ = 100
WINDOW_SECONDS = 10
PREFIX_SECONDS = 30 * 60
STRIDE_SECONDS = 60
MAX_WINDOWS = 24
MIN_WINDOWS = 8
SEED = 2026
CACHE_VERSION = "public-ppg-art-v2"


@contextmanager
def open_csv(endpoint):
    """The official API may return gzip CSV even without a .gz suffix."""
    with urlopen(API + endpoint, timeout=90) as response:
        with io.BufferedReader(response) as buffered:
            if buffered.peek(2)[:2] == b"\x1f\x8b":
                with gzip.GzipFile(fileobj=buffered) as stream:
                    yield stream
            else:
                yield buffered


def retry_read(function, *args):
    """Retry transfer errors; never change the cohort to work around an outage."""
    for attempt in range(3):
        try:
            return function(*args)
        except (URLError, OSError, EOFError, http.client.HTTPException):
            if attempt == 2:
                raise RuntimeError("VitalDB transfer failed; rerun with the same work directory.") from None
            time.sleep(2 ** attempt)


def list_candidates():
    """Join official patient identities and waveform track IDs, keeping no clinical covariates."""
    with open_csv("cases") as stream:
        patients = pd.read_csv(stream, usecols=["caseid", "subjectid"])
    with open_csv("trks") as stream:
        tracks = pd.read_csv(stream, usecols=["caseid", "tname", "tid"])
    tracks = tracks[tracks.tname.isin([PPG_TRACK, PRESSURE_TRACK])]
    pairs = tracks.pivot(index="caseid", columns="tname", values="tid").dropna()
    cases = patients.merge(pairs, on="caseid", validate="one_to_one").dropna()
    # Take one prespecified case per patient (the lowest matching case ID), so
    # prolific patients cannot contribute more windows by having extra operations.
    candidates = cases.sort_values("caseid").drop_duplicates("subjectid").sort_values("subjectid")
    order = np.random.default_rng(SEED).permutation(len(candidates))
    columns = ["subjectid", "caseid", PPG_TRACK, PRESSURE_TRACK]
    return list(candidates.iloc[order][columns].itertuples(index=False, name=None)), len(cases)


def frozen_candidates(cache):
    """On first use, freeze only the private identity/track index used for selection."""
    location = cache / "index.json"
    if location.exists():
        snapshot = json.loads(location.read_text(encoding="utf-8"))
    else:
        rows, count = retry_read(list_candidates)
        snapshot = {"paired_cases": count, "rows": rows}
        encoded = json.dumps(snapshot, separators=(",", ":")).encode()
        snapshot["sha256"] = hashlib.sha256(encoded).hexdigest()
        with tempfile.NamedTemporaryFile(dir=cache, delete=False, mode="w", encoding="utf-8") as stream:
            json.dump(snapshot, stream, separators=(",", ":"))
        os.replace(stream.name, location)
    digest = snapshot.pop("sha256")
    if hashlib.sha256(json.dumps(snapshot, separators=(",", ":")).encode()).hexdigest() != digest:
        raise ValueError("The private cached track index no longer matches its checksum.")
    return snapshot["rows"], snapshot["paired_cases"]


def read_prefix_on_common_grid(track):
    """Read at most 30 min; align to case-relative 10 ms bins, keeping all sample gaps."""
    if not re.fullmatch(r"[0-9a-fA-F]+", track):
        raise ValueError("Unexpected VitalDB track identifier.")
    with open_csv(track) as stream:
        with pd.read_csv(
            stream, chunksize=50_000, dtype=np.float64,
            skip_blank_lines=False, na_values=["-nan(ind)"],
        ) as chunks:
            first = next(chunks)
            if len(first) < 2 or first.shape[1] != 2:
                raise ValueError("Expected a two-column waveform with time anchors.")
            # Waveform times encode case-relative zero and the native interval in
            # rows zero and one. Remaining samples, including gaps, occupy rows.
            start, interval = first.iloc[:2, 0]
            if abs(start) > 1e-8 or not np.isfinite(start) or not np.isfinite(interval) or interval <= 0:
                raise ValueError("Unexpected waveform start time or native sample interval.")
            ratio = 1.0 / (HZ * interval)
            factor = int(round(ratio))
            if factor < 1 or not np.isclose(ratio, factor, rtol=1e-6):
                raise ValueError("Native grid does not align with the configured 100 Hz bins.")
            limit = PREFIX_SECONDS * HZ * factor
            parts, offset, chunk = [], 0, first
            while chunk is not None and offset < limit:
                block = chunk.iloc[:limit - offset]
                times = block.iloc[:, 0].to_numpy()
                marked = np.flatnonzero(~np.isnan(times))
                errors = np.abs(times[marked] - (offset + marked) * interval)
                if not np.isfinite(errors).all():
                    raise ValueError("Waveform time anchor is inconsistent with the case clock.")
                off_grid = marked[errors > interval + 1e-6]
                if len(off_grid):
                    # Some final time stamps are printed to one decimal place.
                    # Permit half a printed unit only at actual end-of-stream,
                    # never for an internal reset or a truncated prefix.
                    rounded_end = (
                        len(off_grid) == 1 and off_grid[0] == len(block) - 1
                        and len(block) == len(chunk) and errors[-1] <= .05 + interval + 1e-6
                        and next(chunks, None) is None
                    )
                    if not rounded_end:
                        raise ValueError("Waveform time anchor is inconsistent with the case clock.")
                parts.append(block.iloc[:, 1].to_numpy())
                offset += len(block)
                if offset < limit:
                    chunk = next(chunks, None)
    native = np.concatenate(parts)
    full = len(native) // factor * factor
    # A simple bin mean reduces the native sampling rate. An ordinary mean
    # propagates missing samples, so later windows never bridge recording gaps.
    digest = hashlib.sha256(np.asarray([interval], dtype="<f8").tobytes())
    digest.update(native.astype("<f8", copy=False).tobytes())
    return native[:full].reshape(-1, factor).mean(axis=1).astype(np.float32), digest.hexdigest()


def pressure_label(pressure):
    """Return median beat systolic/diastolic references in mmHg, or None after QC."""
    if pressure.min() < 15 or pressure.max() > 280:
        return None
    peaks, _ = find_peaks(pressure, prominence=12, distance=round(0.30 * HZ))
    if len(peaks) < 5:
        return None
    durations = np.diff(peaks) / HZ
    if durations.max() > 2.0:
        return None
    # Use complete peak-to-peak intervals. Pair each interval's systolic peak
    # with its subsequent trough, then take the median across complete beats.
    troughs = [pressure[start:end].min() for start, end in zip(peaks[:-1], peaks[1:])]
    sbp, dbp = np.median(pressure[peaks[:-1]]), np.median(troughs)
    if not (50 <= sbp <= 250 and 20 <= dbp <= 150 and 15 <= sbp - dbp <= 130):
        return None
    return sbp, dbp


def select_windows(ppg, pressure):
    """Evaluate the first 10 s of each minute on the same clock in both tracks."""
    width = HZ * WINDOW_SECONDS
    features, labels = [], []
    length = min(len(ppg), len(pressure))
    for start in range(0, length - width + 1, HZ * STRIDE_SECONDS):
        pulse = ppg[start:start + width]
        arterial = pressure[start:start + width]
        if not (np.isfinite(pulse).all() and np.isfinite(arterial).all()):
            continue
        if np.percentile(pulse, 95) - np.percentile(pulse, 5) <= 1e-4:
            continue
        label = pressure_label(arterial)
        if label is not None:
            features.append(pulse)
            labels.append(label)
    # Spread the retained windows across the prefix when more than 24 pass QC.
    n = min(MAX_WINDOWS, len(features))
    selected = np.linspace(0, len(features) - 1, num=n, dtype=int)
    x = np.asarray(features, dtype=np.float32).reshape(-1, width)
    y = np.asarray(labels, dtype=np.float32).reshape(-1, 2)
    return x[selected], y[selected]


def save_arrays(path, **arrays):
    """Publish a complete local file atomically so an interrupted run can resume."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with temp_path.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_case_windows(row, cache):
    patient, case, pulse_track, pressure_track = row
    token = hashlib.sha256(f"{CACHE_VERSION}/{pulse_track}/{pressure_track}".encode()).hexdigest()
    destination = cache / (token + ".npz")
    if destination.is_file():
        with np.load(destination, allow_pickle=False) as saved:
            x, y = saved["ppg"], saved["bp"]
            expected = saved["window_digest"].item()
            prefix_digests = saved["source_prefix_digests"]
            if (prefix_digests.shape != (2,)
                    or any(not re.fullmatch("[a-f0-9]{64}", h) for h in prefix_digests)):
                raise ValueError("Cached source checksums are invalid.")
            if (x.ndim != 2 or x.shape[1] != HZ * WINDOW_SECONDS or len(x) > MAX_WINDOWS
                    or y.shape != (len(x), 2) or not np.isfinite(x).all() or not np.isfinite(y).all()
                    or hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest() != expected):
                raise ValueError("Cached case windows failed integrity checking.")
    else:
        pulse, pulse_hash = retry_read(read_prefix_on_common_grid, pulse_track)
        arterial, arterial_hash = retry_read(read_prefix_on_common_grid, pressure_track)
        x, y = select_windows(pulse, arterial)
        save_arrays(destination, ppg=x, bp=y,
                    window_digest=hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest(),
                    source_prefix_digests=[pulse_hash, arterial_hash])
    return int(patient), int(case), x, y


def prepare(work_dir, participants):
    work_dir = work_dir.resolve()
    repository = Path(__file__).resolve().parents[2]
    if work_dir == repository or repository in work_dir.parents:
        raise ValueError("Choose a private work directory outside the repository.")
    if participants < 6:
        raise ValueError("Select at least six patients to form train, validation and test splits.")
    cache = work_dir / CACHE_VERSION
    cache.mkdir(parents=True, exist_ok=True)
    # Work files include local waveform segments and identities. If the user
    # chose a directory inside another Git checkout, ignore its private files.
    try:
        with (work_dir / ".gitignore").open("x", encoding="utf-8") as stream:
            stream.write("*\n")
    except FileExistsError:
        pass
    rows, paired_cases = frozen_candidates(cache)
    print(f"Public index: {paired_cases} paired cases; {len(rows)} distinct patients.", flush=True)
    kept, examined = [], 0
    # Only two cases download concurrently. Consume results in the registered
    # order so response timing cannot influence which patients enter the cohort.
    with ThreadPoolExecutor(max_workers=2) as pool:
        for offset in range(0, len(rows), 2):
            jobs = [pool.submit(load_case_windows, row, cache) for row in rows[offset:offset + 2]]
            for job in jobs:
                record = job.result()
                examined += 1
                if len(record[2]) >= MIN_WINDOWS:
                    kept.append(record)
                if examined % 4 == 0:
                    print(f"Examined {examined} patients; retained {len(kept)}.", flush=True)
                if len(kept) == participants:
                    break
            if len(kept) == participants:
                break
    if len(kept) != participants:
        raise ValueError("The available paired cases did not meet the requested coverage.")
    x = np.concatenate([ppg for _, _, ppg, _ in kept])
    y = np.concatenate([bp for _, _, _, bp in kept])
    subjects = np.concatenate([np.full(len(ppg), patient, dtype=np.int64) for patient, _, ppg, _ in kept])
    cases = np.concatenate([np.full(len(ppg), case, dtype=np.int64) for _, case, ppg, _ in kept])
    save_arrays(work_dir / "prepared.npz", ppg=x, bp=y, subject=subjects, case=cases)
    summary = dict(source="VitalDB Open Dataset", tracks=[PPG_TRACK, PRESSURE_TRACK],
                   eligible_paired_cases=paired_cases, eligible_patients=len(rows),
                   patients_examined=examined, patients_below_minimum_windows=examined-len(kept),
                   patients_retained=len(kept), cases_retained=len(kept), windows_retained=len(x),
                   selection_seed=SEED, sample_hz=HZ, prefix_seconds=PREFIX_SECONDS,
                   window_seconds=WINDOW_SECONDS, stride_seconds=STRIDE_SECONDS,
                   min_windows_per_patient=MIN_WINDOWS, max_windows_per_patient=MAX_WINDOWS)
    (work_dir / "preparation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(x)} paired windows from {len(kept)} patients.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True, help="private workspace outside the repository")
    parser.add_argument("--participants", type=int, default=36)
    args = parser.parse_args()
    prepare(args.work_dir, args.participants)
