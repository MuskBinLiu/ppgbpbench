"""Shared deterministic I/O for the isolated revision experiments."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from contextlib import contextmanager
from pathlib import Path


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def keys_sha256(keys):
    return object_sha256(list(keys))


@contextmanager
def csv_writer(path, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        if path.suffix == ".gz":
            binary = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
        else:
            binary = raw
        text = io.TextIOWrapper(binary, encoding="utf-8", newline="")
        try:
            writer = csv.DictWriter(text, fieldnames=fields, extrasaction="raise", lineterminator="\n")
            writer.flush = text.flush
            writer.writeheader()
            yield writer
            text.flush()
        finally:
            text.close()


def read_csv(path):
    return list(iter_csv(path))


def iter_csv(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))
