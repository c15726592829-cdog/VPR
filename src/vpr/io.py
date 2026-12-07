"""Artifact I/O shared by the E001 command entry points."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path

import yaml


def read_config(path):
    with Path(path).open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def rows(path):
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _new_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("x", encoding="utf-8", newline="\n") as file:
        yield file
        file.flush()
        os.fsync(file.fileno())
    # A hard link creates the final name atomically and refuses to overwrite.
    os.link(temporary, path)
    temporary.unlink()


def write_rows(path, records):
    with _new_file(path) as file:
        for row in records:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_json(path, result):
    with _new_file(path) as file:
        json.dump(result, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


def seed_for(base_seed, *fields):
    key = json.dumps([base_seed, *fields], ensure_ascii=False, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") & ((1 << 63) - 1)
