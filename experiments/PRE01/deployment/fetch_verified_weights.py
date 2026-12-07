"""Fetch the byte-identical weights from Qwen's official ModelScope distribution."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import os
import subprocess


OFFICIAL_QWEN = (
    "https://modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct/resolve/"
    "a3c2dc17129625b1e51caf21ab486d32d1f12982/model.safetensors"
)
EXPECTED_SHA = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
SIZE = 3087467144
CHUNK = 64 * 1024 * 1024


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(root):
    if not root.resolve().is_relative_to(Path("/data1")):
        raise ValueError("Use the approved VPR data-volume project root.")
    output = root / "models/qwen2.5-1.5b-989aa798/model.safetensors"
    cache = root / "cache/staging/qwen-pinned-ranges"
    cache.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if output.stat().st_size != SIZE or sha256(output) != EXPECTED_SHA:
            raise ValueError("Existing model bytes differ from the pinned Hugging Face asset.")
        print(f"VERIFIED bytes={SIZE} sha256={EXPECTED_SHA}")
        return

    def fetch_range(index):
        start = index * CHUNK
        end = min(start + CHUNK, SIZE) - 1
        length = end - start + 1
        part = cache / f"{index:03d}.range"
        if part.exists() and part.stat().st_size == length:
            return part
        temporary = part.with_suffix(".incomplete")
        headers = part.with_suffix(".headers")
        status = subprocess.run([
            "curl", "-q", "-sSL", "--fail", "--retry", "2", "--retry-delay", "1",
            "--retry-max-time", "240", "--connect-timeout", "12", "--max-time", "180",
            "--max-filesize", str(length), "--range", f"{start}-{end}", "-D", str(headers),
            "--output", str(temporary), OFFICIAL_QWEN,
        ], capture_output=True)
        if status.returncode or not temporary.exists() or temporary.stat().st_size != length:
            raise RuntimeError(f"Official Qwen range {index} failed (curl {status.returncode}).")
        if f"content-range: bytes {start}-{end}/{SIZE}" not in headers.read_text(
            encoding="utf-8", errors="replace",
        ).lower():
            raise RuntimeError(f"Received incorrect offsets for range {index}.")
        temporary.rename(part)
        print(f"range {index} verified size={length}", flush=True)
        return part

    with ThreadPoolExecutor(max_workers=8) as pool:
        parts = list(pool.map(fetch_range, range((SIZE + CHUNK - 1) // CHUNK)))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name("model.safetensors.transfer.incomplete")
    digest = hashlib.sha256()
    with temporary.open("wb") as file:
        for part in parts:
            with part.open("rb") as source:
                for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    digest.update(block)
                    file.write(block)
    if temporary.stat().st_size != SIZE or digest.hexdigest() != EXPECTED_SHA:
        raise ValueError("Full Hugging Face pinned SHA-256 mismatch. No file installed.")
    os.link(temporary, output)
    temporary.unlink()
    print(f"VERIFIED bytes={SIZE} sha256={digest.hexdigest()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_root", type=Path)
    fetch(parser.parse_args().project_root)
