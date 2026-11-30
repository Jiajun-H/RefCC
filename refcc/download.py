"""Fetch the exact six-dataset inputs from their pinned public sources."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(item):
    relative, record = item
    path = ROOT / "data/raw" / relative
    expected = record["sha256"]
    if path.exists():
        if digest(path) != expected:
            raise ValueError(f"Existing file has a different checksum: {relative}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".download")
    for attempt in range(3):
        try:
            with urlopen(record["url"], timeout=90) as response, partial.open("wb") as output:
                while block := response.read(1024 * 1024):
                    output.write(block)
            if digest(partial) != expected:
                raise ValueError(f"Download checksum mismatch: {relative}")
            partial.replace(path)
            return
        except (OSError, HTTPException, ValueError):
            partial.unlink(missing_ok=True)
            if attempt == 2:
                raise


def main():
    sources = json.loads((ROOT / "data/sources.json").read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(fetch, sources.items()):
            pass
    print(f"Verified {len(sources)} public dataset inputs")


if __name__ == "__main__":
    main()
