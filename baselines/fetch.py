"""Fetch unbundled author code for a baseline at its pinned revision."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
from urllib.error import URLError

from .adapters import prepare_adapter

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("DGMAE", "GraphACL", "HLCL", "PolyGCL"))
    args = parser.parse_args()
    path = ROOT / "configs/upstreams.json"
    spec = json.loads(path.read_text(encoding="utf-8"))[args.method]
    folder = ROOT / "baselines/vendor" / args.method
    base = spec["repository"].replace("https://github.com/", "https://raw.githubusercontent.com/")
    for dest, record in spec["source_files"].items():
        target = folder / dest
        if target.is_file():
            data = target.read_bytes()
        else:
            if "path" not in record:
                raise SystemExit(f"Place the matching author-provided file at {target.relative_to(ROOT)}")
            url = f"{base}/{spec['commit']}/{quote(record['path'])}"
            for attempt in range(3):
                try:
                    with urlopen(url, timeout=40) as response:
                        data = response.read()
                    break
                except (URLError, TimeoutError):
                    if attempt == 2:
                        raise
            if record["newline"] != "raw":
                data = data.replace(b"\r\n", b"\n")
                if record["newline"] == "crlf":
                    data = data.replace(b"\n", b"\r\n")
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"Source checksum mismatch: {dest}")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    prepare_adapter(args.method, folder)
    print(f"Verified {len(spec['source_files'])} author files for {args.method}")


if __name__ == "__main__":
    main()
