"""Verify downloaded upstream files without loading a model or allocating GPU memory."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path


def verify(root: Path) -> dict:
    manifest = json.loads((root / "upstream_manifest.json").read_text())
    upstream = root / "upstream"
    verified = []
    for entry in manifest["files"]:
        path = upstream / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["size"]:
            raise ValueError(f"Missing or incomplete file: {path}")
        if entry["sha256"]:
            print(f"Checking SHA-256: {entry['path']}", flush=True)
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != entry["sha256"]:
                raise ValueError(f"Checksum mismatch: {path}")
        verified.append(entry["path"])
    config = json.loads((upstream / "text_encoder/config.json").read_text())
    index = json.loads(
        (upstream / "text_encoder/model.safetensors.index.json").read_text()
    )
    embedding_key = "embed_tokens.weight"
    embedding_file = upstream / "text_encoder" / index["weight_map"][embedding_key]
    with embedding_file.open("rb") as stream:
        raw_size = stream.read(8)
        if len(raw_size) != 8:
            raise ValueError("Truncated safetensors header")
        header_size = struct.unpack("<Q", raw_size)[0]
        if header_size > 100_000_000:
            raise ValueError("Unexpected safetensors header size")
        header = json.loads(stream.read(header_size))
    shape = header[embedding_key]["shape"]
    expected = [config["vocab_size"], config["hidden_size"]]
    if shape != expected or expected[0] != 256000:
        raise ValueError(
            f"Full Gemma vocabulary mismatch: {shape}, expected {expected}"
        )
    return {
        "repo_id": manifest["repo_id"],
        "revision": manifest["revision"],
        "verified_file_count": len(verified),
        "sha256_verified": True,
        "embedding_shape": shape,
        "total_bytes": sum(entry["size"] for entry in manifest["files"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = verify(args.root.expanduser().resolve())
    rendered = json.dumps(report, indent=2) + "\n"
    if args.report:
        args.report.write_text(rendered)
    print(rendered)


if __name__ == "__main__":
    main()
