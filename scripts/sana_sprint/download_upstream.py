"""Download the pinned original checkpoint into an explicitly selected external root."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

REPO = "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers"
REVISION = "aa76e7f4f4928f378716b6716a2130fba3caf5b1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(root / ".hf")
    os.environ["HF_HUB_CACHE"] = str(root / ".hf" / "hub")
    os.environ["HF_XET_CACHE"] = str(root / ".hf" / "xet")
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True)
    manifest = {
        "repo_id": REPO,
        "revision": info.sha,
        "files": [
            {
                "path": f.rfilename,
                "size": f.size,
                "sha256": getattr(f.lfs, "sha256", None),
            }
            for f in info.siblings
        ],
    }
    missing_bytes = sum(
        f.size or 0
        for f in info.siblings
        if not (root / "upstream" / f.rfilename).is_file()
        or (root / "upstream" / f.rfilename).stat().st_size != f.size
    )
    if shutil.disk_usage(root).free < missing_bytes + 512 * 1024**2:
        raise RuntimeError(
            "Insufficient free space on the selected volume for the remaining download"
        )
    (root / "upstream_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Downloading {sum(f.size or 0 for f in info.siblings):,} bytes to {root / 'upstream'}",
        flush=True,
    )
    snapshot_download(
        REPO, revision=REVISION, local_dir=root / "upstream", max_workers=2
    )
    for item in manifest["files"]:
        path = root / "upstream" / item["path"]
        if not path.is_file() or path.stat().st_size != item["size"]:
            raise RuntimeError(f"Missing or incorrect size: {path}")
    print("All upstream files downloaded and file sizes verified.", flush=True)


if __name__ == "__main__":
    main()
