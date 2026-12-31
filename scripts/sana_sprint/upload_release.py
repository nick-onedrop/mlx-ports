"""Review an explicit no-copy file plan; upload only with --upload to a private model repo."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Explicitly create/use a PRIVATE repo and commit files; requires user authorization",
    )
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    print(
        json.dumps(
            {
                "repo_id": plan["repo_id"],
                "file_count": len(plan["files"]),
                "bytes": plan["total_bytes"],
                "publication_checks": plan["publication_checks"],
                "action": "private upload" if args.upload else "dry run",
            },
            indent=2,
        )
    )
    if not args.upload:
        return
    if not all(plan["publication_checks"].values()):
        raise ValueError("Release checks are incomplete")
    # Check every immutable planned byte before any external mutation.
    for file in plan["files"]:
        path = Path(file["local_path"])
        if path.stat().st_size != file["size"]:
            raise ValueError(f"File size changed: {file['path_in_repo']}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != file["sha256"]:
            raise ValueError(f"File checksum changed: {file['path_in_repo']}")
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_repo(plan["repo_id"], repo_type="model", private=True, exist_ok=True)
    if not api.repo_info(plan["repo_id"], repo_type="model").private:
        raise ValueError("Refusing to upload to a public repository")
    operations = [
        CommitOperationAdd(
            path_in_repo=f["path_in_repo"], path_or_fileobj=f["local_path"]
        )
        for f in plan["files"]
    ]
    result = api.create_commit(
        plan["repo_id"],
        repo_type="model",
        operations=operations,
        commit_message="Add MLX SANA-Sprint DiT4bit Gemma8bit release",
    )
    print(f"Uploaded to private repository commit: {result.oid}")
    print(
        "Clean-cache download/inference and final approval are required before public visibility."
    )


if __name__ == "__main__":
    main()
