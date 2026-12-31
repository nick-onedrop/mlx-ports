"""Load a local release or a pinned, selectively cached Hugging Face model bundle."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath

MANIFEST = "mlx_ports_model.json"


def read_manifest(path):
    payload = json.loads(Path(path).read_text())
    if payload.get("format_version") != 1 or payload.get("model_type") != "sana_sprint":
        raise ValueError("Unsupported mlx-ports model format or model type")
    if payload.get("components") != {
        "renderer": "sana",
        "text_encoder": "text_encoder",
    }:
        raise ValueError("Unsupported model component layout")
    files = payload.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Release file manifest is empty")
    required = {
        "sana/config.json",
        "sana/transformer.safetensors",
        "sana/decoder.safetensors",
        "text_encoder/config.json",
        "text_encoder/gemma.json",
        "text_encoder/model.safetensors",
        "text_encoder/tokenizer/tokenizer.json",
        "text_encoder/tokenizer/tokenizer_config.json",
    }
    if not required <= files.keys():
        raise ValueError("Release is missing required components")
    for name, digest in files.items():
        if not isinstance(name, str):
            raise ValueError("Release file paths must be strings")
        item = PurePosixPath(name)
        if (
            not isinstance(name, str)
            or item.is_absolute()
            or ".." in item.parts
            or "\\" in name
            or str(item) != name
            or name == MANIFEST
        ):
            raise ValueError("Invalid release-relative file path")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid SHA-256 in release manifest")
    return payload


def validate_local(root, manifest, *, verify_checksums=False):
    root = Path(root).resolve()
    for name, expected in manifest["files"].items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing release file: {name}")
        # Hub snapshots legitimately use symlinks into the Hub blob cache.
        if verify_checksums:
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"Checksum mismatch: {name}")


def _construct_pipeline(root, manifest, attention_impl):
    from .models.sana_sprint.pipeline import SanaPipeline

    return SanaPipeline(
        root / manifest["components"]["renderer"],
        text_encoder_directory=root / manifest["components"]["text_encoder"],
        attention_impl=attention_impl,
    )


def load(
    model,
    *,
    revision=None,
    cache_dir=None,
    local_files_only=False,
    verify_checksums=False,
    attention_impl="eager",
):
    """Load one model release from a local directory or Hugging Face repository ID.

    Use cache_dir to select the volume for Hub downloads. No remote Python code
    is executed. Repository branches are resolved once before downloading weights.
    """
    candidate = Path(model).expanduser()
    if candidate.is_dir():
        root = candidate.resolve()
        manifest = read_manifest(root / MANIFEST)
    elif isinstance(model, Path) or str(model).startswith(("/", "./", "../", "~")):
        raise FileNotFoundError(f"Local model directory does not exist: {model}")
    else:
        from huggingface_hub import hf_hub_download, snapshot_download
        from huggingface_hub.utils import validate_repo_id

        validate_repo_id(str(model))
        config_path = Path(
            hf_hub_download(
                str(model),
                MANIFEST,
                revision=revision,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
        )
        manifest = read_manifest(config_path)
        resolved_revision = config_path.parent.name
        if not re.fullmatch(r"[0-9a-f]{40}", resolved_revision):
            raise ValueError(
                "Could not resolve the Hub snapshot to an immutable commit"
            )
        root = Path(
            snapshot_download(
                str(model),
                revision=resolved_revision,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                allow_patterns=[MANIFEST, *manifest["files"]],
            )
        )
        if (root / MANIFEST).read_bytes() != config_path.read_bytes():
            raise ValueError("Model manifest changed while resolving the snapshot")
    validate_local(root, manifest, verify_checksums=verify_checksums)
    return _construct_pipeline(root, manifest, attention_impl)
