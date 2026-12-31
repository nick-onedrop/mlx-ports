"""Convert full-vocabulary Gemma to an explicitly selected local artifact directory."""

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from .text_encoder import GemmaEncoder, quantize_gemma


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bits", type=int, choices=(4, 8), required=True)
    parser.add_argument("--embed-bits", type=int, choices=(4, 8), required=True)
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args(argv)
    source, output = (
        args.source.expanduser().resolve(),
        args.output.expanduser().resolve(),
    )
    if (
        source == output
        or source in output.parents
        or (output.exists() and any(output.iterdir()))
    ):
        raise ValueError("Choose a new empty output outside the source directory")
    mx.set_default_device(mx.cpu)
    encoder = GemmaEncoder(source)
    quantize_gemma(
        encoder.model,
        bits=args.bits,
        embed_bits=args.embed_bits,
        group_size=args.group_size,
    )
    output.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(
        str(output / "model.safetensors"),
        dict(tree_flatten(encoder.model.parameters())),
    )
    (output / "config.json").write_text(json.dumps(encoder.raw_config, indent=2) + "\n")
    shutil.copytree(source / "tokenizer", output / "tokenizer")
    manifest = json.loads((source.parent / "upstream_manifest.json").read_text())
    with (output / "model.safetensors").open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    meta = {
        "bits": args.bits,
        "embed_bits": args.embed_bits,
        "group_size": args.group_size,
        "mode": "affine",
        "device": "cpu",
        "dtype": "bfloat16",
        "vocab_size": 256000,
        "source": {"repo": manifest["repo_id"], "revision": manifest["revision"]},
        "mlx_version": version("mlx"),
        "converted_at": datetime.now(timezone.utc).isoformat(),
        "weight_sha256": checksum,
    }
    (output / "gemma.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Converted full-vocabulary Gemma: {output}", flush=True)


if __name__ == "__main__":
    main()
