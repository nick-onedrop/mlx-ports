"""Local-only SANA-Sprint conversion, reusing Floyd's tensor mapping and quantization."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from .dcae_mlx import DCAEDecoder, DecoderConfig
from .dit_mlx import DiTConfig, SanaDiT, quantize_blocks
from .scheduler import INTERMEDIATE_TIMESTEPS, MAX_TIMESTEPS, SIGMA_DATA
from .weights import check_keys


def convert_transformer(weights: dict) -> dict:
    """diffusers state_dict → MLX 키. **이름은 그대로, conv의 모양만 바꾼다.**"""
    out = {}
    for key, value in weights.items():
        if key == "patch_embed.proj.weight" or key.endswith(
            ("ff.conv_inverted.weight", "ff.conv_point.weight")
        ):
            if value.shape[2:] != (1, 1):
                raise ValueError(f"{key}가 1x1 conv가 아니다: {value.shape}")
            value = value.reshape(value.shape[0], value.shape[1])
        elif key.endswith("ff.conv_depth.weight"):
            value = value.transpose(0, 2, 3, 1)  # (O, 1, kh, kw) → (O, kh, kw, 1)
        out[key] = value
    return out


def convert_decoder(weights: dict) -> dict:
    """`AutoencoderDC` state_dict → 디코더만, `decoder.`를 뗀 키. conv는 OHWI로."""
    out = {}
    for key, value in weights.items():
        if not key.startswith("decoder."):
            continue
        key = key[len("decoder.") :]
        if value.ndim == 4:
            if key.endswith(
                ("conv_out.conv_inverted.weight", "conv_out.conv_point.weight")
            ):
                if value.shape[2:] != (1, 1):
                    raise ValueError(f"{key}가 1x1 conv가 아니다: {value.shape}")
                value = value.reshape(value.shape[0], value.shape[1])
            else:
                value = value.transpose(0, 2, 3, 1)
        out[key] = value
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--bits", type=int, choices=(0, 4, 8), default=4)
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args(argv)
    source, output = (
        args.source.expanduser().resolve(),
        args.output.expanduser().resolve(),
    )
    if output == source or source in output.parents:
        raise ValueError("Output must be outside the upstream directory")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}")
    scheduler = json.loads((source / "scheduler/scheduler_config.json").read_text())
    if (
        scheduler.get("prediction_type") != "trigflow"
        or scheduler.get("sigma_data") != SIGMA_DATA
    ):
        raise ValueError(
            "Only the verified SANA-Sprint trigflow scheduler is supported"
        )
    dtype = getattr(mx, args.dtype)
    mx.set_default_device(mx.cpu)
    cfg = DiTConfig.from_dict(
        json.loads((source / "transformer/config.json").read_text())
    )
    vae_cfg = DecoderConfig.from_dict(
        json.loads((source / "vae/config.json").read_text())
    )
    raw = mx.load(str(source / "transformer/diffusion_pytorch_model.safetensors"))
    weights = {k: v.astype(dtype) for k, v in convert_transformer(raw).items()}
    dit = SanaDiT(cfg)
    check_keys(dit, weights)
    dit.update(tree_unflatten(list(weights.items())))
    if args.bits:
        quantize_blocks(dit, bits=args.bits, group_size=args.group_size)
    weights = dict(tree_flatten(dit.parameters()))
    output.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(output / "transformer.safetensors"), weights)
    del raw, weights, dit
    mx.clear_cache()
    raw = mx.load(str(source / "vae/diffusion_pytorch_model.safetensors"))
    weights = {k: v.astype(dtype) for k, v in convert_decoder(raw).items()}
    check_keys(DCAEDecoder(vae_cfg), weights)
    mx.save_safetensors(str(output / "decoder.safetensors"), weights)
    meta = {
        "transformer": cfg.to_dict(),
        "vae": vae_cfg.to_dict(),
        "dtype": args.dtype,
        "scheduler": {
            "sigma_data": SIGMA_DATA,
            "max_timesteps": MAX_TIMESTEPS,
            "intermediate_timesteps": INTERMEDIATE_TIMESTEPS,
            "prediction_type": "trigflow",
        },
    }
    if args.bits:
        meta["quant"] = {
            "bits": args.bits,
            "group_size": args.group_size,
            "scope": "transformer_blocks Linear",
            "device": "cpu",
        }
    manifest_path = source.parent / "upstream_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        meta["source"] = {"repo": manifest["repo_id"], "revision": manifest["revision"]}
    else:
        meta["source"] = {"revision": "unverified-local-source"}
    (output / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    checksums = {}
    for name in ("transformer.safetensors", "decoder.safetensors"):
        with (output / name).open("rb") as stream:
            checksums[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {
        "converted_at": datetime.now(timezone.utc).isoformat(),
        "mlx_version": version("mlx"),
        "python_version": platform.python_version(),
        "converter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source": meta["source"],
        "dtype": args.dtype,
        "quantization": meta.get("quant"),
        "weight_sha256": checksums,
    }
    (output / "conversion_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(f"Converted DiT and decoder: {output}", flush=True)


if __name__ == "__main__":
    main()
