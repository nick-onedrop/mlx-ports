"""Prepare a no-copy release tree and explicit upload file plan. No network writes."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

from mlx_ports.loader import MANIFEST, read_manifest, validate_local


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--recipe", type=Path, default=Path("recipes/sana_sprint/release_v1.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Read and independently verify all weight checksums",
    )
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.recipe.read_text())
    hf_owner_set = bool(cfg.get("repo_id"))
    if not hf_owner_set:
        cfg["repo_id"] = "pending-owner/" + cfg["repo_name"]
    # Local packaging needs only the standard library, not the inference runtime.
    repo_id = cfg["repo_id"]
    if (
        not re.fullmatch(r"[\w][\w.-]*/[\w][\w.-]{0,95}", repo_id, re.ASCII)
        or "--" in repo_id
        or ".." in repo_id
        or repo_id.endswith((".", "-", ".git"))
    ):
        raise ValueError("Use a valid Hugging Face owner/repository ID")
    root = args.root.expanduser().resolve()
    out = args.output.expanduser().resolve()
    if out == root or root in out.parents or out in root.parents:
        raise ValueError("Staging must be separate from the weight root")
    if (
        out.exists()
        and any(out.iterdir())
        and not (args.refresh and (out / ".mlx-ports-release-staging").is_file())
    ):
        raise ValueError(
            "Choose an empty staging directory or explicitly refresh an existing release stage"
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / ".mlx-ports-release-staging").write_text(
        "No-copy local release staging. Do not upload this marker.\n"
    )
    renderer = root / cfg["renderer"]
    gemma = root / cfg["text_encoder"]
    conversion = json.loads((renderer / "conversion_config.json").read_text())
    quant = json.loads((gemma / "gemma.json").read_text())
    if (
        conversion["source"]["revision"] != cfg["source_revision"]
        or quant["source"]["revision"] != cfg["source_revision"]
    ):
        raise ValueError("Component revisions differ from the release recipe")
    if (
        conversion["quantization"]["bits"] != 4
        or quant["bits"] != 8
        or quant["embed_bits"] != 8
        or quant["vocab_size"] != 256000
    ):
        raise ValueError(
            "Release recipe requires DiT q4 and full-vocabulary Gemma q8/e8"
        )
    known_hashes = {
        f"sana/{name}": value for name, value in conversion["weight_sha256"].items()
    }
    known_hashes["text_encoder/model.safetensors"] = quant["weight_sha256"]
    sources = {}
    for name in [
        "config.json",
        "conversion_config.json",
        "transformer.safetensors",
        "decoder.safetensors",
    ]:
        sources[f"sana/{name}"] = renderer / name
    for name in ["config.json", "gemma.json", "model.safetensors"]:
        sources[f"text_encoder/{name}"] = gemma / name
    for name in [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.model",
    ]:
        source = gemma / "tokenizer" / name
        if source.is_file():
            sources[f"text_encoder/tokenizer/{name}"] = source
    for name, source in sources.items():
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == ".safetensors":
            if target.is_symlink():
                if target.resolve() != source.resolve():
                    raise ValueError(f"Unexpected existing weight link: {target}")
            elif target.exists():
                raise ValueError(f"Refusing to overwrite a weight file: {target}")
            else:
                target.symlink_to(source.resolve())
        else:
            shutil.copyfile(source, target)
    for name in ["terms.md", "prohibited-use.md"]:
        dest = out / "licenses/gemma" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path("licenses/gemma") / name, dest)
    shutil.copyfile("licenses/sources.json", out / "licenses/sources.json")
    shutil.copyfile("LICENSE", out / "licenses/APACHE-2.0.txt")
    (out / "LICENSE").write_text("""Component terms for this model bundle

SANA-Sprint DiT and DC-AE decoder files are provided under the upstream Apache
License 2.0, reproduced in licenses/APACHE-2.0.txt. Preserve applicable notices.

Gemma text-encoder weights and tokenizer are provided under the Gemma Terms of
Use, reproduced in licenses/gemma/terms.md, including its section 3.2 restrictions
and the Gemma Prohibited Use Policy in licenses/gemma/prohibited-use.md. These
restrictions govern use and any further distribution of the Gemma components.
By using, reproducing, modifying or distributing these components, you agree
to the applicable Gemma agreement. No Apache-only license is granted for Gemma.

Additional code is distributed separately under the source project's Apache-2.0
license. Nothing here overrides the original component agreements.
""")
    notice = (
        Path("NOTICE")
        .read_text()
        .replace(
            "See licenses/model-license-review.md.",
            "See LICENSE and the included Gemma terms.",
        )
        + """\nGemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms\n\nSee MODIFICATIONS.md and per-file NOTICE sidecars for the MLX conversions.\n"""
    )
    (out / "NOTICE").write_text(notice)
    (out / "text_encoder/Notice").write_text(
        "Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms\n"
    )
    descriptions = {
        "sana/transformer.safetensors": "Converted to MLX layouts; transformer-block Linear weights quantized to 4bit affine, group size 64; other tensors FP16.",
        "sana/decoder.safetensors": "DC-AE decoder extracted, convolution weights converted to MLX layouts, stored FP16; encoder excluded.",
        "text_encoder/model.safetensors": "Gemma Linear and embedding matrices quantized by Nick One-Drop to 8bit affine, group size 64; full 256000 vocabulary retained; remaining parameters BF16.",
    }
    for name, description in descriptions.items():
        (out / (name + ".NOTICE")).write_text(
            f"Modified by Nick One-Drop from the upstream checkpoint at {cfg['source_revision']}.\n{description}\n"
        )
    (out / "MODIFICATIONS.md").write_text(
        "# Conversion modifications\n\n"
        + "\n".join(f"- `{n}`: {d}" for n, d in descriptions.items())
        + "\n\nTokenization assets are copied unchanged from the supplied upstream checkpoint. See component conversion records and licenses.\n"
    )
    github = cfg.get("github_url")
    if github:
        if not re.fullmatch(
            r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?", github
        ):
            raise ValueError("Use an HTTPS GitHub owner/repository URL")
        install = f"```bash\ngit clone {github}\ncd {github.rsplit('/', 1)[1].removesuffix('.git')}\nuv sync --locked\n```\n\nRun the Python example using `uv run python your_script.py`."
    else:
        install = "**Draft: the source GitHub installation URL must be supplied before publication.**"
    card = (
        Path(cfg["model_card"])
        .read_text()
        .replace("__REPO_ID__", cfg["repo_id"])
        .replace("__INSTALLATION__", install)
    )
    (out / "README.md").write_text(card)
    shutil.copyfile(
        "benchmarks/results/sana_sprint/evaluation-v1/evaluation.json",
        out / "benchmarks.json",
    )
    source_files = {str(p): digest(p) for p in Path("src").rglob("*.py")}
    conversion_ref = cfg.get("code_base_commit")
    code_commit = (
        subprocess.check_output(["git", "rev-parse", conversion_ref], text=True).strip()
        if conversion_ref else None
    )
    packaging_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (out / "conversion_config.json").write_text(
        json.dumps(
            {
                "source_revision": cfg["source_revision"],
                "conversion_code_base_commit": code_commit,
                "packaging_code_commit": packaging_commit,
                "conversion_provenance": cfg.get("conversion_provenance"),
                "runtime_source_sha256": source_files,
                "renderer": conversion,
                "text_encoder": quant,
            },
            indent=2,
        )
        + "\n"
    )
    files = {}
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name not in (MANIFEST, ".mlx-ports-release-staging"):
            name = path.relative_to(out).as_posix()
            files[name] = known_hashes[name] if name in known_hashes else digest(path)
    payload = {
        "format_version": 1,
        "model_type": "sana_sprint",
        "components": {"renderer": "sana", "text_encoder": "text_encoder"},
        "source_revision": cfg["source_revision"],
        "precision": {
            "dit_bits": 4,
            "gemma_bits": 8,
            "gemma_embedding_bits": 8,
            "group_size": 64,
            "vocab_size": 256000,
        },
        "files": files,
    }
    (out / MANIFEST).write_text(json.dumps(payload, indent=2) + "\n")
    validate_local(out, read_manifest(out / MANIFEST), verify_checksums=args.verify)
    all_paths = [MANIFEST, *files]
    plan = {
        "repo_id": cfg["repo_id"],
        "release_dir": str(out),
        "github_url": github,
        "files": [
            {
                "path_in_repo": name,
                "local_path": str((out / name).resolve()),
                "sha256": digest(out / name) if name == MANIFEST else files[name],
                "size": (out / name).stat().st_size,
            }
            for name in all_paths
        ],
        "publication_checks": {
            "github_url_set": bool(github),
            "hf_owner_set": hf_owner_set,
            "samples_present": all(
                (out / f"examples/{name}.png").is_file()
                for name in ["seaside", "fox", "library"]
            ),
            "checksums_verified": args.verify,
        },
        "weights_copied": False,
    }
    plan["total_bytes"] = sum(f["size"] for f in plan["files"])
    plan_path = out.parent / (out.name + "-upload-plan.json")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    print(
        json.dumps(
            {
                "release_dir": str(out),
                "plan": str(plan_path),
                "files": len(all_paths),
                "bytes": plan["total_bytes"],
                "checks": plan["publication_checks"],
                "weights_copied": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
