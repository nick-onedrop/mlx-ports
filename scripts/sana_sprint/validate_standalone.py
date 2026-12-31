"""Run the public local pipeline in the project's environment without PyTorch or Floyd imports."""

import argparse
import importlib.util
import json
from importlib.metadata import version
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if importlib.util.find_spec("torch") is not None:
        raise RuntimeError(
            "Standalone validation requires an environment without PyTorch"
        )
    from mlx_ports.models.sana_sprint.pipeline import SanaPipeline

    pipe = SanaPipeline(
        args.root / "mlx-fp16-dit-q4", text_encoder_directory=args.root / "upstream"
    )
    image = pipe.generate(
        "A quiet seaside town at sunset, warm light, detailed architecture", seed=42
    )
    if image.size != (1024, 1024) or image.mode != "RGB":
        raise AssertionError("Unexpected image dimensions or format")
    image.save(args.root / "outputs/standalone-full-vocab.png")
    report = {
        "passed": True,
        "torch_installed": False,
        "image_size": list(image.size),
        "vocab_size": pipe.text_encoder.model.cfg.vocab_size,
        "versions": {
            p: version(p)
            for p in ("mlx-ports", "mlx", "numpy", "transformers", "pillow")
        },
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
