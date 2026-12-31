"""Exercise the public release loader offline and generate reproducible Model Card samples."""

import argparse
import importlib.util
import json
from importlib.metadata import version
from pathlib import Path

from mlx_ports import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if importlib.util.find_spec("torch") is not None:
        raise RuntimeError(
            "Release smoke test requires the isolated runtime without PyTorch"
        )
    pipe = load(args.release, local_files_only=True)
    settings = []
    prompts = {
        "seaside": "A quiet seaside town at sunset, warm light, detailed architecture",
        "fox": "A red fox standing in snow beneath dark pine trees",
        "library": "A modern library with curved wooden shelves and soft natural light",
    }
    output = args.release / "examples"
    output.mkdir(exist_ok=True)
    for name, prompt in prompts.items():
        image = pipe.generate(
            prompt,
            width=1024,
            height=1024,
            num_inference_steps=2,
            guidance_scale=4.5,
            seed=42,
        )
        if image.size != (1024, 1024) or image.mode != "RGB":
            raise AssertionError("Unexpected release image")
        image.save(output / f"{name}.png")
        settings.append(
            {
                "file": f"{name}.png",
                "prompt": prompt,
                "seed": 42,
                "width": 1024,
                "height": 1024,
                "steps": 2,
                "guidance": 4.5,
                "rng": "MLX",
            }
        )
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    report = {
        "passed": True,
        "loader": "mlx_ports.load",
        "local_files_only": True,
        "torch_installed": False,
        "vocab_size": pipe.text_encoder.model.cfg.vocab_size,
        "gemma_bits": pipe.text_encoder.quantization["bits"],
        "dit_bits": pipe.renderer.meta["quant"]["bits"],
        "sample_count": len(settings),
        "versions": {p: version(p) for p in ["mlx-ports", "mlx", "transformers"]},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
