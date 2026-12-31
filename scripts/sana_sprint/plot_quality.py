"""Create scientific comparison panels from unmodified reference and variant images."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.recipe.read_text())
    prompts = json.loads(Path(cfg["prompts"]).read_text())
    names = ["reference"] + [v["name"] for v in cfg["variants"]]
    labels = [
        "PyTorch FP32",
        "MLX FP16 / G BF16",
        "DiT q4 / G BF16",
        "DiT q4 / G q8",
        "DiT q4 / G q4",
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in cfg["seeds"]:
        for start in (0, 5):
            fig, axes = plt.subplots(5, 5, figsize=(12.5, 12.5), dpi=120)
            for row, item in enumerate(prompts[start : start + 5]):
                for col, name in enumerate(names):
                    axis = axes[row, col]
                    with Image.open(
                        args.root
                        / "evaluation-v1"
                        / name
                        / f"image-{item['id']}-{seed}.png"
                    ) as im:
                        axis.imshow(im)
                    axis.set_xticks([])
                    axis.set_yticks([])
                    if row == 0:
                        axis.set_title(labels[col], fontsize=10)
                    if col == 0:
                        axis.set_ylabel(item["category"], fontsize=10)
            fig.suptitle(
                f"SANA-Sprint 1024px, 2 steps, shared noise, seed {seed}", fontsize=13
            )
            fig.tight_layout(rect=(0, 0.0, 1, 0.97), pad=0.4)
            path = args.output / f"quality-seed-{seed}-rows-{start}.png"
            fig.savefig(path)
            plt.close(fig)
            print(path)


if __name__ == "__main__":
    main()
