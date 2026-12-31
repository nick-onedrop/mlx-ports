"""Create offline PyTorch reference outputs and shared noise for the evaluation suite."""

import argparse
import gc
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from diffusers import SanaSprintPipeline
from transformers import AutoTokenizer, Gemma2Model

from mlx_ports.models.sana_sprint.prompt import prepare_prompt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--recipe", type=Path, required=True)
    a = ap.parse_args()
    cfg = json.loads(a.recipe.read_text())
    prompts = json.loads(Path(cfg["prompts"]).read_text())
    target = a.root / "evaluation-v1" / "reference"
    target.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        str(a.root / "upstream/tokenizer"), local_files_only=True
    )
    torch.set_num_threads(8)
    for dtype, label in [(torch.float32, "fp32"), (torch.bfloat16, "bf16")]:
        print(f"PyTorch Gemma {label} CPU", flush=True)
        model = Gemma2Model.from_pretrained(
            str(a.root / "upstream/text_encoder"),
            dtype=dtype,
            attn_implementation="eager",
            local_files_only=True,
        ).eval()
        for item in prompts:
            ids, mask, select = prepare_prompt(tokenizer, item["prompt"])
            with torch.no_grad():
                hidden = model(
                    torch.from_numpy(ids), attention_mask=torch.from_numpy(mask)
                ).last_hidden_state
            cond = (
                hidden[:, select][:, np.flatnonzero(mask[:, select][0]).tolist()]
                .float()
                .numpy()
            )
            np.save(target / f"cond-{label}-{item['id']}.npy", cond)
        del model
        gc.collect()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"PyTorch diffusion FP32 {device}", flush=True)
    pipe = SanaSprintPipeline.from_pretrained(
        str(a.root / "upstream"),
        text_encoder=None,
        tokenizer=None,
        torch_dtype=torch.float32,
        local_files_only=True,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    for item in prompts:
        cond = torch.from_numpy(np.load(target / f"cond-fp32-{item['id']}.npy")).to(
            device
        )
        for seed in cfg["seeds"]:
            generator = torch.Generator("cpu").manual_seed(seed)
            shape = (1, 32, cfg["resolution"] // 32, cfg["resolution"] // 32)
            start = torch.randn(shape, generator=generator)
            noises = [
                torch.randn(shape, generator=generator) for _ in range(cfg["steps"])
            ]
            # The actual upstream pipeline draws its own identical noise sequence, starting at the same CPU seed.
            with torch.no_grad():
                latent = pipe(
                    prompt=None,
                    prompt_embeds=cond,
                    prompt_attention_mask=torch.ones(
                        cond.shape[:2], device=device, dtype=torch.long
                    ),
                    height=cfg["resolution"],
                    width=cfg["resolution"],
                    num_inference_steps=cfg["steps"],
                    guidance_scale=cfg["guidance"],
                    use_resolution_binning=False,
                    generator=torch.Generator("cpu").manual_seed(seed),
                    output_type="latent",
                    return_dict=False,
                )[0]
                decoded = pipe.vae.decode(
                    latent / pipe.vae.config.scaling_factor, return_dict=False
                )[0]
            image = (
                (
                    pipe.image_processor.postprocess(decoded, output_type="np")[0].clip(
                        0, 1
                    )
                    * 255
                )
                .round()
                .astype(np.uint8)
            )
            from PIL import Image

            Image.fromarray(image).save(target / f"image-{item['id']}-{seed}.png")

            def nhwc(x):
                return x.detach().float().cpu().numpy().transpose(0, 2, 3, 1)

            np.savez(
                target / f"case-{item['id']}-{seed}.npz",
                start=nhwc(start),
                noises=np.stack([nhwc(x) for x in noises]),
                latent=nhwc(latent),
                decoded=nhwc(decoded),
            )
            print(f"Reference {item['id']} seed {seed}", flush=True)
    (target / "metadata.json").write_text(
        json.dumps(
            {
                "device": device,
                "dtype": "float32",
                "gemma_attention": "eager",
                "versions": {
                    p: version(p)
                    for p in ["torch", "diffusers", "transformers", "numpy"]
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
