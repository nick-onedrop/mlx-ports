"""SANA-Sprint-specific command options and generation handler."""

from pathlib import Path


def register_commands(commands):
    generate = commands.add_parser(
        "generate",
        help="Generate with local SANA-Sprint and full-vocabulary Gemma weights",
    )
    generate.add_argument(
        "--model",
        required=True,
        help="Local release directory or Hugging Face repository ID",
    )
    generate.add_argument(
        "--text-encoder",
        type=Path,
        help="Separate local Gemma directory for the development artifact layout",
    )
    generate.add_argument("--revision")
    generate.add_argument("--cache-dir", type=Path)
    generate.add_argument("--local-files-only", action="store_true")
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--width", type=int, default=1024)
    generate.add_argument("--height", type=int, default=1024)
    generate.add_argument("--steps", type=int, default=2)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--guidance", type=float, default=4.5)
    generate.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
    generate.add_argument("--output", type=Path, required=True)
    generate.set_defaults(handler=generate_image)


def generate_image(args):
    from .pipeline import SanaPipeline

    if args.text_encoder is not None:
        pipe = SanaPipeline(
            args.model,
            text_encoder_directory=args.text_encoder,
            attention_impl=args.attention,
        )
    else:
        from mlx_ports import load

        pipe = load(
            args.model,
            revision=args.revision,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            attention_impl=args.attention,
        )
    image = pipe.generate(
        args.prompt,
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
        seed=args.seed,
        guidance_scale=args.guidance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(f"Saved {image.width}x{image.height} image to {args.output}")
