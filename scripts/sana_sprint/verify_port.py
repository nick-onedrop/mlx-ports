"""diffusers(torch)와 MLX 포팅을 대조한다. **블록 단위 → 샘플링 루프 전체** 순서다.

    python verify.py                                   # fp32 산출물로 (구현이 같은가)
    python verify.py --mlx models/sana-sprint-0.6b-fp16  # 배포 정밀도로 (얼마나 흔들리나)

1. **블록 대조.** torch DiT(CPU fp32)가 **각 블록에 실제로 넣은 입력**을 MLX 블록에 그대로
   넣고 출력을 본다. 포팅에서 틀리는 자리는 값이 죽지 않으므로(qk_norm을 헤드별로 걸거나,
   GLU의 절반을 뒤바꾸거나) 처음 어긋난 블록이 원인을 가리킨다.

   **블록을 이어 달린 결과(chained)는 판정에 쓰지 않는다.** 선형 attention에는 불연속점이
   있다 — ReLU 경계에 걸린 q 때문에 어떤 (토큰, 헤드)의 분모가 1e-7이냐 0이냐가 갈리고,
   그 헤드 출력이 O(1)이냐 0이냐로 뒤집힌다. 실측(0.6B, 난수 입력): 블록 6까지 상대오차
   5e-7이던 것이 블록 7에서 5.6e-3으로 튀는데, **torch 블록 7에 torch 입력 + 1e-4 노이즈를
   넣어도 똑같이 튄다**(최대오차 4.12, 118만 원소 중 440개). 그래서 chained는 `(정보)`로만
   찍고, 판정은 블록별 격리 대조와 아래 파이프라인 대조로 한다.
2. **파이프라인 대조.** 실제 `SanaSprintPipeline`을 `output_type="latent"`로 돌리고, MLX
   샘플러에는 **torch CPU 생성기에서 같은 순서로 뽑은 노이즈 셋**(초기 latent, 스텝 1, 2)을
   넣는다. 스케줄러 식·timestep 목록·guidance 스케일까지 한 번에 검사된다 — 우리가
   재구현한 torch 루프가 아니라 **diffusers 자신과** 맞추는 것이다.

3. **DC-AE 디코더 대조.** 입력은 난수가 아니라 2에서 diffusers가 실제로 만든 latent다.
   (a) 블록 격리 — torch 디코더가 각 블록에 넣은 입력을 MLX 블록에 넣는다(DiT와 같은 규칙).
   (b) 디코더만 — 같은 torch latent를 양쪽 디코더에 넣고 [-1, 1] 이미지를 본다.
   (c) 처음부터 끝까지 — MLX DiT의 latent를 MLX 디코더에 넣은 uint8 그림을 diffusers 그림과
   PSNR로 본다. 앱이 실제로 그리는 경로다.

torch·diffusers가 필요하다. `viz_mac/.venv`에 둘 다 있다.

    ../viz_mac/.venv/bin/python verify.py
"""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_ports.models.sana_sprint.dcae_mlx import to_uint8
from mlx_ports.models.sana_sprint.renderer import SanaRenderer
from mlx_ports.models.sana_sprint.scheduler import sample, timesteps

_HERE = Path(__file__).resolve().parent
DEFAULT_REPO = "unused-local-source-required"


def snapshot(repo):
    path = Path(repo)
    if not path.is_dir():
        raise ValueError("Local upstream directory required")
    return path


def load_dit(path):
    return SanaRenderer(path).dit


def load_decoder(path):
    return SanaRenderer(path).decoder


#: fp32끼리 맞췄을 때 통과로 볼 상대 오차(최대 절대오차 / 기준의 최대 절댓값).
FP32_TOLERANCE = 2e-4
#: bf16/fp16 산출물. 여기서 보는 것은 "같은가"가 아니라 "얼마나 흔들리나"다.
HALF_TOLERANCE = 5e-2

#: **속도 최적화 전 fp16 구현의 수치**(2026-11-06, M2 Max, 기본 인자: 1024px 2스텝 96토큰 시드 0
#: guidance 4.5). diffusers bf16 기준선(허용 1.16e-1, 하한 35.8dB)은 지금 구현보다 두 배 느슨해서,
#: 최적화가 fp16 오차를 두 배로 키워도 통과한다. 그래서 이 값보다 **뚜렷하게** 나빠지면 실패로 본다 —
#: 상대오차는 ×1.25, PSNR은 −2dB까지. 연산 순서가 바뀌면 fp16 반올림이 조금씩 움직이므로 같기를
#: 요구하지는 않는다. 기본 인자가 아니면 값이 달라지므로 정보로만 찍는다.
FP16_REFERENCE = {"latent": 5.545e-2, "decode": 8.201e-3, "psnr": 49.97}
FP16_REFERENCE_ARGS = {
    "size": 1024,
    "steps": 2,
    "cond_len": 96,
    "seed": 0,
    "guidance": 4.5,
}
FP16_REL_SLACK, FP16_PSNR_SLACK = 1.25, 2.0

#: verify가 잰 fp16 판정용 값. `main`이 끝에서 `FP16_REFERENCE`와 맞춘다.
MEASURED: dict[str, float] = {}
RECORDS = []


def check_fp16_reference(args) -> bool:
    """`FP16_REFERENCE` 게이트. 재지 않은 항목(--skip-*)은 건너뛴다."""
    strict = all(
        getattr(args, key) == value for key, value in FP16_REFERENCE_ARGS.items()
    )
    print(f"  최적화 전 fp16 대비{'' if strict else ' (정보 — 기본 인자가 아니다)'}")
    ok = True
    for key, label in (("latent", "최종 latent 상대"), ("decode", "디코더 출력 상대")):
        if key in MEASURED:
            limit = FP16_REFERENCE[key] * FP16_REL_SLACK
            good = MEASURED[key] <= limit
            ok &= good
            print(
                f"  {'OK ' if good else '  ★'} {label:22s} {MEASURED[key]:.3e}  "
                f"(전 {FP16_REFERENCE[key]:.3e}, 허용 {limit:.3e})"
            )
    if "psnr" in MEASURED:
        floor = FP16_REFERENCE["psnr"] - FP16_PSNR_SLACK
        good = MEASURED["psnr"] >= floor
        ok &= good
        print(
            f"  {'OK ' if good else '  ★'} {'끝까지 uint8 PSNR':22s} {MEASURED['psnr']:.2f}dB  "
            f"(전 {FP16_REFERENCE['psnr']:.2f}dB, 하한 {floor:.2f}dB)"
        )
    return ok or not strict


def compare(name: str, a: np.ndarray, b: np.ndarray, tolerance: float) -> bool:
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    scale = max(float(np.abs(a).max()), 1e-12)
    abs_err = float(np.abs(a - b).max())
    rel = abs_err / scale
    cos = float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
    ok = rel <= tolerance
    RECORDS.append(
        {
            "name": name,
            "max_abs_error": abs_err,
            "relative_max_error": rel,
            "cosine": cos,
            "passed": bool(ok),
        }
    )
    print(
        f"  {'OK ' if ok else '  ★'} {name:26s} 최대오차 {abs_err:10.3e}  "
        f"상대 {rel:9.3e}  코사인 {cos:.8f}"
    )
    return ok


def compare_quiet(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    rel = float(np.abs(a - b).max()) / max(float(np.abs(a).max()), 1e-12)
    return rel, float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def nchw_to_nhwc(t) -> np.ndarray:
    return t.detach().float().cpu().numpy().transpose(0, 2, 3, 1)


def torch_noises(seed: int, shape: tuple[int, ...], steps: int):
    """diffusers 파이프라인이 CPU 생성기에서 뽑는 순서 그대로: 초기 latent, 스텝마다 하나."""
    import torch

    generator = torch.Generator("cpu").manual_seed(seed)
    latent = torch.randn(shape, generator=generator, dtype=torch.float32)
    noises = [
        torch.randn(shape, generator=generator, dtype=torch.float32)
        for _ in range(steps)
    ]
    return latent, noises


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)


def to_image(pipe, decoded) -> np.ndarray:
    """diffusers의 [-1, 1] 디코드 → uint8. `viz_server` Renderer와 같은 반올림."""
    image = np.asarray(
        pipe.image_processor.postprocess(decoded.float(), output_type="np")[0]
    )
    return (image.clip(0, 1) * 255).round().astype(np.uint8)


def verify_decoder(
    pipe,
    decoder,
    torch_latent,
    mlx_latent,
    tolerance: float,
    *,
    half_pipe=None,
    half_latent=None,
) -> bool:
    """모듈 docstring의 3. `torch_latent`는 NCHW torch, `mlx_latent`는 NHWC MLX (둘 다 x0/σ_d).

    반정밀도면 `half_pipe`(같은 dtype의 diffusers)가 기준선이다 — 디코더 출력은 같은 latent를
    그 dtype으로 디코드한 오차의 1.5배, 그림은 그 dtype의 diffusers 그림 PSNR - 1dB까지 허용한다.
    실측(0.6B bf16, fp32 대비 그림): diffusers CPU 36.5dB / MPS 41.4dB, MLX 39.3dB.
    """
    import torch

    vae = pipe.vae.eval()
    scaling = vae.config.scaling_factor
    z = torch_latent.float() / scaling
    blocks = [block for stage in reversed(vae.decoder.up_blocks) for block in stage]
    mlx_blocks = [block for stage in reversed(decoder.up_blocks) for block in stage]
    inputs, outputs = [], []
    hooks = [
        b.register_forward_pre_hook(lambda _m, i: inputs.append(i[0].detach()))
        for b in blocks
    ]
    hooks += [
        b.register_forward_hook(lambda _m, _i, o: outputs.append(o.detach()))
        for b in blocks
    ]
    print(
        f"  DC-AE 디코더 ({len(blocks)}블록, 입력 = diffusers가 만든 latent / {scaling})"
    )
    with torch.no_grad():
        want = vae.decode(z, return_dict=False)[0]
    for hook in hooks:
        hook.remove()

    ok = True
    dtype = decoder.conv_in.weight.dtype
    for index, (block, given, expected) in enumerate(
        zip(mlx_blocks, inputs, outputs, strict=True)
    ):
        out = block(mx.array(nchw_to_nhwc(given)).astype(dtype))
        mx.eval(out)
        ok &= compare(
            f"디코더 블록 {index:2d} (격리) {type(block).__name__[:9]}",
            nchw_to_nhwc(expected),
            np.array(out.astype(mx.float32)),
            tolerance,
        )
        del out

    reference = to_image(pipe, want)
    decode_tolerance, min_psnr = tolerance, 40.0
    if half_pipe is not None:
        with torch.no_grad():
            half_vae = half_pipe.vae.eval()
            dtype_t = next(half_vae.parameters()).dtype
            same = half_vae.decode(z.to(dtype_t), return_dict=False)[0].float()
            whole = half_vae.decode(
                (half_latent / scaling).to(dtype_t), return_dict=False
            )[0]
        rel, _ = compare_quiet(nchw_to_nhwc(want), nchw_to_nhwc(same))
        base_psnr = psnr(reference, to_image(half_pipe, whole))
        decode_tolerance, min_psnr = max(tolerance, 1.5 * rel), base_psnr - 1.0
        print(
            f"  (기준선) diffusers 반정밀도 디코드 상대 {rel:.3e} → 허용 {decode_tolerance:.3e}; "
            f"그림 PSNR {base_psnr:.2f}dB → 하한 {min_psnr:.2f}dB"
        )

    image = decoder.decode(mx.array(nchw_to_nhwc(torch_latent)))
    mx.eval(image)
    got_image = np.array(image.astype(mx.float32))
    ok &= compare(
        "디코더 출력 [-1,1] (같은 latent)",
        nchw_to_nhwc(want),
        got_image,
        decode_tolerance,
    )
    MEASURED["decode"] = compare_quiet(nchw_to_nhwc(want), got_image)[0]

    # 앱이 실제로 그리는 경로: MLX DiT의 latent → MLX 디코더 → uint8.
    ours = np.array(to_uint8(decoder.decode(mlx_latent)))[0]
    diff = np.abs(reference.astype(int) - ours.astype(int))
    value = psnr(reference, ours)
    MEASURED["psnr"] = value
    print(
        f"  {'OK ' if value >= min_psnr else '  ★'} 처음부터 끝까지 uint8      PSNR {value:6.2f}dB  "
        f"최대 픽셀차 {int(diff.max())}  평균 {diff.mean():.3f}  (하한 {min_psnr:.2f})"
    )
    return ok and value >= min_psnr


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser("sana_mac verify", description=__doc__.splitlines()[0])
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument(
        "--mlx", type=Path, default=_HERE / "models" / "sana-sprint-0.6b-fp32"
    )
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--cond-len", type=int, default=96)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--guidance", type=float, default=4.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tolerance", type=float, default=None)
    ap.add_argument("--skip-pipeline", action="store_true")
    ap.add_argument("--skip-decoder", action="store_true")
    args = ap.parse_args(argv)

    import torch
    from diffusers import DiffusionPipeline

    meta = json.loads((args.mlx / "config.json").read_text("utf-8"))
    half = meta["dtype"] != "float32"
    tolerance = args.tolerance or (HALF_TOLERANCE if half else FP32_TOLERANCE)
    print(
        f"검증 {args.mlx.name} ({meta['dtype']})  {args.size}px {args.steps}스텝 "
        f"조건부 {args.cond_len}토큰  허용 {tolerance:g}"
    )

    pipe = DiffusionPipeline.from_pretrained(
        str(snapshot(args.repo)),
        text_encoder=None,
        tokenizer=None,
        torch_dtype=torch.float32,
    )
    pipe.set_progress_bar_config(disable=True)
    reference = pipe.transformer.eval()
    ported = load_dit(args.mlx)

    side = args.size // 32
    rng = np.random.default_rng(args.seed)
    cond = rng.normal(
        size=(1, args.cond_len, reference.config.caption_channels)
    ).astype(np.float32)
    latent = rng.normal(size=(1, reference.config.in_channels, side, side)).astype(
        np.float32
    )
    tau = float(
        np.sin(timesteps(args.steps)[0])
        / (np.cos(timesteps(args.steps)[0]) + np.sin(timesteps(args.steps)[0]))
    )
    guidance = args.guidance * reference.config.guidance_embeds_scale

    # ── 1. 블록 대조 ────────────────────────────────────────────────────────
    captured, inputs = [], []
    hooks = [
        block.register_forward_hook(lambda _m, _i, out: captured.append(out.detach()))
        for block in reference.transformer_blocks
    ]
    # 블록 입력: (hidden, attention_mask, context, context_mask, timestep, height, width)
    hooks += [
        block.register_forward_pre_hook(lambda _m, i: inputs.append(i))
        for block in reference.transformer_blocks
    ]
    with torch.no_grad():
        want = reference(
            torch.from_numpy(latent),
            encoder_hidden_states=torch.from_numpy(cond),
            timestep=torch.tensor([tau]),
            guidance=torch.tensor([guidance]),
            encoder_attention_mask=torch.ones(1, args.cond_len),
            return_dict=False,
        )[0]
    for hook in hooks:
        hook.remove()
    mlx_capture: list = []
    got = ported(
        mx.array(latent.transpose(0, 2, 3, 1)),
        mx.array(cond),
        mx.array([tau], dtype=mx.float32),
        mx.array([guidance], dtype=mx.float32),
        capture=mlx_capture,
    )
    mx.eval(got)

    ok = True
    for index, (block, given, expected) in enumerate(
        zip(ported.transformer_blocks, inputs, captured, strict=True)
    ):
        hidden, _, context, _, timestep, height, width = given
        out = block(
            mx.array(hidden.numpy()).astype(mx.float32),
            mx.array(context.numpy()),
            mx.array(timestep.numpy()),
            height,
            width,
        )
        ok &= compare(
            f"블록 {index:2d} (격리)",
            expected.numpy(),
            np.array(out.astype(mx.float32)),
            tolerance,
        )
    chained = [
        compare_quiet(a.numpy(), np.array(b.astype(mx.float32)))
        for a, b in zip(captured, mlx_capture, strict=True)
    ]
    worst = int(np.argmax([rel for rel, _ in chained]))
    print(
        f"  (정보) chained 최악 블록 {worst}: 상대 {chained[worst][0]:.3e} "
        f"코사인 {chained[worst][1]:.8f}"
    )
    rel, cos = compare_quiet(nchw_to_nhwc(want), np.array(got.astype(mx.float32)))
    print(f"  (정보) chained DiT 출력: 상대 {rel:.3e} 코사인 {cos:.8f}")

    # ── 2. 파이프라인 대조 ──────────────────────────────────────────────────
    if not args.skip_pipeline:
        print(f"  파이프라인 (diffusers SanaSprintPipeline, 시드 {args.seed})")
        shape = (1, reference.config.in_channels, side, side)
        with torch.no_grad():
            want = pipe(
                prompt=None,
                prompt_embeds=torch.from_numpy(cond),
                prompt_attention_mask=torch.ones(1, args.cond_len, dtype=torch.long),
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                height=args.size,
                width=args.size,
                use_resolution_binning=False,
                generator=torch.Generator("cpu").manual_seed(args.seed),
                output_type="latent",
                return_dict=False,
            )[0]
        start, noises = torch_noises(args.seed, shape, args.steps)
        got = sample(
            ported,
            mx.array(cond),
            mx.array(nchw_to_nhwc(start)),
            steps=args.steps,
            guidance=args.guidance,
            noises=[mx.array(nchw_to_nhwc(n)) for n in noises],
        )
        mx.eval(got)
        final_tolerance = tolerance
        half_pipe = base = None
        if half:
            # **반정밀도의 기준선은 diffusers 자신이다.** 같은 dtype으로 돌린 diffusers가
            # fp32에서 얼마나 벗어나는지 재고, MLX가 그보다 크게 나쁘지 않은지를 본다.
            # 실측(0.6B bf16): diffusers CPU 7.7e-2 / MPS 7.9e-2, MLX 6.2e-2.
            #
            # **기준선은 언제나 diffusers bf16이다** — 산출물이 fp16이어도 그렇다. 서버(viz_server,
            # viz_mac의 torch 경로)가 실제로 bf16으로 그리므로 "배포 중인 것보다 나쁘지 않은가"를
            # 묻는 것이다. torch CPU의 fp16 conv는 느리기도 하다.
            dtype = torch.bfloat16
            half_pipe = DiffusionPipeline.from_pretrained(
                str(snapshot(args.repo)),
                text_encoder=None,
                tokenizer=None,
                torch_dtype=dtype,
            )
            half_pipe.set_progress_bar_config(disable=True)
            with torch.no_grad():
                base = half_pipe(
                    prompt=None,
                    prompt_embeds=torch.from_numpy(cond).to(dtype),
                    prompt_attention_mask=torch.ones(
                        1, args.cond_len, dtype=torch.long
                    ),
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance,
                    height=args.size,
                    width=args.size,
                    use_resolution_binning=False,
                    generator=torch.Generator("cpu").manual_seed(args.seed),
                    output_type="latent",
                    return_dict=False,
                )[0]
            base_rel, base_cos = compare_quiet(nchw_to_nhwc(want), nchw_to_nhwc(base))
            final_tolerance = max(tolerance, 1.5 * base_rel)
            print(
                f"  (기준선) diffusers bfloat16 vs fp32: 상대 {base_rel:.3e} "
                f"코사인 {base_cos:.8f} → 허용 {final_tolerance:.3e}"
            )
        ok &= compare(
            "최종 latent (x0/σ_d)", nchw_to_nhwc(want), np.array(got), final_tolerance
        )
        MEASURED["latent"] = compare_quiet(nchw_to_nhwc(want), np.array(got))[0]

        if not args.skip_decoder:
            ok &= verify_decoder(
                pipe,
                load_decoder(args.mlx),
                want,
                got,
                tolerance,
                half_pipe=half_pipe,
                half_latent=base,
            )

    if meta["dtype"] == "float16" and not (meta.get("quant") or {}).get("bits"):
        ok &= check_fp16_reference(args)

    args.report.write_text(
        json.dumps(
            {
                "passed": bool(ok),
                "comparisons": RECORDS,
                "measurements": MEASURED,
                "framework": "CPU PyTorch FP32 vs MLX",
                "versions": {
                    p: version(p) for p in ["torch", "diffusers", "transformers", "mlx"]
                },
                "python": platform.python_version(),
            },
            indent=2,
        )
        + "\n"
    )
    print("통과" if ok else "★ 어긋난 지점이 있다 — 위에서 처음 ★가 붙은 줄이 원인이다")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
