"""Offline precision evaluation orchestrator. All large artifacts stay under --root."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--reference-python", type=Path, required=True)
    p.add_argument(
        "--recipe", type=Path, default=Path("recipes/sana_sprint/evaluation_v1.json")
    )
    p.add_argument("--reuse-validated", action="store_true")
    a = p.parse_args()
    root = a.root.resolve()
    recipe = json.loads(a.recipe.read_text())
    if (
        json.loads((root / "upstream_manifest.json").read_text())["revision"]
        != recipe["source_revision"]
    ):
        raise ValueError("Source revision differs from the evaluation recipe")
    results = Path("benchmarks/results/sana_sprint/evaluation-v1")
    results.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(Path("src").resolve()),
    )

    def run(label, python, args):
        print(f"=== {label} ===", flush=True)
        with (results / f"{label}.log").open("w") as log:
            child = subprocess.Popen(
                [str(python), "-u", *map(str, args)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            for line in child.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = child.wait()
        if code:
            raise RuntimeError(f"{label} failed with {code}; see {results / label}")

    for dtype in ["float32", "float16"]:
        target = root / ("mlx-fp32" if dtype == "float32" else "mlx-fp16")
        if not (target / "conversion_config.json").is_file():
            run(
                f"convert-{dtype}",
                sys.executable,
                [
                    "-m",
                    "mlx_ports.models.sana_sprint.convert",
                    "--source",
                    root / "upstream",
                    "--output",
                    target,
                    "--dtype",
                    dtype,
                    "--bits",
                    "0",
                ],
            )
    if not (
        a.reuse_validated
        and (results / "port_fp32.json").is_file()
        and json.loads((results / "port_fp32.json").read_text())["passed"]
    ):
        run(
            "verify-port-fp32",
            a.reference_python,
            [
                "scripts/sana_sprint/verify_port.py",
                "--repo",
                root / "upstream",
                "--mlx",
                root / "mlx-fp32",
                "--report",
                results / "port_fp32.json",
            ],
        )
    if not (root / "evaluation-v1/reference/metadata.json").is_file():
        run(
            "upstream-reference",
            a.reference_python,
            ["scripts/sana_sprint/reference.py", "--root", root, "--recipe", a.recipe],
        )
    for bits in [8, 4]:
        target = root / f"gemma-q{bits}-e{bits}"
        if not (target / "gemma.json").is_file():
            run(
                f"convert-gemma-q{bits}",
                sys.executable,
                [
                    "-m",
                    "mlx_ports.models.sana_sprint.convert_gemma",
                    "--source",
                    root / "upstream",
                    "--output",
                    target,
                    "--bits",
                    bits,
                    "--embed-bits",
                    bits,
                    "--group-size",
                    recipe["group_size"],
                ],
            )
    evaluation_args = [
        "scripts/sana_sprint/evaluate.py",
        "--root",
        root,
        "--recipe",
        a.recipe,
        "--results",
        results,
    ]
    if a.reuse_validated and (results / "numerical_current.json").is_file():
        evaluation_args.append("--reuse-numerical")
    active = subprocess.run(
        ["pgrep", "-fl", "python.*scripts/sana_sprint/evaluate.py"],
        capture_output=True,
        text=True,
    )
    if active.returncode == 0:
        raise RuntimeError(f"An evaluation process is still active: {active.stdout}")
    run("evaluate", sys.executable, evaluation_args)
    run(
        "upstream-benchmark",
        a.reference_python,
        [
            "scripts/sana_sprint/benchmark_upstream.py",
            "--root",
            root,
            "--recipe",
            a.recipe,
            "--report",
            results / "upstream_benchmark.json",
        ],
    )
    run(
        "summarize",
        sys.executable,
        ["scripts/sana_sprint/summarize.py", "--results", results],
    )
    print("All evaluation stages completed.", flush=True)


if __name__ == "__main__":
    main()
