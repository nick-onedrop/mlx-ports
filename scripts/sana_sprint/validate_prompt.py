"""Compare full-vocabulary prompt tokenization with the installed Diffusers pipeline offline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from diffusers import SanaSprintPipeline
from transformers import AutoTokenizer

from mlx_ports.models.sana_sprint.prompt import DEFAULT_INSTRUCTION, prepare_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.upstream / "tokenizer"), local_files_only=True
    )
    reference = SimpleNamespace(
        tokenizer=tokenizer,
        text_encoder=lambda ids, attention_mask: (ids[..., None].float(),),
        _text_preprocessing=lambda texts, clean_caption=False: (
            SanaSprintPipeline._text_preprocessing(
                None, texts, clean_caption=clean_caption
            )
        ),
    )
    cases = [
        " A QUIET seaside town ",
        "서울의 비 오는 거리, 雨の街並み",
        "detailed architecture " * 400,
    ]
    for instruction in (DEFAULT_INSTRUCTION, ()):
        for prompt in cases:
            ids, mask, _ = prepare_prompt(tokenizer, prompt, instruction=instruction)
            embedded_ids, reference_mask = SanaSprintPipeline._get_gemma_prompt_embeds(
                reference,
                prompt,
                device=torch.device("cpu"),
                dtype=torch.float32,
                max_sequence_length=300,
                complex_human_instruction=instruction,
            )
            np.testing.assert_array_equal(ids, embedded_ids[..., 0].numpy())
            np.testing.assert_array_equal(mask, reference_mask.numpy())
    report = {
        "cases_passed": len(cases) * 2,
        "tokenizer_vocab_size": len(tokenizer),
        "reference": "Diffusers SanaSprintPipeline._get_gemma_prompt_embeds",
        "covers": [
            "default instruction",
            "no instruction",
            "case and whitespace",
            "Korean/Japanese",
            "truncation",
            "padding and masks",
        ],
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
