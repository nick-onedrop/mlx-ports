# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 SANA-Sprint Authors and The HuggingFace Team. All rights reserved.
# MLX adaptation and modifications maintained by Nick One-Drop. See NOTICE.
"""Prompt tokenization matching Diffusers SANA-Sprint (clean_caption=False)."""

from __future__ import annotations

import numpy as np

# Default instruction from Diffusers pipeline_sana_sprint.py (Apache-2.0).
DEFAULT_INSTRUCTION = (
    "Given a user prompt, generate an 'Enhanced prompt' that provides detailed visual descriptions suitable for image generation. Evaluate the level of detail in the user prompt:",
    "- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, and spatial relationships to create vivid and concrete scenes.",
    "- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.",
    "Here are examples of how to transform or refine prompts:",
    "- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat curled up in a round shape, sleeping peacefully on a warm sunny windowsill, surrounded by pots of blooming red flowers.",
    "- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps, a diverse crowd of people in colorful clothing, and a double-decker bus passing by towering glass skyscrapers.",
    "Please generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:",
    "User Prompt: ",
)


def prepare_prompt(
    tokenizer,
    prompt: str,
    *,
    max_sequence_length: int = 300,
    instruction=DEFAULT_INSTRUCTION,
):
    if not isinstance(prompt, str):
        raise TypeError(
            "prompt must be a string; this initial pipeline supports one image at a time"
        )
    if not isinstance(max_sequence_length, int) or max_sequence_length < 2:
        raise ValueError("max_sequence_length must be at least 2")
    tokenizer.padding_side = "right"
    text = prompt.lower().strip()
    length = max_sequence_length
    if instruction:
        prefix = "\n".join(instruction)
        text = prefix + text
        length += len(tokenizer.encode(prefix)) - 2
    if length > 4096:
        raise ValueError(
            "Token window exceeds the currently supported 4096-token range"
        )
    tokens = tokenizer(
        text,
        padding="max_length",
        max_length=length,
        truncation=True,
        add_special_tokens=True,
        return_tensors="np",
    )
    select = [0] + list(range(-max_sequence_length + 1, 0))
    return (
        np.asarray(tokens.input_ids, dtype=np.int32),
        np.asarray(tokens.attention_mask, dtype=np.int32),
        select,
    )
