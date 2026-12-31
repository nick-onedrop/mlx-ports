"""Compare extracted Gemma operations with Transformers using tiny random weights (no downloads)."""

import json

import mlx.core as mx
import numpy as np
import torch
from transformers import Gemma2Config, Gemma2Model

from mlx_ports.models.sana_sprint.renderer import load_weights
from mlx_ports.models.sana_sprint.text_encoder import Gemma2, GemmaConfig


def main():
    torch.manual_seed(7)
    cfg = Gemma2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        query_pre_attn_scalar=8,
        sliding_window=16,
        attn_logit_softcapping=50.0,
        attn_implementation="eager",
    )
    reference = Gemma2Model(cfg).eval()
    ported = Gemma2(GemmaConfig.from_dict(cfg.to_dict()))
    weights = {
        k: mx.array(v.detach().numpy()) for k, v in reference.state_dict().items()
    }
    load_weights(ported, weights)
    ids = np.array([[2, 7, 11, 23, 0, 0]], dtype=np.int32)
    mask = np.array([[1, 1, 1, 1, 0, 0]], dtype=np.int32)
    report = {}
    for impl in ("eager", "sdpa"):
        # Explicitly exercise the old Floyd SDPA semantics too. Recent Transformers disables auto-SDPA for Gemma.
        reference.config._attn_implementation = impl
        for layer in reference.layers:
            layer.self_attn.attn_logit_softcapping = 50.0 if impl == "eager" else None
        with torch.no_grad():
            want = reference(
                torch.tensor(ids), attention_mask=torch.tensor(mask)
            ).last_hidden_state.numpy()
        got = np.array(
            ported(
                mx.array(ids), mx.array(mask), softcap=50.0 if impl == "eager" else None
            )
        )
        error = float(np.max(np.abs(want - got)))
        report[impl] = {
            "max_abs_error": error,
            "passed": bool(np.allclose(want, got, atol=2e-5, rtol=2e-5)),
        }
        print(impl, report[impl], flush=True)
        if not report[impl]["passed"]:
            raise AssertionError(report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
