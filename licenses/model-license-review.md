# Release licensing review — 2026-12-31

## Component mapping

| Material | Immediate source | Distribution terms |
|---|---|---|
| DiT q4 and DC-AE decoder FP16 | Pinned SANA-Sprint diffusers checkpoint | Upstream Apache-2.0 LICENSE, preserved notices and modification descriptions |
| Gemma q8/e8 and complete tokenizer | Same pinned checkpoint text_encoder/ and tokenizer/ | Gemma Terms of Use and Prohibited Use Policy; do not describe these as Apache-only |
| MLX adaptation and tools | Floyd extraction, with Diffusers/Transformers reference implementations | Apache-2.0 for project code; preserve third-party attribution |

Pinned checkpoint: Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers at aa76e7f4f4928f378716b6716a2130fba3caf5b1. Its README explicitly adds Gemma conditions. It identifies Gemma-2-2B-IT lineage and DC-AE; this review does not assert independently downloaded Google/MIT checkpoint identity.

Sources:
- https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers/blob/aa76e7f4f4928f378716b6716a2130fba3caf5b1/README.md
- https://github.com/mit-han-lab/efficientvit/blob/master/LICENSE
- https://gemma.ai/resources/terms/
- https://gemma.ai/resources/prohibited-use/

Gemma's April 1, 2026 terms explicitly cover Gemma 2 in their appendix and permit distribution subject to section 3.1. Packaging must supply the agreement and policy, bind recipients to section 3.2 restrictions, preserve the required Notice, and identify changed files. The root model LICENSE applies these terms to Gemma and the tokenizer rather than relicensing them under the code license. Sidecar notices identify each modified binary.

Full legal documents are saved with retrieval URLs and SHA-256 in licenses/sources.json. Files are included as required distribution notices, not model weights. Code copyright notices were inspected in the existing Diffusers/Transformers installation and preserved in NOTICE and adaptation headers.

## Release gate

The local package is prepared for owner review. Before upload/publication confirm the selected repository IDs, code license, Gemma distribution terms and rights to the extracted Floyd code. Remote creation/upload/publication remain separate approved actions. Neither this technical review nor metadata labels replace the underlying component terms.
