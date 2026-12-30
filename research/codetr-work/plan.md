# Plan: add Co-DETR to 🤗 Transformers

Issue: https://github.com/huggingface/transformers/issues/35882 (label `New model`, open, no claimed PR as of 2026-11-30)
Branch: `add-co-detr` · Worktree: `./research/codetr-work/transformers` · venv: `./research/codetr-work/venv`

## Links
- Paper: https://arxiv.org/abs/2211.12860 (DETRs with Collaborative Hybrid Assignments Training)
- Original repo (MIT): https://github.com/Sense-X/Co-DETR  (built on MMDet 2.25.3 / MMCV 1.5.0)
- Official checkpoints (HF org): https://huggingface.co/zongzhuofan , collection https://huggingface.co/collections/zongzhuofan/co-detr
  - ViT-L COCO: `zongzhuofan/co-detr-vit-large-coco` (65.9 box AP val), `-coco-instance`, `-lvis`, `-lvis-instance`, `-objects365`
  - R50 / Swin checkpoints are Google Drive only (see repo README)
- Contribution rules: `AGENTS.md`, `CONTRIBUTING.md`, modular guide `docs/source/en/modular_transformers.md`
- Reference ports to imitate: `rf_detr`, `lw_detr`, `deformable_detr`, `sam3` (ROI Align precedent, `modeling_sam3.py`), `vitdet`

## Issue discussion (what maintainers said)
1. qubvel: good idea, but RPN head needs ROI Align -> torchvision dep / custom kernel concern.
2. ArthurZucker (Oct 2026): needs converted checkpoints on the Hub; use modular + tenets.
3. daniel-bogdoll: SAM3 already uses ROI Align -> precedent for torchvision.

## Architecture (ViT-L COCO variant, the flagship ckpt)
`CoDETR` = backbone -> neck -> {query_head (CoDINO), rpn_head, roi_head, ATSS-style aux heads}.
**At inference only the query head is used** (`simple_test_query_head`); RPN/ROI/ATSS are train-time auxiliary
collaborative heads that give the encoder extra supervision. So an inference-faithful port needs:
- Backbone: EVA-02-style ViT-L (`mmdet/models/backbones/vit.py`): RoPE (window + global), SwiGLU MLP, abs pos-emb, window attn (24) on non-global blocks, patch 16, img 1536.
- Neck: SFP (simple feature pyramid, `mmdet/models/necks/sfp.py`), 5 outs incl. P2.
- Query head `CoDINOHead` + `CoDinoTransformer`: 6-layer deformable encoder, 6-layer DINO decoder, two-stage, mixed selection, box refine, 1500 queries, CDN denoising (train only), 5 levels, sine pos-enc (temp 20).
- Postprocess: top-k over sigmoid scores (config also lists soft-NMS in `test_cfg`; must check what `simple_test` really does — paper says NMS-free).

## Scope decisions (recommendation, to confirm with maintainers on the issue/PR)
- **v1 = inference-complete port of the query-head path** (`CoDetrModel`, `CoDetrForObjectDetection`), matching the `rf_detr`/`d_fine` convention, with loss for the DETR query head (Hungarian + denoising) if feasible.
- Auxiliary collaborative heads (RPN, ROI/ATSS) are **train-only**: v1 does not implement them; document this clearly. This also sidesteps the ROI Align dependency for inference. Revisit as follow-up if maintainers want training parity.
- Backbone: reuse/extend existing `vitdet` where possible; EVA-02 RoPE+SwiGLU pieces via modular inheritance. Check `AutoBackbone` compatibility.
- Deformable attention: reuse `deformable_detr` MultiScaleDeformableAttention (+ its kernel hub path).
- Checkpoints: convert `co-detr-vit-large-coco` first; publish converted weights to a personal HF repo for review (maintainers move to `hf` org). Ask before uploading anything (outward-facing).

## Phases
0. **Setup (done)**: worktree, venv (torch 2.15, torchvision 0.29), reference clone in scratchpad, issue + PR dup check.
1. **Reference harness**: pure-PyTorch runnable copy of original inference path (no mmcv: replace MSDeformAttn with the pytorch fallback `multi_scale_deformable_attn_pytorch`, mmcv `RoIAlign`/NMS unneeded). Load original `.pth` from the Hub; dump fixtures (inputs, intermediate activations per stage, final logits/boxes) to `parity/`.
2. **Config**: `CoDetrConfig` (+ backbone cfg).
3. **Modeling** via `modular_co_detr.py`: backbone -> neck -> encoder -> decoder -> heads -> `CoDetrForObjectDetection`.
4. **Conversion script** `convert_co_detr_to_hf.py` with key-mapping; verify no missing/unexpected keys.
5. **Image processor** (`image_processing_co_detr.py`, likely inherit DETR/Deformable DETR; LSJ/1536 resize + pad as in config).
6. **Parity tests** (stage by stage, then end-to-end): tolerance atol ≤1e-4 fp32 on CPU for each stage; logits/boxes/post-processed detections identical.
7. **Tests + docs**: `tests/models/co_detr/`, `docs/source/en/model_doc/co_detr.md`, auto mappings, `make fix-repo`, `make style`, `make typing`, `make check-repo`.
8. **Eval sanity**: COCO val subset AP vs reported (65.9) — documented, with hardware.
9. **PR**: Fixes #35882 draft; evidence of parity in description. Do NOT push/open without user confirmation.

## Verification checklist (results get recorded in `verification.md`)
- [ ] Converted state dict loads strict
- [ ] Per-stage parity: backbone, neck, encoder memory, two-stage proposals, decoder per-layer, logits, boxes
- [ ] End-to-end detections identical on COCO sample images
- [ ] Fast unit tests pass (`pytest tests/models/co_detr`), slow integration test pinned to converted ckpt
- [ ] `make style`, `make typing`, `make check-repo` clean
- [ ] COCO val subset AP within tolerance of 65.9

## Risks / open questions
- MMCV 1.5 can't be installed on py3.12/torch 2.15 -> parity reference is a hand-stripped port of original code; correctness of the stripped port is itself verified by reproducing the published detections.
- ViT-L @1536 inference is heavy on CPU/MPS (memory) — may need smaller image size for fixtures, plus one full-size run.
- Whether soft-NMS in `test_cfg` is applied in the query-head path.
- Maintainer appetite for train-only heads; ROI Align.
- Hub write access/token (.env has `HUGGINGFACE_API_KEY`; used only for downloading unless user approves upload).
