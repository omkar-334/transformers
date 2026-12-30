# Changelog (work log for Co-DETR port)

## 2026-11-30
- Read issue #35882: `New model` label, open, no existing PR (searched PR list for "Co-DETR": none relevant). `gh` CLI is unauthenticated (401), so used web fetch.
- Created worktree `./research/codetr-work/transformers` on branch `add-co-detr` from main @ 349814829b.
- Created venv `./research/codetr-work/venv` (py3.12, torch 2.15.0, torchvision 0.29.2, transformers 5.25.0.dev0 editable).
- Copied `.env` into worktree (git-ignored; contains HF key, never printed/committed).
- Cloned original Co-DETR (shallow) to scratchpad for reference only.
- Wrote `plan.md`.
- Verified HF token works (read-only use). Official ckpt `zongzhuofan/co-detr-vit-large-coco` = single `pytorch_model.pth` (2.93 GB); downloading to `./research/codetr-work/ckpt/vit-large-coco`.
- Read original `co_dino_head.py` / `transformer.py` (CoDinoTransformer, DinoTransformerDecoder). Findings for the port:
  - Inference path = backbone(EVA-02 ViT-L, RoPE+SwiGLU+window attn) -> SFP neck (5 levels) -> deformable encoder -> two-stage top-k (1500 q) -> DINO decoder (box refine, look-forward-twice refs) -> cls/reg branches (7 = 6 dec + 1 enc).
  - `mixed_selection=True`: content queries come from learned `query_embed`, positions from top-k proposals.
  - Extra module in the head: `downsample` (conv+GN) producing a 6th encoder-output level and `label_embedding` -> both only feed aux/train heads; to be excluded or kept-as-ignored in conversion (decide in phase 4).
  - `aux_pos_trans*` in transformer are train-only (co-heads).
  - ViT config test_cfg lists soft-NMS (iou 0.8, max 1000 dets) for the query head: must confirm in `co_dino_head.simple_test`/`get_bboxes` whether it's applied.
- Next: phase 1 (pure-PyTorch reference harness + fixtures), then config/modeling.
- Downloaded ckpt OK. Inspected keys (full list: scratchpad `keys_summary.txt`; script `scratchpad/keys.py`):
  - 1784 tensors = 892 real + 892 `ema_*` duplicates (flattened names, e.g. `ema_backbone_blocks_0_attn_q_bias`). Real model = 366.8M params (EMA identical count). Conversion must drop `ema_*` (TODO: check if EMA values differ from main weights; upstream eval uses main keys).
  - Inference keys: `backbone.*` (EVA-02 ViT-L: separate q_proj/k_proj/v_proj, q_bias/v_bias w/o k_bias, SwiGLU w1/w2/w3 + ffn_ln of dim 2730, abs pos_embed (1,1025,1024), per-window-block `rope.freqs_cos/sin` (576,64) + `rope_win`), `neck.p2..p6` (SFP; sequential conv/norm indices), `query_head.transformer.{encoder,decoder,level_embeds,enc_output,enc_output_norm,query_embed(1500,256)}`, `query_head.cls_branches` x7 (80 cls), `query_head.reg_branches` x7 (3-layer MLP).
  - Train/aux-only keys (to drop in v1): `rpn_head.*`, `roi_head.*`, `bbox_head.*`, `query_head.transformer.aux_pos_trans*`, `query_head.label_embedding`, `query_head.downsample`.
  - Only 18 of 24 blocks hold rope buffers (window blocks); the 6 global blocks compute rope on the fly (`get_rope`) from size -> must replicate.
  - Note neck p2/p3/p6 weights are 1024-in with 512/1024-out: confirm SFP structure from `mmdet/models/necks/sfp.py` next.
- Next: read `vit.py`, `sfp.py`, deformable attn/encoder layers, `get_bboxes`/`simple_test` for post-processing (soft-NMS question).
- Per user note: use `uv` venv (done), git for GitHub browsing (gh still 401 -> need `gh auth login` before PR work), Colab via browser/MCP for heavy runs (no such tool visible in this session yet; check when full-size 1536 run is needed).
- Read original vit.py/sfp.py/get_bboxes. Post-processing: top-k over flattened sigmoid scores (max_per_img), cxcywh->xyxy * img_shape, clamp; ViT-L test_cfg[0] has soft-NMS (iou 0.8) => published AP uses soft-NMS; HF post_process will do plain top-k (DETR style) + document.
- Wrote `parity/reference_codetr.py` + `parity/run_reference.py`; strict load OK; found+fixed my own bug (missing hs.permute) ; reference gives correct detections on the cats image. See verification.md V1.
- Next: HF `CoDetrConfig` + modeling (modular), conversion script, then numeric parity vs reference (stage-wise).
- Implemented HF port in worktree `src/transformers/models/co_detr/`: `configuration_co_detr.py` (CoDetrConfig, CoDetrViTConfig), `modular_co_detr.py` -> generated `modeling_co_detr.py` (ViT-L EVA-02 backbone w/ 2D RoPE+SwiGLU+window attn, SFP neck, reuse of DeformableDetr encoder/decoder layers, DINO decoder, two-stage mixed selection), `convert_co_detr_to_hf.py`. `make fix-repo` updated auto_mappings/models __init__.
- Strict conversion OK. Parity vs reference: bit-identical in fp64 (see verification.md V2).
- TODO: image processor (resize keep-ratio to (1280,2048), pad to /32), post-processing, tests (tests/models/co_detr), docs page + toctree, slow integration test, make style/typing/check-repo, COCO val subset AP.
- Repo-convention pass (check-repo / fix-repo): config `d_model`->`hidden_size` (+`d_model` alias used by reused Deformable DETR layers), neck `nn.Sequential`s -> `CoDetrConvNormLayer` + ModuleLists (converter maps old indices, `_convert_neck_key`), image processor moved into modular (`CoDetrImageProcessor`: size (1280,2048), pad to /32), `@auto_docstring` everywhere, `_can_record_outputs` + `@capture_outputs` on the decoder, `@can_return_tuple`, `CoDetrViTModel` added to `IGNORE_NON_TESTED`/`IGNORE_NON_AUTO_CONFIGURED` in utils/check_repo.py (backbone sub-model, same as Sam3ViTModel), model card + toctree + date.
- Found+fixed real bug via common tests: box sine embedding was fp32 inside fp16/bf16 models (`gen_sine_embed_for_position` now casts back to input dtype).
- Tests: `tests/models/co_detr/test_modeling_co_detr.py` (focused tests + ModelTesterMixin common suite with Deformable-DETR-style overrides for attention/retain_grad) and `test_image_processing_co_detr.py`: 112 passed, 79 skipped (standard skips).
- Re-verified after the neck refactor: strict conversion OK, fp64 parity vs reference still bit-identical.
- `make style` passes; `make fix-repo` clean; `make check-repo` only fails on `make typing` (4 pre-existing `ty` diagnostics in files not touched: `torch.supa` etc. with torch 2.15 — none in co_detr).
- Modal (per user instruction, $1 cap): modal client in `modal-venv`; profile already authenticated. `parity/gpu_eval.py` smoke-tested on CPU first (2 imgs, 320px: parity backbone diff 0.0, top-100 same set; AP pipeline OK). 1st launch failed at *image build* (no GPU task started): Modal refused because `make check-repo` rewrote `auto_mappings.py` while it was snapshotting the live source dir -> now mounting a frozen copy (`codetr-work/snapshot/src`). Guards: A10G, timeout 900 s, retries 0, max_containers 1, no volumes, detached.
- Modal runs done: V3 (full-size parity on A10G: backbone 0.0 diff, boxes <=4e-6, top-100 identical on 2/3 images, 1 boundary-rank detection differs on the third) and V4 (60-image COCO val AP 72.6 box AP, 0 skipped, 1.9 s/img, 17 GB). Found+fixed my own OOM (reference model left on GPU) via the CPU smoke-test-then-GPU loop. All my Modal apps stopped; no volumes created.
- User decisions (AskUserQuestion): keep local (no push / PR), upload weights to a public Hub repo, ship v1 and note follow-ups.
  Uploaded https://huggingface.co/omkar334/co-detr-vit-large-coco-hf, verified anonymous load, added slow integration test +
  doc example using the repo id (TODO for maintainers: move the weights to an official org).
- Follow-ups to note in the eventual PR: (1) auxiliary RPN/ROI/ATSS heads (ROI Align precedent: SAM3), (2) query denoising +
  Hungarian loss for fine-tuning, (3) soft-NMS post-processing option to match the published AP, (4) other checkpoints
  (R50/Swin on Google Drive, LVIS/O365 ViT-L), (5) full-val AP run (~2.7 h on an A10G), (6) optional custom deformable-attention
  kernel for speed.
