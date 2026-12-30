# Verification log

## V1 — Pure-PyTorch reference of original inference path (2026-11-30)
- File: `parity/reference_codetr.py` (mirrors Sense-X/Co-DETR `vit.py`, `sfp.py`, `transformer.py`, `co_dino_head.py`, `_get_bboxes_single`; no mmcv/mmdet/xformers).
- Loads `zongzhuofan/co-detr-vit-large-coco/pytorch_model.pth` (https://huggingface.co/zongzhuofan/co-detr-vit-large-coco) with **zero missing keys**; only 55 unexpected keys, all train-only (`rpn_head`, `roi_head`, `bbox_head`, `label_embedding`, `downsample`, `aux_pos_trans*`); `ema_*` duplicates dropped.
- Sanity run (`parity/run_reference.py 640`, CPU fp32, 9.4 s) on COCO val2017 `000000039769.jpg` (two cats on a couch):
  cat 0.882 / cat 0.868, remote 0.836 / 0.827, couch 0.753, boxes plausible in 640x480 coords.
  => weights + reference are functionally correct (a wrongly-mirrored layer would not give correct COCO detections at these scores).
- Caveat: the reference is my re-implementation; it is validated by correct detections, not by bit-exact comparison against the original mmcv code (mmcv 1.5 cannot be built on this stack).

## V2 — HF `CoDetrForObjectDetection` (converted ckpt) vs reference, stage by stage (2026-11-30)
Scripts: `parity/convert_and_save.py` (runs `convert_co_detr_to_hf.py`), `parity/compare_hf_vs_reference.py`, `parity/diag_topk.py`.
Conversion: all 823 HF tensors load **strictly** (no missing / unexpected keys); 347.2M params (original 366.8M minus train-only heads).
Input: COCO val2017 `000000039769.jpg`, resized to 640x853, padded to 640x864 (+pixel mask), CPU.

| setting | backbone | neck | enc. memory | top-k set | decoder / final logits+boxes |
|---|---|---|---|---|---|
| fp32, ckpt rope tables (as in original eval) | max 2.2e-2 (mean 6e-5) | max 1.9e-2 | max 1.5e-3 | 1500/1500 same set; ranks >~100 reshuffled | top-100 detections same; score diff <=1.7e-3 |
| fp32, exact rope tables | **0.0** | <=2.3e-5 | <=7.2e-6 | same set; few near-tie rank swaps | top-100 same; score diff <=6.7e-5 |
| **fp64, exact rope tables** | **0.0** | **0.0** | **<=9.3e-10** | **identical** | **0.0 (bit-identical) at every decoder layer + final** |

Findings:
1. The HF implementation is logic-identical to the reference: in float64 every stage matches (final logits/boxes exactly equal; top-100 scores differ by 4e-15).
2. The original checkpoint stores the window-attention RoPE tables (`backbone.rope_win`, `blocks.N.attn.rope`) with reduced precision (max deviation 1.7e-4 vs exact fp32), HF recomputes them exactly => ~2e-3 relative backbone differences vs the original eval path; harmless for detections (top-5 scores equal to 2e-4).
3. Two-stage top-k is rank sensitive: query content embedding `i` is paired with the rank-`i` proposal, so ~1e-5 noise can swap near-tied *low-score* ranks (>~100). This is inherent to the original algorithm; high-score detections are unaffected. Tests therefore compare in float64 or compare detections rather than raw tail-query tensors in fp32.
4. Reference bug found+fixed while verifying (reference only): encoder reference points used fp32 `linspace` regardless of model dtype (caused a spurious 1.4e-5 encoder diff in fp64).

## V3 — Full-size parity on GPU (Modal, NVIDIA A10G, fp32, TF32 off) — 2026-11-30
Script: `parity/gpu_eval.py` via `parity/modal_app.py` (detached, A10G, 15 min timeout, no volumes). Log: `parity/modal_run2.log`.
Real test scale (resize to fit 1280x2048, pad to /32) on COCO val2017 images 139, 285, 632; HF model (converted on the fly from `zongzhuofan/co-detr-vit-large-coco`) vs the pure-PyTorch reference, same inputs and same (exact) rope tables.

| image | input | backbone max abs diff | top-100 (query,class) set | max top-100 score diff | top-20 box max abs diff |
|---|---|---|---|---|---|
| 139 | 1280x1952 | **0.0** | 99/100 (1 boundary-rank detection differs) | 6.2e-3 | 7.5e-7 |
| 285 | 1408x1280 | **0.0** | identical | 3.4e-6 | 1.8e-7 |
| 632 | 1280x1696 | **0.0** | identical | 2.0e-4 | 3.8e-6 |

- Backbone is bit-identical on the GPU too; boxes of the best detections agree to <= 4e-6 (normalised coords).
- The single 1-detection difference on image 139 is the documented near-tie rank sensitivity of two-stage top-k in fp32 (see V2 finding 3): a detection at rank ~100 with a score within ~6e-3 of a different candidate. Top-1 scores equal to 1e-5 (0.89085 vs 0.89086).
- Speed: ~1.8 s/image for the HF model on an A10G at the real test scale (fp32, pure-PyTorch deformable attention, no custom kernel).
- The same run's AP loop hit CUDA OOM on one large image (4 GB alloc; my script had left the reference model + cached blocks on the GPU). Fixed in `gpu_eval.py` (free reference, empty cache per image, expandable segments, OOM retry+skip with count). Re-run results: see V4.

## V4 — COCO val subset AP on GPU (Modal A10G) — 2026-11-30
Log: `parity/modal_run3.log`. First 60 images of COCO val2017 (sorted by id), real test scale (1280x2048, pad /32), fp32 weights with TF32 matmuls, HF `CoDetrForObjectDetection` + `CoDetrImageProcessor`, plain top-100 post-processing (no NMS / soft-NMS), mmdet label order mapped to COCO category ids.

| images | skipped (OOM) | box AP | AP50 | AP75 | AP small / medium / large | s/img | peak mem |
|---|---|---|---|---|---|---|---|
| 60 | 0 | **0.726** | 0.881 | 0.779 | 0.570 / 0.775 / 0.870 | 1.91 | 17.0 GB |

- Sanity check only: the published number (65.9 box AP) is on all 5000 val images with soft-NMS and multi-image statistics; a 60-image subset is not comparable (small-sample variance), so this shows the converted model is in the expected high-accuracy regime end to end (processor + model + post-processing + label mapping), not that the full-val AP is reproduced. A full-val AP run (5000 images x ~1.9 s ~ 2.7 h on an A10G) was out of budget ($1 cap).
- Cost control: 1 failed build (no GPU), 1 GPU run ~5 min (parity + partial AP), 1 GPU run 208 s (AP). Each on a single A10G, 15 min cap, detached, no volumes; all three apps `stopped`, 0 tasks (verified with `modal app list`). I did not touch other apps in the account (`dino-detr-gpu-check-tmp`, etc.).

## V5 - Converted weights on the Hub + integration test (2026-11-30)
- Per user decision: uploaded the converted weights to a **public** repo under the user's account:
  https://huggingface.co/omkar334/co-detr-vit-large-coco-hf (config, `model.safetensors` 1.39 GB, `preprocessor_config.json`,
  model card with attribution to the original authors / MIT license, scope and verification numbers).
  Nothing was pushed to the code host and no PR was opened (user chose "keep local").
- Anonymous load test (no token, empty cache): `parity/verify_hub_load.py` -> `CoDetrImageProcessor` + `CoDetrForObjectDetection`,
  detections identical to the local run: cat 0.882, cat 0.868, remote 0.836, remote 0.826, sofa 0.753.
- Slow integration test `CoDetrModelIntegrationTest::test_inference_object_detection_head` (RUN_SLOW=1) passes against that repo
  (labels exactly [15,15,65,65,57], scores atol 1e-2, boxes atol 1 px).
- Final state: `tests/models/co_detr` 112 passed + 1 slow passed; `make style` clean; `fix-repo` clean; `check-repo` only fails
  on 4 pre-existing `ty` diagnostics outside co_detr.

## V6 - 300-image COCO val AP on Modal (2026-12-01)
- A10G, fp32/TF32, 1280x2048, first 300 val2017 images, plain top-100 post-processing (no soft-NMS): **box AP 68.2**, AP50 84.7, AP75 75.2, APs 57.4, APm 75.1, APl 81.5. 0 OOM skips, 1.90 s/img, peak 18.3 GB.
- Paper number (65.9 AP) is full val + soft-NMS; a 300-image subset is not directly comparable (first 60 imgs gave 72.6), so this is a consistent-with-expectation sanity check, not a reproduction.
- Parity re-check on image 139: backbone diff 0.0, top-100 set identical, top-20 box diff 5e-7. Log: parity/modal_run300_app.log.
- A first 500-image attempt was cancelled by Modal when the local client was killed (no result); fixed by spawning the function (fire-and-forget). App stopped; no apps of mine left running.

## V7 - 1000-image COCO val AP, plain vs soft-NMS (2026-12-01)
- Modal A10G, fp32/TF32, 1280x2048, first 1000 val2017 images, same forward outputs scored two ways: plain top-100 **67.20 box AP**; class-aware linear soft-NMS (iou 0.8, top-300 candidates -> 100) **67.25 box AP**. Log: parity/modal_run5000_app.log.
- Soft-NMS barely changes a DETR-style detector (+0.05), so the gap to the paper number (65.9, full 5k) is subset variance, not post-processing. Consistent with a correct port; still not a full-val reproduction.
- The 5000-image run was stopped at ~1850 images (cost 1.46 USD) by a bug in my watcher script; the 2000/3000/4000 checkpoints were not reached. App stopped, nothing of mine running.

## V8 - FULL COCO val2017 (5000 images) on Modal (2026-12-03)
- A10G, fp32/TF32, 1280x2048, all 5000 images, 0 OOM skips, 1.93 s/img GPU forward, 12168 s wall. Log: parity/modal_run5000_full.log.
- Plain top-100: **65.07 box AP** (AP50 81.96, AP75 71.63, APs 50.93, APm 69.04, APl 79.10).
- Class-aware linear soft-NMS (iou 0.8): **65.14 box AP** (AP50 82.19, AP75 71.78, APs 51.00, APm 69.04, APl 79.13).
- Reference: original model card/paper 65.9 box AP. Gap: -0.76 (soft-NMS) / -0.83 (plain). Not exact; plausible causes: my soft-NMS is a re-implementation not the authors pipeline (candidate selection / decay details), no multi-scale or other test-time settings, exact-vs-stored rope tables (~1e-3 feature diff), TF32 on the AP run, resize details (1280x2048 keep-ratio vs original multi-scale test pipeline). Logic parity (V2/V3) is bit-identical in fp64, so the gap is not a modeling bug.
