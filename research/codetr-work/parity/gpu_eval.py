"""Full-size parity + small COCO val evaluation of the HF Co-DETR port. Runs on CPU (smoke test) or CUDA (Modal).

1. Parity: HF `CoDetrForObjectDetection` (converted on the fly from the original ckpt) vs the pure-PyTorch reference of the
   original inference path, on the first `--parity` val images at the real test scale (1280x2048), same inputs.
2. COCO val AP on the first `--n` val images (bbox, plain top-100 post-processing, no NMS).
Everything is printed as JSON lines (`RESULT ...`) so it can be read back from `modal app logs`.
"""
import argparse, io, json, os, sys, time, urllib.request, zipfile

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def log(*a):
    print(*a, flush=True)


def fetch(url, retries=3):
    for i in range(retries):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except Exception as e:  # noqa
            log("retry", url, e)
            time.sleep(2)
    raise RuntimeError(f"failed to download {url}")


def load_coco_val(n, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    ann_path = os.path.join(cache_dir, "instances_val2017.json")
    if not os.path.exists(ann_path):
        log("downloading COCO val annotations ...")
        data = fetch("http://images.cocodataset.org/annotations/annotations_trainval2017.zip")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            with z.open("annotations/instances_val2017.json") as f, open(ann_path, "wb") as out:
                out.write(f.read())
    with open(ann_path, encoding="utf-8") as f:
        ann = json.load(f)
    image_ids = sorted(im["id"] for im in ann["images"])[:n]
    cat_ids = sorted(c["id"] for c in ann["categories"])  # mmdet label i <-> i-th sorted COCO category id
    return ann_path, image_ids, cat_ids


def soft_nms_per_class(boxes, scores, labels, iou_thr=0.8, min_score=1e-3, max_det=100):
    """Class-aware *linear* soft-NMS (same decay rule as mmdet/mmcv `soft_nms`, method='linear').

    boxes: (N, 4) xyxy float tensor, scores: (N,), labels: (N,). Returns (boxes, scores, labels) of the best `max_det`
    detections after decay. Boxes of different classes never suppress each other."""
    from torchvision.ops import box_iou

    out_b, out_s, out_l = [], [], []
    for c in labels.unique().tolist():
        idx = (labels == c).nonzero(as_tuple=True)[0]
        b, s = boxes[idx].clone(), scores[idx].clone()
        keep_b, keep_s = [], []
        while s.numel() > 0:
            m = int(s.argmax())
            keep_b.append(b[m]); keep_s.append(s[m])
            iou = box_iou(b[m : m + 1], b)[0]
            decay = torch.where(iou > iou_thr, 1.0 - iou, torch.ones_like(iou))
            s = s * decay
            mask = torch.ones_like(s, dtype=torch.bool); mask[m] = False
            b, s = b[mask], s[mask]
            ok = s > min_score
            b, s = b[ok], s[ok]
        if keep_s:
            out_b.append(torch.stack(keep_b)); out_s.append(torch.stack(keep_s))
            out_l.append(torch.full((len(keep_s),), c, dtype=labels.dtype))
    if not out_s:
        return boxes[:0], scores[:0], labels[:0]
    b, s, l = torch.cat(out_b), torch.cat(out_s), torch.cat(out_l)
    top = s.argsort(descending=True)[:max_det]
    return b[top], s[top], l[top]


def main(n=60, parity=3, short=1280, long=2048, ckpt=None, cache_dir="/tmp/coco", device=None, exact_rope=True):
    from transformers import CoDetrImageProcessor
    from reference_codetr import CoDETRReference, load_original_checkpoint, _rope_freqs
    import importlib.util

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    if ckpt is None:
        from huggingface_hub import hf_hub_download

        ckpt = hf_hub_download("zongzhuofan/co-detr-vit-large-coco", "pytorch_model.pth")
    log("checkpoint:", ckpt, "device:", device, "torch", torch.__version__)
    if device == "cuda":
        log("gpu:", torch.cuda.get_device_name(0))

    conv_path = os.path.join(os.path.dirname(__import__("transformers").__file__), "models/co_detr/convert_co_detr_to_hf.py")
    spec = importlib.util.spec_from_file_location("convert_co_detr_to_hf", conv_path)
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    hf = conv.convert(ckpt).to(device).eval()
    ref = CoDETRReference().eval()
    load_original_checkpoint(ref, ckpt)
    if exact_rope:  # the ckpt stores the window rope tables with reduced precision; HF recomputes them exactly
        cos, sin = _rope_freqs(24, 24)
        ref.backbone.rope_win.freqs_cos.copy_(cos)
        ref.backbone.rope_win.freqs_sin.copy_(sin)
    ref = ref.to(device)
    log(f"models ready in {time.time() - t0:.0f}s")

    processor = CoDetrImageProcessor(size={"shortest_edge": short, "longest_edge": long})
    ann_path, image_ids, cat_ids = load_coco_val(max(n, parity), cache_dir)

    def get_inputs(image_id):
        img = Image.open(io.BytesIO(fetch(f"http://images.cocodataset.org/val2017/{image_id:012d}.jpg"))).convert("RGB")
        enc = processor(images=img, return_tensors="pt")
        return img, enc["pixel_values"].to(device), enc["pixel_mask"].to(device)

    # ---------------------------------------------------------------- 1. parity at the real test scale
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parity_rows = []
    for image_id in image_ids[:parity]:
        img, pix, pmask = get_inputs(image_id)
        with torch.inference_mode():
            r_bb = ref.backbone(pix)[0]
            r_neck = ref.neck([r_bb])
            r_logits, r_coords = ref.query_head(r_neck, pmask == 0)
            out = hf(pix, pixel_mask=pmask)
            h_bb = hf.model.backbone(pix).last_hidden_state
        s_h, i_h = out.logits[0].sigmoid().flatten().topk(100)
        s_r, i_r = r_logits[-1, 0].sigmoid().flatten().topk(100)
        row = {
            "image_id": image_id,
            "input": list(pix.shape),
            "backbone_max_abs_diff": (h_bb - r_bb).abs().max().item(),
            "backbone_max_abs_ref": r_bb.abs().max().item(),
            "top100_same_set": set(i_h.tolist()) == set(i_r.tolist()),
            "top100_overlap": len(set(i_h.tolist()) & set(i_r.tolist())),
            "top100_max_score_diff": (s_h - s_r).abs().max().item(),
            "top1_score_hf": s_h[0].item(),
            "top1_score_ref": s_r[0].item(),
        }
        # compare the boxes of the 20 best detections (matched by (query, class) index)
        common = [k for k in i_h[:20].tolist() if k in set(i_r.tolist())]
        if common:
            q = torch.tensor([k // out.logits.shape[-1] for k in common], device=device)
            row["top20_box_max_abs_diff"] = (out.pred_boxes[0, q] - r_coords[-1, 0, q]).abs().max().item()
        parity_rows.append(row)
        log("RESULT parity", json.dumps(row))
        del out, r_logits, r_coords, r_neck
    # free everything of the reference before the AP run (it is not needed anymore)
    ref = r_bb = r_neck = h_bb = None
    import gc

    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    # ---------------------------------------------------------------- 2. COCO val AP (HF model only)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True  # speed for the AP run
        torch.backends.cudnn.allow_tf32 = True
    from concurrent.futures import ThreadPoolExecutor

    dets, dets_soft, times, skipped = [], [], [], []
    ids = image_ids[:n]

    def load(image_id):  # CPU only: download + preprocess (runs in a prefetch thread)
        img = Image.open(io.BytesIO(fetch(f"http://images.cocodataset.org/val2017/{image_id:012d}.jpg"))).convert("RGB")
        enc = processor(images=img, return_tensors="pt")
        return img.size[::-1], enc["pixel_values"], enc["pixel_mask"]

    def finish(image_id, rs, rl, rb):  # CPU only: plain top-100 and soft-NMS detections (runs in a worker thread)
        order = rs.argsort(descending=True)
        rs, rl, rb = rs[order], rl[order], rb[order]
        plain = [
            {"image_id": image_id, "category_id": cat_ids[l], "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": s}
            for s, l, b in zip(rs[:100].tolist(), rl[:100].tolist(), rb[:100].tolist())
        ]
        sb, ss, sl = soft_nms_per_class(rb, rs, rl, iou_thr=0.8, max_det=100)
        soft = [
            {"image_id": image_id, "category_id": cat_ids[l], "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": s}
            for s, l, b in zip(ss.tolist(), sl.tolist(), sb.tolist())
        ]
        return plain, soft

    def drain(pending):
        while pending:
            plain, soft = pending.pop(0).result()
            dets.extend(plain)
            dets_soft.extend(soft)

    def coco_ap(gt, d, image_subset):
        from pycocotools.cocoeval import COCOeval

        ev = COCOeval(gt, gt.loadRes(d), "bbox")
        ev.params.imgIds = image_subset
        ev.evaluate(); ev.accumulate(); ev.summarize()
        return ev.stats

    PREFETCH = 8
    load_pool, cpu_pool = ThreadPoolExecutor(4), ThreadPoolExecutor(2)
    futs = {i: load_pool.submit(load, ids[i]) for i in range(min(PREFETCH, len(ids)))}
    pending = []
    gt_partial = None
    for k, image_id in enumerate(ids):
        size_hw, pix, pmask = futs.pop(k).result()
        if k + PREFETCH < len(ids):
            futs[k + PREFETCH] = load_pool.submit(load, ids[k + PREFETCH])
        pix, pmask = pix.to(device), pmask.to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        out = None
        for attempt in range(2):
            try:
                with torch.inference_mode():
                    out = hf(pix, pixel_mask=pmask)
                break
            except torch.OutOfMemoryError:
                log(f"OOM on image {image_id} {tuple(pix.shape)} (attempt {attempt + 1})")
                out = None
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
        if out is None:
            skipped.append(image_id)
            continue
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t)
        res = processor.post_process_object_detection(out, threshold=0.0, target_sizes=[size_hw], top_k=300)[0]
        rs, rl, rb = res["scores"].float().cpu(), res["labels"].cpu(), res["boxes"].float().cpu()
        pending.append(cpu_pool.submit(finish, image_id, rs, rl, rb))
        del out, res
        if device == "cuda":
            torch.cuda.empty_cache()
        if k % 50 == 0:
            log(f"  {k + 1}/{n} images, {np.mean(times):.2f}s/img, elapsed {time.time() - t0:.0f}s")
        if (k + 1) % int(os.environ.get("PARTIAL_EVERY", "1000")) == 0 and k + 1 < len(ids):  # partial AP checkpoint so a timeout cannot lose everything
            drain(pending)
            from pycocotools.coco import COCO

            gt_partial = gt_partial or COCO(ann_path)
            sub = [i for i in ids[: k + 1] if i not in skipped]
            log("RESULT partial", json.dumps({"n_images": len(sub), "AP": float(coco_ap(gt_partial, dets, sub)[0]), "soft_AP": float(coco_ap(gt_partial, dets_soft, sub)[0])}))
    drain(pending)
    evaluated = [i for i in image_ids[:n] if i not in skipped]
    summary = {"n_images": len(evaluated), "n_skipped_oom": len(skipped), "mean_s_per_img": float(np.mean(times)), "scale": [short, long]}
    if device == "cuda":
        summary["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    if dets:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        gt = COCO(ann_path)
        for tag, d in (("", dets), ("soft_", dets_soft)):
            dt = gt.loadRes(d)
            ev = COCOeval(gt, dt, "bbox")
            ev.params.imgIds = evaluated
            ev.evaluate(); ev.accumulate(); ev.summarize()
            summary.update({tag + k: ev.stats[i] for i, k in enumerate(["AP", "AP50", "AP75", "APs", "APm", "APl"])})
    log("RESULT summary", json.dumps(summary))
    log(f"total wall time {time.time() - t0:.0f}s")
    return {"parity": parity_rows, "summary": summary}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--parity", type=int, default=1)
    ap.add_argument("--short", type=int, default=320)
    ap.add_argument("--long", type=int, default=512)
    ap.add_argument("--ckpt", default="./research/codetr-work/ckpt/vit-large-coco/pytorch_model.pth")
    ap.add_argument("--cache", default="./research/codetr-work/data/coco")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    main(a.n, a.parity, a.short, a.long, a.ckpt, a.cache, a.device)
