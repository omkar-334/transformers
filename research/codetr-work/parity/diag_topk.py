"""Diagnose the two-stage top-k disagreement between HF and the reference."""
import io, sys, urllib.request
sys.path.insert(0, "./research/codetr-work/parity")
import numpy as np, torch
from PIL import Image
from reference_codetr import CoDETRReference, load_original_checkpoint
from transformers import CoDetrForObjectDetection

ref = CoDETRReference().eval()
load_original_checkpoint(ref, "./research/codetr-work/ckpt/vit-large-coco/pytorch_model.pth")
hf = CoDetrForObjectDetection.from_pretrained("./research/codetr-work/ckpt/co-detr-vit-large-coco-hf").eval()
img = Image.open(io.BytesIO(urllib.request.urlopen("http://images.cocodataset.org/val2017/000000039769.jpg").read())).convert("RGB")
w, h = img.size; s = min(640 / min(w, h), 1024 / max(w, h)); nw, nh = int(w * s + .5), int(h * s + .5)
x = torch.from_numpy(np.asarray(img.resize((nw, nh), Image.BILINEAR)).copy()).permute(2, 0, 1).float()
x = (x - torch.tensor([123.675, 116.28, 103.53])[:, None, None]) / torch.tensor([58.395, 57.12, 57.375])[:, None, None]
H, W = (nh + 31) // 32 * 32, (nw + 31) // 32 * 32
pix = torch.nn.functional.pad(x, (0, W - nw, 0, H - nh))[None]
mask = torch.zeros(1, H, W, dtype=torch.bool); mask[:, nh:, :] = True; mask[:, :, nw:] = True
with torch.no_grad():
    _, _, dbg = ref.query_head(ref.neck(ref.backbone(pix)), mask, return_debug=True)
    out = hf(pix, pixel_mask=(~mask).long())
    m = hf.model
    # HF per-position enc scores from HF memory
    sh = [(H // 4, W // 4), (H // 8, W // 8)]
    spatial = [tuple(t) for t in [(40*4, 54*4), (80, 108), (40, 54), (20, 27), (10, 14)]]
    pm = torch.nn.functional.interpolate((~mask)[None].float().neg().add(1), size=(1, 1))  # unused
    from torch import nn
    masks = [nn.functional.interpolate((~mask)[None].float(), size=s_)[0].bool() for s_ in spatial]
    mf = torch.cat([k.flatten(1) for k in masks], 1)
    oq, props = m.gen_encoder_output_proposals(out.encoder_last_hidden_state, mf, spatial)
    h_cls = m.class_embed[-1](oq).max(-1)[0][0]
    r_cls = dbg["enc_cls"].max(-1)[0][0]
    print("per-position enc score: max|diff| over finite:", (h_cls - r_cls).abs()[torch.isfinite(r_cls)].max().item(),
          "| ref score range", r_cls.min().item(), r_cls.max().item())
    ht = torch.topk(h_cls, 1500)[1]; rt = dbg["topk_idx"][0]
    print("topk set overlap:", len(set(ht.tolist()) & set(rt.tolist())), "/ 1500")
    print("same rank order for first N:", [(n, bool((ht[:n] == rt[:n]).all())) for n in (10, 50, 100, 300, 1000, 1500)])
    print("score gap at rank 1500 boundary (ref):", (torch.topk(r_cls, 1501)[0][-2:]).tolist())
    # how many exact ties among the top-1500 scores?
    vals = torch.topk(r_cls, 1500)[0]
    print("distinct values among top-1500:", vals.unique().numel())
