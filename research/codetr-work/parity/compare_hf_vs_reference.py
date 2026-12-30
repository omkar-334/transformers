"""Stage-by-stage parity: HF CoDetrForObjectDetection (converted ckpt) vs the pure-PyTorch reference of the original."""
import io, sys, time, urllib.request
sys.path.insert(0, "./research/codetr-work/parity")
import numpy as np
import torch
from PIL import Image
from reference_codetr import CoDETRReference, load_original_checkpoint
from transformers import CoDetrForObjectDetection

SHORT = int(sys.argv[1]) if len(sys.argv) > 1 else 640
torch.manual_seed(0)
ref = CoDETRReference().eval()
load_original_checkpoint(ref, "./research/codetr-work/ckpt/vit-large-coco/pytorch_model.pth")
hf = CoDetrForObjectDetection.from_pretrained("./research/codetr-work/ckpt/co-detr-vit-large-coco-hf").eval()
import os
if os.environ.get("EXACT_ROPE") == "1":
    # the original ckpt stores the window rope tables with reduced precision; HF recomputes them exactly.
    from reference_codetr import _rope_freqs
    cos, sin = _rope_freqs(24, 24)
    ref.backbone.rope_win.freqs_cos.copy_(cos); ref.backbone.rope_win.freqs_sin.copy_(sin)
    print("reference: window rope tables replaced by exact fp32 values")
if os.environ.get("DOUBLE") == "1":
    ref, hf = ref.double(), hf.double()
    print("running both models in float64")

img = Image.open(io.BytesIO(urllib.request.urlopen("http://images.cocodataset.org/val2017/000000039769.jpg").read())).convert("RGB")
w, h = img.size
s = min(SHORT / min(w, h), 1024 / max(w, h))
nw, nh = int(w * s + 0.5), int(h * s + 0.5)
x = torch.from_numpy(np.asarray(img.resize((nw, nh), Image.BILINEAR)).copy()).permute(2, 0, 1).float()
x = (x - torch.tensor([123.675, 116.28, 103.53])[:, None, None]) / torch.tensor([58.395, 57.12, 57.375])[:, None, None]
H, W = (nh + 31) // 32 * 32, (nw + 31) // 32 * 32
pix = torch.nn.functional.pad(x, (0, W - nw, 0, H - nh))[None]
if os.environ.get("DOUBLE") == "1":
    pix = pix.double()
mask = torch.zeros(1, H, W, dtype=torch.bool); mask[:, nh:, :] = True; mask[:, :, nw:] = True  # True = padding
print("input", tuple(pix.shape), "valid", (nh, nw))

rows = []
def cmp(name, a, b):
    a, b = a.float(), b.float()
    d = (a - b).abs()
    rows.append((name, tuple(a.shape), d.max().item(), d.mean().item(), b.abs().max().item()))

with torch.no_grad():
    t = time.time()
    # ---- reference
    r_bb = ref.backbone(pix)[0]
    r_neck = ref.neck([r_bb])
    r_logits, r_coords, dbg = ref.query_head(r_neck, mask, return_debug=True)
    # ---- HF
    pixel_mask = (~mask).long()
    out = hf(pix, pixel_mask=pixel_mask)
    h_bb = hf.model.backbone(pix).last_hidden_state
    h_neck = hf.model.neck(h_bb)
    print("both forwards done in", round(time.time() - t, 1), "s")

cmp("backbone", h_bb, r_bb)
for i, (a, b) in enumerate(zip(h_neck, r_neck)):
    cmp(f"neck.p{i + 2}", a, b)
cmp("encoder memory", out.encoder_last_hidden_state, dbg["memory"])
cmp("two-stage topk coords (logits)", out.enc_outputs_coord_logits, dbg["topk_coords"])
# topk selection must be identical
ref_idx = dbg["topk_idx"]
cmp("init reference points", out.init_reference_points, dbg["topk_coords"].sigmoid())
# per-layer outputs
hs, refs = out.intermediate_hidden_states, out.intermediate_reference_points
from transformers.models.deformable_detr.modeling_deformable_detr import inverse_sigmoid
for l in range(6):
    lg = hf.model.class_embed[l](hs[:, l])
    bx = (hf.model.bbox_embed[l](hs[:, l]) + inverse_sigmoid(refs[:, l], eps=1e-3)).sigmoid()
    cmp(f"decoder layer {l} logits", lg, r_logits[l])
    cmp(f"decoder layer {l} boxes", bx, r_coords[l])
cmp("FINAL logits", out.logits, r_logits[-1])
cmp("FINAL pred_boxes", out.pred_boxes, r_coords[-1])

print(f"{'stage':36s} {'shape':24s} {'max|diff|':>11s} {'mean|diff|':>11s} {'max|ref|':>10s}")
for r in rows:
    print(f"{r[0]:36s} {str(r[1]):24s} {r[2]:11.2e} {r[3]:11.2e} {r[4]:10.2e}")

# detections: same top-100 (query, class) pairs?
def topk(lg, bx, k=100):
    sc, idx = lg[0].sigmoid().flatten().topk(k)
    return sc, idx
sh, ih = topk(out.logits, out.pred_boxes); sr, ir = topk(r_logits[-1], r_coords[-1])
print("top-100 detection index sets identical:", set(ih.tolist()) == set(ir.tolist()),
      "| max score diff:", (sh - sr).abs().max().item())
print("top-5 scores HF :", [round(v, 4) for v in sh[:5].tolist()])
print("top-5 scores ref:", [round(v, 4) for v in sr[:5].tolist()])
