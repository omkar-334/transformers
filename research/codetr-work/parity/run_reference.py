"""Load the original ckpt into the pure-PyTorch reference, run a COCO image, print detections."""
import sys, time, urllib.request, io
sys.path.insert(0, "./research/codetr-work/parity")
import torch
from PIL import Image
from reference_codetr import CoDETRReference, load_original_checkpoint, postprocess

CKPT = "./research/codetr-work/ckpt/vit-large-coco/pytorch_model.pth"
URL = "http://images.cocodataset.org/val2017/000000039769.jpg"  # two cats on a couch
SHORT, MAXLONG = int(sys.argv[1]) if len(sys.argv) > 1 else 640, 1024

torch.manual_seed(0)
m = CoDETRReference().eval()
print("ignored train-only keys:", load_original_checkpoint(m, CKPT))

img = Image.open(io.BytesIO(urllib.request.urlopen(URL).read())).convert("RGB")
w, h = img.size
s = min(SHORT / min(w, h), MAXLONG / max(w, h))
nw, nh = int(w * s + 0.5), int(h * s + 0.5)
img_r = img.resize((nw, nh), Image.BILINEAR)
x = torch.from_numpy(__import__("numpy").asarray(img_r).copy()).permute(2, 0, 1).float()
mean = torch.tensor([123.675, 116.28, 103.53])[:, None, None]
std = torch.tensor([58.395, 57.12, 57.375])[:, None, None]
x = (x - mean) / std
H, W = (nh + 31) // 32 * 32, (nw + 31) // 32 * 32
pix = torch.nn.functional.pad(x, (0, W - nw, 0, H - nh))[None]
mask = torch.ones(1, H, W, dtype=torch.bool)
mask[:, :nh, :nw] = False
print("input", tuple(pix.shape), "valid", (nh, nw))
t = time.time()
logits, coords = m(pix, mask)
print("fwd s:", round(time.time() - t, 1), logits.shape, coords.shape)
boxes, scores, labels = postprocess(logits[-1, 0], coords[-1, 0], (nh, nw), max_per_img=20)
boxes = boxes / torch.tensor([s, s, s, s])
for b, sc, l in zip(boxes[:8], scores[:8], labels[:8]):
    print(int(l), round(float(sc), 3), [round(float(v), 1) for v in b])
