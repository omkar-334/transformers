import os, io, torch, time
for l in open("./.env"):
    if "=" in l and not l.startswith("#"):
        k, v = l.strip().split("=", 1); os.environ[k.strip()] = v.strip().strip('"')
os.environ["HF_TOKEN"] = os.environ["HUGGINGFACE_API_KEY"]
from datasets import load_dataset, Image as HFImage
from PIL import Image
from torchvision import transforms as T
import timm
from transformers import Beit3ForImageClassification
ds = load_dataset("mrm8488/ImageNet1K-val", split="train", streaming=True).cast_column("image", HFImage(decode=False))
tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
hf = Beit3ForImageClassification.from_pretrained("./research/beit3-ref/converted/beit3-base-in1k").eval()
tm = timm.create_model("beit3_base_patch16_224.in22k_ft_in1k", pretrained=True).eval()
N = hf_c = tm_c = agree = 0; xs, ys = [], []; t0 = time.time()
def flush():
    global N, hf_c, tm_c, agree, xs, ys
    if not xs: return
    x = torch.stack(xs); y = torch.tensor(ys)
    with torch.no_grad(): a = hf(pixel_values=x).logits.argmax(-1); b = tm(x).argmax(-1)
    N += len(y); hf_c += (a == y).sum().item(); tm_c += (b == y).sum().item(); agree += (a == b).sum().item(); xs, ys = [], []
for i, ex in enumerate(ds):
    if i % 50: continue
    xs.append(tf(Image.open(io.BytesIO(ex["image"]["bytes"])).convert("RGB"))); ys.append(ex["label"])
    if len(xs) == 50: flush(); print(f"{N} imgs  HF top1 {hf_c/N:.4f}  timm top1 {tm_c/N:.4f}  HF==timm {agree/N:.4f}  ({time.time()-t0:.0f}s)", flush=True)
flush(); print(f"FINAL {N} imgs  HF top1 {hf_c/N:.4f}  timm top1 {tm_c/N:.4f}  HF==timm pred agreement {agree/N:.4f}  (published base top-1: 0.854)")
