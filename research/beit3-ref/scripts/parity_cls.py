import sys, torch, io, urllib.request
from PIL import Image
sys.path.insert(0, "./research/beit3-ref/scripts")
from ref_load import get_config
from torchscale.model.BEiT3 import BEiT3
import torch.nn as nn
from transformers import Beit3ForImageClassification
import timm
W = "./research/beit3-ref/weights/beit3_base_patch16_224_in1k.pth"
img = Image.open(io.BytesIO(urllib.request.urlopen("http://images.cocodataset.org/val2017/000000039769.jpg").read())).convert("RGB")
from torchvision import transforms as T
tf = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
px = tf(img).unsqueeze(0)
# original
sd = torch.load(W, map_location="cpu"); sd = sd.get("model", sd)
ref = BEiT3(get_config("base", normalize_output=False)).eval()
ref.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith("beit3.")})
fc_norm = nn.LayerNorm(768); fc_norm.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("fc_norm.")})
head = nn.Linear(768, 1000); head.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("head.")})
with torch.no_grad():
    x = ref(textual_tokens=None, visual_tokens=px)["encoder_out"]
    ref_logits = head(fc_norm(x[:, 1:].mean(1)))
# HF
hf = Beit3ForImageClassification.from_pretrained("./research/beit3-ref/converted/beit3-base-in1k").eval()
with torch.no_grad(): hf_logits = hf(pixel_values=px).logits
# timm
tm = timm.create_model("beit3_base_patch16_224.in22k_ft_in1k", pretrained=True).eval()
with torch.no_grad(): tm_logits = tm(px)
print("HF vs original max|diff|:", (hf_logits - ref_logits).abs().max().item())
print("HF vs timm     max|diff|:", (hf_logits - tm_logits).abs().max().item())
print("original vs timm max|diff|:", (ref_logits - tm_logits).abs().max().item())
for n, l in [("HF", hf_logits), ("orig", ref_logits), ("timm", tm_logits)]:
    p = l.softmax(-1)[0]; t = p.topk(3); print(n, t.indices.tolist(), [round(v, 4) for v in t.values.tolist()])
