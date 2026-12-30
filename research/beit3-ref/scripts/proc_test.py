import torch, io, urllib.request, sys
from PIL import Image
from transformers import AutoProcessor, ViTImageProcessor, XLMRobertaTokenizer, Beit3Processor
tok = XLMRobertaTokenizer.from_pretrained("./research/beit3-ref/tok")
ip = ViTImageProcessor(size={"height": 480, "width": 480}, resample=3, image_mean=[0.5]*3, image_std=[0.5]*3)
proc = Beit3Processor(image_processor=ip, tokenizer=tok)
proc.save_pretrained("./research/beit3-ref/converted/proc-test")
p2 = AutoProcessor.from_pretrained("./research/beit3-ref/converted/proc-test")
print(type(p2).__name__, type(p2.image_processor).__name__, type(p2.tokenizer).__name__)
img = Image.open(io.BytesIO(urllib.request.urlopen("http://images.cocodataset.org/val2017/000000039769.jpg").read())).convert("RGB")
out = p2(images=img, text=["two cats on a couch", "a dog"], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
print({k: tuple(v.shape) for k, v in out.items()}, out["attention_mask"].sum(-1).tolist(), out["input_ids"][0][:10].tolist(), out["pixel_values"].min().item(), out["pixel_values"].max().item())
# compare with torchvision original eval transform
from torchvision import transforms as T
tf = T.Compose([T.Resize((480,480), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize((.5,.5,.5),(.5,.5,.5))])
print("pixel max|diff| vs original transform:", (tf(img) - out["pixel_values"][0]).abs().max().item())
