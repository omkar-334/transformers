"""End-to-end: CoDetrImageProcessor + converted model -> detections on the COCO cats image (fp32, CPU)."""
import io, urllib.request
import torch
from PIL import Image
from transformers import CoDetrImageProcessor, CoDetrForObjectDetection

p = CoDetrImageProcessor()
print("size:", p.size.shortest_edge, p.size.longest_edge, "divisor:", p.size_divisor)
img = Image.open(io.BytesIO(urllib.request.urlopen("http://images.cocodataset.org/val2017/000000039769.jpg").read())).convert("RGB")
# keep the run small on CPU: same aspect ratio rules, smaller target
p_small = CoDetrImageProcessor(size={"shortest_edge": 640, "longest_edge": 1024})
inputs = p_small(images=img, return_tensors="pt")
print({k: tuple(v.shape) for k, v in inputs.items()}, "mask valid px:", int(inputs["pixel_mask"].sum()))
assert inputs["pixel_values"].shape[-1] % 32 == 0 and inputs["pixel_values"].shape[-2] % 32 == 0
model = CoDetrForObjectDetection.from_pretrained("./research/codetr-work/ckpt/co-detr-vit-large-coco-hf").eval()
with torch.no_grad():
    out = model(**inputs)
res = p_small.post_process_object_detection(out, threshold=0.5, target_sizes=[img.size[::-1]])[0]
for s, l, b in zip(res["scores"], res["labels"], res["boxes"]):
    print(f"{model.config.id2label[int(l)]:8s} {float(s):.3f} {[round(float(v), 1) for v in b]}")
