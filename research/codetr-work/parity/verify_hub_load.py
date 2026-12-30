"""Load the uploaded checkpoint from the Hub *anonymously* (no token, empty cache) and run the cats image."""
import io, os, urllib.request
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection

REPO = "omkar334/co-detr-vit-large-coco-hf"
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGINGFACE_API_KEY", None)
processor = AutoImageProcessor.from_pretrained(REPO)
model = AutoModelForObjectDetection.from_pretrained(REPO).eval()
print(type(processor).__name__, type(model).__name__, processor.size.shortest_edge, processor.size.longest_edge)
image = Image.open(io.BytesIO(urllib.request.urlopen("http://images.cocodataset.org/val2017/000000039769.jpg").read())).convert("RGB")
# smaller target scale to keep the CPU run short; same aspect-ratio logic
small = type(processor)(size={"shortest_edge": 640, "longest_edge": 1024})
inputs = small(images=image, return_tensors="pt")
with torch.no_grad():
    out = model(**inputs)
res = small.post_process_object_detection(out, threshold=0.5, target_sizes=[image.size[::-1]])[0]
for s, l, b in zip(res["scores"], res["labels"], res["boxes"]):
    print(model.config.id2label[int(l)], round(float(s), 3), [round(float(v), 1) for v in b])
