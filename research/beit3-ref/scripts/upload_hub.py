import os, sys
sys.path.insert(0, "./research/beit3-ref/scripts")
from huggingface_hub import HfApi
from stage_hub import SPECS, S, USER
api = HfApi(token=os.environ["HUGGINGFACE_API_KEY"])
USAGE = {
 "feature-extraction": '''```python
import torch
from PIL import Image
from transformers import AutoProcessor, Beit3Model

processor = AutoProcessor.from_pretrained("{id}")
model = Beit3Model.from_pretrained("{id}")
image = Image.open("cats.jpg")
inputs = processor(images=image, text=["two cats on a couch"], padding="max_length", max_length=64, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)  # joint image-text encoding: [image tokens | text tokens]
```''',
 "image-classification": '''```python
import torch
from PIL import Image
from transformers import AutoImageProcessor, Beit3ForImageClassification

processor = AutoImageProcessor.from_pretrained("{id}")
model = Beit3ForImageClassification.from_pretrained("{id}")
inputs = processor(images=Image.open("cats.jpg"), return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits
print(model.config.id2label[logits.argmax(-1).item()])
```''',
 "zero-shot-image-classification": '''```python
import torch
from PIL import Image
from transformers import AutoProcessor, Beit3ForImageTextRetrieval

processor = AutoProcessor.from_pretrained("{id}")
model = Beit3ForImageTextRetrieval.from_pretrained("{id}")
texts = ["two cats lying on a pink couch", "a dog running on the beach", "a plate of food"]
inputs = processor(images=Image.open("cats.jpg"), text=texts, padding="max_length", max_length=64, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)
print(outputs.logits_per_image.softmax(-1))
```''',
 "visual-question-answering": '''```python
import torch
from PIL import Image
from transformers import AutoProcessor, Beit3ForVisualQuestionAnswering

processor = AutoProcessor.from_pretrained("{id}")
model = Beit3ForVisualQuestionAnswering.from_pretrained("{id}")
inputs = processor(images=Image.open("cats.jpg"), text=["What are the cats doing?"], padding="max_length", max_length=64, return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits
answer_id = logits.argmax(-1).item()  # index into the original VQAv2 `answer2label.txt`
```''',
 "image-text-to-text": '''```python
import torch
from PIL import Image
from transformers import AutoProcessor, Beit3ForVisualReasoning

processor = AutoProcessor.from_pretrained("{id}")
model = Beit3ForVisualReasoning.from_pretrained("{id}")
image_a, image_b = Image.open("a.jpg"), Image.open("b.jpg")
text = processor(text=["There are two cats."], padding="max_length", max_length=64, return_tensors="pt")
pixel_values = torch.stack([processor.image_processor(image_a, return_tensors="pt").pixel_values,
                            processor.image_processor(image_b, return_tensors="pt").pixel_values], dim=1)[0]  # (batch, 2, C, H, W)
with torch.no_grad():
    logits = model(input_ids=text.input_ids, attention_mask=text.attention_mask, pixel_values=pixel_values).logits
```''',
 "image-to-text": '''```python
import torch
from PIL import Image
from transformers import AutoProcessor, Beit3ForCaptioning

processor = AutoProcessor.from_pretrained("{id}")
model = Beit3ForCaptioning.from_pretrained("{id}")
pixel_values = processor(images=Image.open("cats.jpg"), return_tensors="pt").pixel_values
input_ids = torch.tensor([[model.config.bos_token_id]])
generated = model.generate(input_ids=input_ids, pixel_values=pixel_values, max_new_tokens=20, do_sample=False)
print(processor.tokenizer.decode(generated[0], skip_special_tokens=True))
```''',
}
for repo, pth, task, size, img, kind, desc, tag in SPECS:
    rid = f"{USER}/{repo}"
    card = f"""---
library_name: transformers
license: mit
pipeline_tag: {tag}
tags:
- beit3
---

# {repo}

{desc}

BEiT-3 ([Image as a Foreign Language: BEiT Pretraining for All Vision and Vision-Language Tasks](https://arxiv.org/abs/2208.10442)) is a Multiway Transformer pre-trained with masked data modeling on images, text and image-text pairs.
This repository holds the original Microsoft checkpoint [`{pth}.pth`](https://github.com/microsoft/unilm/tree/master/beit3#pretrained-models) converted to the Transformers format
with `convert_beit3_original_to_pytorch.py` (task `{task}`, size `{size}`, image size {img}). Numerical parity with the original implementation was verified on CPU and GPU.

> Temporary home used while the Transformers integration (huggingface/transformers#22178) is under review; the weights are not modified, original license: MIT.

## Usage

{USAGE[tag].format(id=rid)}
"""
    open(S + repo + "/README.md", "w").write(card)
    api.create_repo(rid, repo_type="model", exist_ok=True, private=False)
    info = api.upload_folder(folder_path=S + repo, repo_id=rid, repo_type="model", commit_message="Upload converted BEiT-3 checkpoint")
    print("uploaded", rid, flush=True)
