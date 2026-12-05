<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was published in HF papers on 2025-08-13 and contributed to Hugging Face Transformers on 2026-11-30.*

# DINOv3 DETR

## Overview

DINOv3 DETR is the object detection head released with [DINOv3](https://huggingface.co/papers/2508.10104). It places a
modified [Plain-DETR](https://huggingface.co/papers/2308.01904) detector on top of a [DINOv3 ViT](./dinov3)
backbone and reaches state-of-the-art COCO detection with a ViT-7B backbone.

Compared with DETR / Deformable DETR, the model:

- builds a **single-scale** feature map by concatenating the outputs of several backbone blocks on the channel axis.
  The image is additionally split in `num_windows x num_windows` crops that are processed independently by the
  backbone, and stitched back together with a globally resized pass;
- uses a 6-layer post-norm transformer encoder and **two-stage** proposal generation on a 4-level pyramid (strides
  8, 16, 32, 64), with learned content queries and positional queries derived from the selected proposals
  (mixed query selection);
- uses a pre-norm decoder whose cross-attention is **global** (every query attends to the whole feature map) with a
  decomposed relative position bias computed from the query's reference box;
- predicts boxes as re-parameterised deltas w.r.t. the reference box in absolute coordinates, with iterative
  refinement and "look forward twice";
- is trained with **hybrid matching**: one-to-one queries (used at inference) plus extra one-to-many queries (training
  only).

> [!WARNING]
> The DINOv3 code and weights are distributed under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).
> A copy of it has to accompany any redistribution of the (converted) weights. The detection checkpoint is available
> from [Meta's download page](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/).

Original code: [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) (`dinov3/eval/detection`).

## Usage

[`Dinov3DetrImageProcessor`] resizes images so that the shortest side is 2048 pixels (the evaluation resolution of the
DINOv3 paper, appendix D.9; the longest side is capped at 4096) and applies ImageNet mean / std normalisation. The paper
does not state the normalisation constants nor a cap for the longest side, and the released code does not publish its
evaluation transforms. The model pads inputs internally to a multiple of the patch size and normalises boxes by the
size of each non-padded image.

The checkpoint is converted with `src/transformers/models/dinov3_detr/convert_dinov3_detr_to_hf.py`:

```bash
python -m transformers.models.dinov3_detr.convert_dinov3_detr_to_hf \
    --checkpoint_path dinov3_vit7b16_coco2017_detr_head-b0235ff7.pth \
    --pytorch_dump_folder_path ./dinov3-vit7b16-detr-coco
```

```python
import torch
from transformers import Dinov3DetrForObjectDetection, Dinov3DetrImageProcessor

path = "omkar334/dinov3-vit7b16-detr-coco"  # converted checkpoint, or the folder written by the conversion script
image_processor = Dinov3DetrImageProcessor.from_pretrained(path)
model = Dinov3DetrForObjectDetection.from_pretrained(path, dtype=torch.bfloat16).eval()
inputs = image_processor(images=image, return_tensors="pt").to(model.dtype)
with torch.no_grad():
    outputs = model(**inputs)
scores = outputs.logits.sigmoid()  # (batch, num_queries_one2one, num_labels)
boxes = outputs.pred_boxes  # (center_x, center_y, width, height), normalised by the size of each non-padded image
```

To get boxes and labels, post-process with the image processor (this mirrors the original `PostProcess`: top-k over
queries x classes of the sigmoid scores; `top_k` defaults to 100, which is what COCO evaluation counts, while Meta's
released `PostProcess` keeps 1500):

```python
results = image_processor.post_process_object_detection(
    outputs, threshold=0.5, target_sizes=[(image.height, image.width)]
)
```

Labels (`class_labels` and normalised `cxcywh` `boxes`, as for DETR) can be passed to compute the loss: Plain-DETR
"re-parameterised" Hungarian matching and focal / L1-on-deltas / GIoU losses, with auxiliary, first-stage and one-to-many
(hybrid matching, `k_one2many` repeats) terms.

In training mode the one-to-many queries are also run (`logits_one2many`, `pred_boxes_one2many`); the model only uses
the one-to-one queries in evaluation mode. Note that the DINOv3 backbone applies random RoPE augmentation in
training mode, keep the backbone in `eval()` (and frozen, as in the original recipe) when training the head.

## Dinov3DetrConfig

[[autodoc]] Dinov3DetrConfig

## Dinov3DetrImageProcessor

[[autodoc]] Dinov3DetrImageProcessor
    - preprocess
    - post_process_object_detection

## Dinov3DetrImageProcessorPil

[[autodoc]] Dinov3DetrImageProcessorPil
    - preprocess
    - post_process_object_detection

## Dinov3DetrModel

[[autodoc]] Dinov3DetrModel
    - forward

## Dinov3DetrForObjectDetection

[[autodoc]] Dinov3DetrForObjectDetection
    - forward
