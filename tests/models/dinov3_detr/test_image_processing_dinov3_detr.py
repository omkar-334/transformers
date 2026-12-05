# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Testing suite for the DINOv3 DETR image processor."""

import unittest

import numpy as np

from transformers.testing_utils import require_torch, require_vision
from transformers.utils import is_torch_available, is_vision_available


if is_torch_available():
    import torch

    from transformers.models.dinov3_detr.modeling_dinov3_detr import Dinov3DetrObjectDetectionOutput

if is_vision_available():
    from PIL import Image

    from transformers import Dinov3DetrImageProcessor


@require_torch
@require_vision
class Dinov3DetrImageProcessingTest(unittest.TestCase):
    def test_default_size_is_the_paper_evaluation_resolution(self):
        processor = Dinov3DetrImageProcessor()
        self.assertEqual((processor.size.shortest_edge, processor.size.longest_edge), (2048, 4096))
        image = Image.fromarray(np.random.randint(0, 255, (60, 80, 3), dtype=np.uint8))
        pixel_values = processor(images=image, return_tensors="pt")["pixel_values"]
        self.assertEqual(tuple(pixel_values.shape[-2:]), (2048, 2730))

    def test_preprocess_resizes_normalises_and_pads(self):
        processor = Dinov3DetrImageProcessor(size={"height": 64, "width": 48})
        images = [Image.fromarray((np.random.rand(40, 30, 3) * 255).astype("uint8")) for _ in range(2)]
        inputs = processor(images=images, return_tensors="pt")
        self.assertEqual(inputs["pixel_values"].shape, (2, 3, 64, 48))
        self.assertEqual(inputs["pixel_mask"].shape, (2, 64, 48))

    def test_post_process_object_detection(self):
        processor = Dinov3DetrImageProcessor()
        logits = torch.full((1, 3, 2), -10.0)
        logits[0, 1, 1] = 5.0
        logits[0, 2, 0] = 2.0
        boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.4, 0.2], [0.25, 0.5, 0.5, 1.0]]])
        outputs = Dinov3DetrObjectDetectionOutput(logits=logits, pred_boxes=boxes)
        results = processor.post_process_object_detection(outputs, threshold=0.5, target_sizes=[(100, 200)])[0]
        self.assertEqual(results["labels"].tolist(), [1, 0])
        torch.testing.assert_close(results["boxes"][0], torch.tensor([60.0, 40.0, 140.0, 60.0]), atol=1e-3, rtol=0)
        torch.testing.assert_close(results["boxes"][1], torch.tensor([0.0, 0.0, 100.0, 100.0]), atol=1e-3, rtol=0)
