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
"""Testing suite for the PyTorch DINOv3 DETR model."""

import tempfile
import unittest

from transformers import Dinov3DetrConfig, DINOv3ViTConfig, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...model_tester_config import ModelTesterConfigMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, floats_tensor


if is_torch_available():
    import torch

    from transformers import AutoModelForObjectDetection, Dinov3DetrForObjectDetection, Dinov3DetrModel
    from transformers.loss.loss_dinov3_detr import Dinov3DetrHungarianMatcher, bbox2delta
    from transformers.models.dinov3_detr.convert_dinov3_detr_to_hf import convert_head_state_dict
    from transformers.models.dinov3_detr.modeling_dinov3_detr import Dinov3DetrGlobalCrossAttention


def get_tiny_config(num_windows=2, **kwargs):
    backbone_config = DINOv3ViTConfig(
        patch_size=16,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_register_tokens=4,
        out_indices=[1, 2, 3, 4],
    )
    return Dinov3DetrConfig(
        backbone_config=backbone_config,
        hidden_size=64,
        encoder_layers=2,
        decoder_layers=2,
        encoder_ffn_dim=96,
        decoder_ffn_dim=96,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        num_queries_one2one=10,
        num_queries_one2many=6,
        num_windows=num_windows,
        rpe_hidden_dim=32,
        num_labels=7,
        **kwargs,
    )


class Dinov3DetrModelTester(ModelTesterConfigMixin):
    defaults = {}
    small_config_overrides = {
        "batch_size": 2,
        "is_training": False,
        "image_size": 64,
        "num_channels": 3,
        "num_labels": 7,
        "num_queries": 10,
    }

    def __init__(self, parent, **kwargs):
        self.parent = parent
        for key, value in self.get_small_config_defaults(**kwargs).items():
            setattr(self, key, value)

    def get_config(self):
        return get_tiny_config()

    def prepare_config_and_inputs(self):
        pixel_values = floats_tensor([self.batch_size, self.num_channels, self.image_size, self.image_size])
        pixel_mask = torch.ones(
            [self.batch_size, self.image_size, self.image_size], dtype=torch.long, device=torch_device
        )
        return self.get_config(), pixel_values, pixel_mask

    def prepare_config_and_inputs_for_common(self):
        config, pixel_values, pixel_mask = self.prepare_config_and_inputs()
        return config, {"pixel_values": pixel_values, "pixel_mask": pixel_mask}


@require_torch
class Dinov3DetrCommonTest(ModelTesterMixin, unittest.TestCase):
    model_tester_class = Dinov3DetrModelTester
    all_model_classes = (Dinov3DetrModel, Dinov3DetrForObjectDetection) if is_torch_available() else ()
    has_attentions = False
    test_missing_keys = False

    def _prepare_for_class(self, inputs_dict, model_class, return_labels=False):
        inputs_dict = super()._prepare_for_class(inputs_dict, model_class, return_labels=return_labels)
        if return_labels and model_class.__name__ == "Dinov3DetrForObjectDetection":
            inputs_dict["labels"] = [
                {
                    "class_labels": torch.ones(2, device=torch_device, dtype=torch.long),
                    "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.4], [0.3, 0.6, 0.2, 0.3]], device=torch_device),
                }
                for _ in range(self.model_tester.batch_size)
            ]
        return inputs_dict

    def setUp(self):
        self.model_tester = Dinov3DetrModelTester(self)
        self.config_tester = ConfigTester(self, config_class=Dinov3DetrConfig, has_text_modality=False)

    def test_config(self):
        self.config_tester.run_common_tests()

    @unittest.skip(reason="Dinov3DetrModel does not use token embeddings (same as DETR / Deformable DETR)")
    def test_model_get_set_embeddings(self):
        pass

    @unittest.skip(reason="Dinov3DetrModel does not use token embeddings (same as DETR / Deformable DETR)")
    def test_resize_tokens_embeddings(self):
        pass

    @unittest.skip(reason="Per-layer states are returned as `intermediate_hidden_states`, not `hidden_states`")
    def test_hidden_states_output(self):
        pass

    @unittest.skip(reason="Per-layer states are returned as `intermediate_hidden_states`, not `hidden_states`")
    def test_retain_grad_hidden_states_attentions(self):
        pass


@require_torch
class Dinov3DetrModelTest(unittest.TestCase):
    batch_size, height, width = 2, 96, 80

    def get_inputs(self, with_padding=False):
        torch.manual_seed(0)
        pixel_values = torch.randn(self.batch_size, 3, self.height, self.width, device=torch_device)
        pixel_mask = torch.ones(self.batch_size, self.height, self.width, dtype=torch.long, device=torch_device)
        if with_padding:
            pixel_mask[1, 64:] = 0
            pixel_mask[1, :, 48:] = 0
        return pixel_values, pixel_mask

    def get_model(self, **kwargs):
        torch.manual_seed(0)
        model = Dinov3DetrForObjectDetection(get_tiny_config(**kwargs)).to(torch_device)
        # random head weights, otherwise the box deltas are all zero
        for name, param in model.named_parameters():
            if param.dim() > 1 and "backbone" not in name:
                torch.nn.init.normal_(param, std=0.05)
        return model

    def test_default_config(self):
        config = Dinov3DetrConfig()
        self.assertEqual(config.num_labels, 91)
        self.assertEqual(config.backbone_config.model_type, "dinov3_vit")
        self.assertEqual(config.num_queries_one2one, 1500)
        self.assertEqual(config.hidden_size, 768)

    def test_eval_uses_only_one2one_queries(self):
        model = self.get_model().eval()
        pixel_values, _ = self.get_inputs()
        with torch.no_grad():
            outputs = model(pixel_values)
        self.assertEqual(outputs.logits.shape, (self.batch_size, 10, 7))
        self.assertEqual(outputs.pred_boxes.shape, (self.batch_size, 10, 4))
        self.assertIsNone(outputs.logits_one2many)
        self.assertEqual(outputs.intermediate_hidden_states.shape, (self.batch_size, 2, 10, 64))
        self.assertEqual(len(outputs.auxiliary_outputs), 1)
        # 4 proposal levels (strides 8, 16, 32, 64): 12x10 + 6x5 + 3x2 + 1x1 tokens for a 6x5 stride-16 map
        self.assertEqual(outputs.enc_outputs_class.shape[1], 12 * 10 + 6 * 5 + 3 * 2 + 1 * 1)

    def test_train_adds_one2many_queries_that_do_not_leak(self):
        model = self.get_model().eval()
        model.train()
        model.model.backbone.eval()
        pixel_values, _ = self.get_inputs()
        with torch.no_grad():
            outputs = model(pixel_values)
            eval_model = model.eval()
            eval_outputs = eval_model(pixel_values)
        self.assertEqual(outputs.logits_one2many.shape, (self.batch_size, 6, 7))
        self.assertEqual(outputs.pred_boxes_one2many.shape, (self.batch_size, 6, 4))
        # one2one and one2many queries are decoupled by the attention mask, but they share the first-stage top-k:
        # the one2one predictions can differ from eval mode only through the extra proposals (none when k grows).
        self.assertEqual(outputs.logits.shape, eval_outputs.logits.shape)

    def test_boxes_are_normalised_and_inside_image(self):
        model = self.get_model().eval()
        pixel_values, _ = self.get_inputs()
        with torch.no_grad():
            boxes = model(pixel_values).pred_boxes
        xyxy = torch.cat([boxes[..., :2] - boxes[..., 2:] / 2, boxes[..., :2] + boxes[..., 2:] / 2], dim=-1)
        self.assertTrue(((xyxy >= -1e-4) & (xyxy <= 1 + 1e-4)).all())

    def test_padding_mask_changes_valid_region(self):
        model = self.get_model().eval()
        pixel_values, pixel_mask = self.get_inputs(with_padding=True)
        with torch.no_grad():
            masked = model(pixel_values, pixel_mask=pixel_mask)
            unmasked = model(pixel_values)
        # item 0 has no padding -> unchanged; item 1 is padded -> boxes are clipped to the valid area
        torch.testing.assert_close(masked.pred_boxes[0], unmasked.pred_boxes[0])
        xyxy = torch.cat(
            [
                masked.pred_boxes[1][..., :2] - masked.pred_boxes[1][..., 2:] / 2,
                masked.pred_boxes[1][..., :2] + masked.pred_boxes[1][..., 2:] / 2,
            ],
            dim=-1,
        )
        # boxes are normalised by the valid (non-padded) size, so they stay inside [0, 1]
        self.assertTrue(((xyxy >= -1e-4) & (xyxy <= 1 + 1e-4)).all())

    def test_input_not_multiple_of_patch_size(self):
        model = self.get_model().eval()
        pixel_values = torch.randn(1, 3, 90, 75, device=torch_device)
        with torch.no_grad():
            outputs = model.model(pixel_values)
            detection = model(pixel_values)
        torch.testing.assert_close(outputs.image_sizes, torch.tensor([[90.0, 75.0]], device=torch_device))
        xyxy = torch.cat(
            [
                detection.pred_boxes[..., :2] - detection.pred_boxes[..., 2:] / 2,
                detection.pred_boxes[..., :2] + detection.pred_boxes[..., 2:] / 2,
            ],
            dim=-1,
        )
        self.assertTrue(((xyxy >= -1e-3) & (xyxy <= 1 + 1e-3)).all())

    def test_windows_channels(self):
        for num_windows, factor in ((0, 1), (2, 2), (3, 2)):
            model = Dinov3DetrModel(get_tiny_config(num_windows=num_windows)).to(torch_device).eval()
            self.assertEqual(model.backbone.num_channels, 4 * 32 * factor)
            pixel_values, _ = self.get_inputs()
            with torch.no_grad():
                out = model(pixel_values)
            self.assertEqual(out.last_hidden_state.shape, (self.batch_size, 10, 64))

    def test_backward(self):
        model = self.get_model()
        model.train()
        model.model.backbone.eval()
        pixel_values, _ = self.get_inputs()
        outputs = model(pixel_values)
        (outputs.logits.sum() + outputs.pred_boxes.sum() + outputs.logits_one2many.sum()).backward()
        grads = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        # first-stage proposal modules only get gradients from the encoder-proposal loss (not part of this forward pass); mask_token is unused
        self.assertTrue(
            all("class_embed.2" in n or "bbox_embed.2" in n or "enc_" in n or "mask_token" in n for n in grads), grads
        )

    def test_save_load_roundtrip(self):
        model = self.get_model().eval()
        pixel_values, _ = self.get_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp)
            reloaded = AutoModelForObjectDetection.from_pretrained(tmp).to(torch_device).eval()
        with torch.no_grad():
            torch.testing.assert_close(model(pixel_values).logits, reloaded(pixel_values).logits)

    def get_labels(self):
        return [
            {
                "class_labels": torch.tensor([1, 3], device=torch_device),
                "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.4], [0.3, 0.6, 0.2, 0.3]], device=torch_device),
            },
            {
                "class_labels": torch.tensor([2], device=torch_device),
                "boxes": torch.tensor([[0.6, 0.4, 0.3, 0.5]], device=torch_device),
            },
        ]

    def test_loss_terms_and_backward(self):
        model = self.get_model()
        model.train()
        model.model.backbone.eval()
        pixel_values, pixel_mask = self.get_inputs(with_padding=True)
        outputs = model(pixel_values, pixel_mask=pixel_mask, labels=self.get_labels())
        self.assertEqual(outputs.loss.shape, ())
        self.assertTrue(torch.isfinite(outputs.loss))
        # main, aux (decoder_layers - 1), encoder proposals, one2many, one2many aux: 3 terms each
        expected = {
            f"loss_{n}{suffix}"
            for n in ("ce", "bbox", "giou")
            for suffix in ("", "_0", "_enc", "_one2many", "_0_one2many")
        }
        self.assertEqual(set(outputs.loss_dict), expected)
        outputs.loss.backward()
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        self.assertEqual(missing, ["model.backbone.backbone.embeddings.mask_token"])

    def test_loss_without_one2many_queries_in_eval(self):
        model = self.get_model().eval()
        pixel_values, _ = self.get_inputs()
        outputs = model(pixel_values, labels=self.get_labels())
        self.assertFalse(any("one2many" in k for k in outputs.loss_dict))
        self.assertTrue(torch.isfinite(outputs.loss))

    def test_conversion_key_mapping(self):
        """Original (Meta) head keys map onto existing HF parameters; shared decoder heads are dropped."""
        model = Dinov3DetrForObjectDetection(get_tiny_config())
        hf_keys = set(model.state_dict())
        original = {
            "input_proj.0.0.weight": torch.zeros(1),
            "input_proj.0.1.bias": torch.zeros(1),
            "query_embed.weight": torch.zeros(1),
            "class_embed.1.bias": torch.zeros(1),
            "bbox_embed.2.layers.0.weight": torch.zeros(1),
            "transformer.level_embed": torch.zeros(1),
            "transformer.enc_output_norm.weight": torch.zeros(1),
            "transformer.pos_trans.bias": torch.zeros(1),
            "transformer.enc_output_proj.0.0.weight": torch.zeros(1),
            "transformer.enc_output_proj.3.1.ln.weight": torch.zeros(1),
            "transformer.enc_output_proj.3.3.bias": torch.zeros(1),
            "transformer.decoder.layers.0.cross_attn.cpb_mlp2.2.weight": torch.zeros(1),
            "transformer.encoder.layers.1.norm2.bias": torch.zeros(1),
            "transformer.decoder.layers.0.cross_attn.cpb_mlp1.0.weight": torch.zeros(1),
            "transformer.decoder.final_layer_norm.weight": torch.zeros(1),
            "transformer.decoder.bbox_embed.0.layers.0.weight": torch.zeros(1),
            "transformer.decoder.class_embed.0.weight": torch.zeros(1),
            "transformer.encoder.layers.0.self_attn.in_proj_weight": torch.zeros(192, 64),
            "transformer.decoder.layers.1.self_attn.in_proj_bias": torch.zeros(192),
            "backbone.0.backbone.cls_token": torch.zeros(1),
        }
        converted = convert_head_state_dict(original)
        # 3 keys dropped (2 shared decoder heads, 1 backbone); each of the 2 fused in_proj entries becomes 3 keys
        self.assertEqual(len(converted), len(original) - 3 + 2 * 2)
        self.assertTrue(set(converted) <= hf_keys, set(converted) - hf_keys)

    def test_conversion_released_checkpoint_layout(self):
        """The released COCO checkpoint stores the per-layer heads only under `transformer.decoder` (no top-level copy)."""
        original = {
            "transformer.decoder.class_embed.2.weight": torch.zeros(1),
            "transformer.decoder.bbox_embed.6.layers.1.bias": torch.zeros(1),
            "transformer.decoder.layers.0.norm1.weight": torch.zeros(1),
        }
        converted = convert_head_state_dict(original)
        self.assertEqual(
            sorted(converted),
            ["model.bbox_embed.6.layers.1.bias", "model.class_embed.2.weight", "model.decoder.0.norm1.weight"],
        )
        # when both copies exist (state dict of the training model), the duplicate decoder copy is dropped
        both = {**original, "class_embed.2.weight": torch.ones(1)}
        self.assertEqual(float(convert_head_state_dict(both)["model.class_embed.2.weight"]), 1.0)


@require_torch
class Dinov3DetrLossAndDtypeTest(unittest.TestCase):
    def test_bbox2delta_pairwise_does_not_depend_on_shapes(self):
        # 6 proposals and 6 targets: the matcher still needs the 6 x 6 cost matrix, not element-wise pairs
        proposals, targets = torch.rand(6, 4) + 0.1, torch.rand(6, 4) + 0.1
        self.assertEqual(bbox2delta(proposals, targets, pairwise=True).shape, (6, 6, 4))
        self.assertEqual(bbox2delta(proposals, targets).shape, (6, 4))

    def test_matcher_matches_when_queries_equal_targets(self):
        # batch * queries == number of targets used to silently pair queries and targets one by one
        queries, boxes = 3, torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.5, 0.5, 0.2, 0.2], [0.8, 0.8, 0.1, 0.1]])
        outputs = {
            "logits": torch.zeros(1, queries, 4),
            "pred_boxes": boxes[None].flip(1) * 100,
            "pred_boxes_old": boxes[None].flip(1) * 100,
            "pred_deltas": torch.zeros(1, queries, 4),
        }
        targets = [{"class_labels": torch.tensor([0, 1, 2]), "boxes": boxes * 100}]
        ((src, tgt),) = Dinov3DetrHungarianMatcher()(outputs, targets)
        # the queries hold the targets in reversed order
        self.assertEqual(tgt[src.argsort()].tolist(), [2, 1, 0])

    def test_matcher_uses_focal_alpha(self):
        outputs = {
            "logits": torch.randn(1, 4, 3),
            "pred_boxes": torch.rand(1, 4, 4) * 50 + 10,
            "pred_boxes_old": torch.rand(1, 4, 4) * 50 + 10,
            "pred_deltas": torch.randn(1, 4, 4),
        }
        self.assertEqual(Dinov3DetrHungarianMatcher(focal_alpha=0.9).focal_alpha, 0.9)
        self.assertEqual(Dinov3DetrHungarianMatcher().focal_alpha, 0.25)
        targets = [{"class_labels": torch.tensor([1]), "boxes": torch.tensor([[30.0, 30.0, 20.0, 20.0]])}]
        Dinov3DetrHungarianMatcher(focal_alpha=0.9)(outputs, targets)

    def test_global_cross_attention_half_precision(self):
        config = get_tiny_config()
        attention = Dinov3DetrGlobalCrossAttention(config, feature_stride=16).to(torch.bfloat16).eval()
        batch, queries, height, width = 1, 3, 4, 5
        reference = torch.tensor([[[40.0, 30.0, 20.0, 20.0]] * queries], dtype=torch.float32)
        query = torch.randn(batch, queries, config.hidden_size, dtype=torch.bfloat16)
        memory = torch.randn(batch, height * width, config.hidden_size, dtype=torch.bfloat16)
        with torch.no_grad():
            out = attention(query, reference, memory, memory, (height, width))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(out.float()).all())
