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
"""Convert a DINOv3 detection checkpoint (https://github.com/facebookresearch/dinov3, `dinov3_vit7b16_de`) to HF.

The original checkpoint is distributed by Meta under the DINOv3 License, which must accompany any redistribution of the
converted weights.

Usage:
    python convert_dinov3_detr_to_hf.py \
        --checkpoint_path dinov3_vit7b16_coco2017_detr_head-b0235ff7.pth \
        --backbone_checkpoint_path dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth \
        --pytorch_dump_folder_path ./dinov3-vit7b16-detr-coco
"""

import argparse
import re

import torch

from transformers import Dinov3DetrConfig, Dinov3DetrForObjectDetection, DINOv3ViTBackbone

from ..dinov3_vit.convert_dinov3_vit_to_hf import (
    convert_old_keys_to_new_keys,
    get_dinov3_config,
    split_qkv,
)


def get_detector_config(model_name: str = "vit7b16_lvd1689m") -> Dinov3DetrConfig:
    """Config matching `dinov3.hub.detectors.dinov3_vit7b16_de` (backbone blocks [9, 19, 29, 39], 3x3 windows)."""
    backbone_config = get_dinov3_config(model_name)
    num_layers = backbone_config.num_hidden_layers
    # hidden_states index = block index + 1
    backbone_config.out_indices = [m * num_layers // 4 for m in range(1, 5)]
    return Dinov3DetrConfig(
        backbone_config=backbone_config,
        hidden_size=768,
        encoder_layers=6,
        decoder_layers=6,
        encoder_ffn_dim=2048,
        decoder_ffn_dim=2048,
        encoder_attention_heads=8,
        decoder_attention_heads=8,
        num_queries_one2one=1500,
        num_queries_one2many=1500,
        num_windows=3,
        num_labels=91,
    )


def convert_head_state_dict(state_dict: dict) -> dict:
    """Rename the detection-head keys (everything except the backbone) of the original checkpoint."""
    converted = {}
    # the per-layer heads are shared between the top level and `transformer.decoder`; released checkpoints only store
    # one of the two copies, so use the decoder one when the top-level one is absent
    has_top_level_heads = any(k.startswith(("class_embed.", "bbox_embed.")) for k in state_dict)
    for key, value in state_dict.items():
        if key.startswith("backbone."):
            continue  # backbone weights come from the DINOv3 backbone checkpoint
        if key.startswith(("transformer.decoder.bbox_embed", "transformer.decoder.class_embed")):
            if has_top_level_heads:
                continue
            key = key.replace("transformer.decoder.", "", 1)
        key = key.replace("input_proj.0.0.", "model.input_proj.conv.").replace(
            "input_proj.0.1.", "model.input_proj.norm."
        )
        key = re.sub(r"(cpb_mlp[12])\.0\.", r"\1.linear1.", key)
        key = re.sub(r"(cpb_mlp[12])\.2\.", r"\1.linear2.", key)
        # nn.Sequential([conv, LayerNorm2D, GELU] * (n - 1) + [conv]) -> convs[j] / norms[j]
        match = re.match(r"^transformer\.enc_output_proj\.(\d+)\.(\d+)\.(?:ln\.)?(weight|bias)$", key)
        if match:
            level, index, param = int(match.group(1)), int(match.group(2)), match.group(3)
            name = "convs" if index % 3 == 0 else "norms"
            converted[f"model.enc_output_proj.{level}.{name}.{index // 3}.{param}"] = value
            continue
        key = re.sub(r"^(class_embed|bbox_embed|query_embed)\.", r"model.\1.", key)
        key = key.replace("transformer.level_embed", "model.level_embed")
        key = key.replace("transformer.decoder.final_layer_norm", "model.decoder_norm")
        key = key.replace("transformer.decoder.layers.", "model.decoder.")
        key = key.replace("transformer.encoder.layers.", "model.encoder.")
        key = re.sub(
            r"^transformer\.(enc_output_norm|enc_output_proj|enc_output|pos_trans_norm|pos_trans)", r"model.\1", key
        )
        if ".self_attn.in_proj_" in key:  # nn.MultiheadAttention fused projection -> q/k/v
            base, kind = key.rsplit(".in_proj_", 1)
            for name, chunk in zip(("q_proj", "k_proj", "v_proj"), value.chunk(3, dim=0)):
                converted[f"{base}.{name}.{kind}"] = chunk
            continue
        converted[key] = value
    return converted


def convert_dinov3_vit_state_dict(original: dict) -> dict:
    """Convert an original DINOv3 ViT state dict (Meta's keys) to the keys of `DINOv3ViTBackbone`."""
    original = split_qkv(dict(original))
    mapping = convert_old_keys_to_new_keys(list(original.keys()))
    converted = {}
    for key, value in original.items():
        new_key = mapping[key]
        if "bias_mask" in key or "attn.k_proj.bias" in key or "local_cls_norm" in key or key.startswith("projectors."):
            continue
        if "inv_freq" in new_key:
            continue  # recomputed (non-persistent buffer)
        if "embeddings.mask_token" in new_key:
            value = value.reshape(1, 1, -1)
        if new_key.startswith("layer."):
            new_key = f"model.{new_key}"
        converted[f"model.backbone.backbone.{new_key}"] = value
    return converted


def convert_backbone_state_dict(state_dict: dict) -> dict:
    """Convert the backbone weights embedded in a detection checkpoint (keys prefixed `backbone.0.`)."""
    # with windowing the ViT sits under `WindowsWrapper._backbone`, without it directly under `backbone.0`
    prefixes = ("backbone.0._backbone.backbone.", "backbone.0.backbone.")
    original = {}
    for key, value in state_dict.items():
        for prefix in prefixes:
            if key.startswith(prefix):
                original[key[len(prefix) :]] = value
                break
    return convert_dinov3_vit_state_dict(original)


@torch.no_grad()
def convert(args):
    config = get_detector_config(args.model_name)
    model = Dinov3DetrForObjectDetection(config).eval()

    checkpoint = torch.load(args.checkpoint_path, map_location="cpu", weights_only=True)
    original = checkpoint.get("model", checkpoint)

    state_dict = convert_head_state_dict(original)
    if any(k.startswith("backbone.") for k in original):
        state_dict.update(convert_backbone_state_dict(original))
    elif args.backbone_checkpoint_path is not None:  # Meta's original ViT checkpoint
        backbone_original = torch.load(args.backbone_checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        state_dict.update(convert_dinov3_vit_state_dict(backbone_original))
    else:
        backbone = DINOv3ViTBackbone.from_pretrained(
            args.backbone_model_id, out_indices=config.backbone_config.out_indices
        )
        state_dict.update({f"model.backbone.backbone.{k}": v for k, v in backbone.state_dict().items()})

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = [k for k in missing if "rope_embeddings" not in k]
    if missing or unexpected:
        raise ValueError(f"Conversion mismatch. Missing: {missing}. Unexpected: {unexpected}")

    model.save_pretrained(args.pytorch_dump_folder_path)
    if args.push_to_hub:
        model.push_to_hub(args.push_to_hub)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint_path", type=str, required=True, help="Original detection head checkpoint (.pth)."
    )
    parser.add_argument("--model_name", type=str, default="vit7b16_lvd1689m")
    parser.add_argument(
        "--backbone_model_id",
        type=str,
        default="facebook/dinov3-vit7b16-pretrain-lvd1689m",
        help="HF DINOv3 backbone used when the checkpoint does not contain backbone weights.",
    )
    parser.add_argument(
        "--backbone_checkpoint_path",
        type=str,
        default=None,
        help="Meta's original DINOv3 ViT-7B backbone checkpoint (.pth); takes precedence over --backbone_model_id.",
    )
    parser.add_argument("--pytorch_dump_folder_path", type=str, required=True)
    parser.add_argument("--push_to_hub", type=str, default=None, help="Repo id to push to (not done by default).")
    convert(parser.parse_args())
