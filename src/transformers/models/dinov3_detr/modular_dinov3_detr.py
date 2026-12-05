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
"""PyTorch DINOv3 DETR (Plain-DETR style detection head on top of DINOv3).

Ported from https://github.com/facebookresearch/dinov3 (`dinov3/eval/detection`), which is distributed under the
DINOv3 License, and which itself builds on Plain-DETR (MIT) and Deformable DETR (Apache-2.0).
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...activations import ACT2FN
from ...backbone_utils import load_backbone
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...modeling_utils import PreTrainedModel
from ...processing_utils import Unpack
from ...utils import ModelOutput, TransformersKwargs, auto_docstring
from ...utils.generic import can_return_tuple
from ..auto import AutoConfig
from ..deformable_detr.image_processing_deformable_detr import DeformableDetrImageProcessor
from ..deformable_detr.image_processing_pil_deformable_detr import DeformableDetrImageProcessorPil


@auto_docstring(checkpoint="omkar334/dinov3-vit7b16-detr-coco")
@strict
class Dinov3DetrConfig(PreTrainedConfig):
    r"""
    backbone_config (`dict` or `PreTrainedConfig`, *optional*):
        Configuration of the DINOv3 ViT backbone. `out_indices` selects the transformer blocks whose (reshaped)
        outputs are concatenated on the channel axis to build the single-scale feature map.
    hidden_size (`int`, *optional*, defaults to 768):
        Width of the detection transformer.
    encoder_layers (`int`, *optional*, defaults to 6):
        Number of (post-norm) encoder layers.
    decoder_layers (`int`, *optional*, defaults to 6):
        Number of (pre-norm) decoder layers.
    encoder_ffn_dim (`int`, *optional*, defaults to 2048):
        Hidden size of the encoder feed-forward networks.
    decoder_ffn_dim (`int`, *optional*, defaults to 2048):
        Hidden size of the decoder feed-forward networks.
    encoder_attention_heads (`int`, *optional*, defaults to 8):
        Attention heads of the encoder.
    decoder_attention_heads (`int`, *optional*, defaults to 8):
        Attention heads of the decoder (self- and cross-attention).
    encoder_dropout (`float`, *optional*, defaults to 0.1):
        Dropout of the encoder layers (the reference implementation keeps the default 0.1 there).
    dropout (`float`, *optional*, defaults to 0.0):
        Dropout of the decoder layers.
    num_queries_one2one (`int`, *optional*, defaults to 1500):
        Queries trained with one-to-one (Hungarian) matching. These are the only queries used at inference.
    num_queries_one2many (`int`, *optional*, defaults to 1500):
        Extra queries trained with one-to-many matching (hybrid matching). Only used in training mode.
    num_windows (`int`, *optional*, defaults to 3):
        The input is split in `num_windows x num_windows` crops that are fed separately to the backbone, plus a
        globally resized copy; the features are stitched and concatenated on channels. `0` disables windowing.
    proposal_scales (`list[float]`, *optional*, defaults to `[0.5, 1.0, 2.0, 4.0]`):
        Strides of the proposal pyramid relative to the backbone patch size.
    proposal_min_size (`int`, *optional*, defaults to 50):
        Side (in pixels) of the anchor proposals at the finest proposal level.
    rpe_hidden_dim (`int`, *optional*, defaults to 512):
        Hidden size of the MLPs producing the decomposed relative position bias in cross-attention.
    rpe_type (`str`, *optional*, defaults to `"linear"`):
        `"linear"` or `"abs_log8"`.
    class_cost (`float`, *optional*, defaults to 2.0):
        Classification cost of the Hungarian matcher.
    bbox_cost (`float`, *optional*, defaults to 5.0):
        L1 cost (on re-parameterised box deltas) of the Hungarian matcher.
    giou_cost (`float`, *optional*, defaults to 2.0):
        GIoU cost of the Hungarian matcher.
    cls_loss_coefficient (`float`, *optional*, defaults to 2.0):
        Weight of the classification loss.
    bbox_loss_coefficient (`float`, *optional*, defaults to 5.0):
        Weight of the L1 box loss.
    giou_loss_coefficient (`float`, *optional*, defaults to 2.0):
        Weight of the GIoU loss.
    focal_alpha (`float`, *optional*, defaults to 0.25):
        Alpha of the focal classification loss.
    k_one2many (`int`, *optional*, defaults to 6):
        Number of times the targets are repeated for the one-to-many matching (`0` disables hybrid matching).
    lambda_one2many (`float`, *optional*, defaults to 1.0):
        Weight of the one-to-many loss.
    look_forward_twice (`bool`, *optional*, defaults to `True`):
        Whether the non-detached refined boxes are used for the predictions of the next layer.
    num_groups_input_proj (`int`, *optional*, defaults to 32):
        Number of groups of the GroupNorm following the input projection.
    activation_function (`str`, *optional*, defaults to `"relu"`):
        Activation of the feed-forward networks.
    auxiliary_loss (`bool`, *optional*, defaults to `True`):
        Whether to return the predictions of the intermediate decoder layers (for the auxiliary losses).
    init_std (`float`, *optional*, defaults to 0.02):
        Standard deviation of the truncated normal initializer of the linear layers.
    prior_prob (`float`, *optional*, defaults to 0.01):
        Prior foreground probability used to initialise the classification biases.
    """

    model_type = "dinov3_detr"
    sub_configs_defaults = {
        "backbone_config": SubConfigSpec(
            config_class=AutoConfig,
            model_type="dinov3_vit",
            init_kwargs={"out_indices": [3, 6, 9, 12]},
        ),
    }
    attribute_map = {
        "num_attention_heads": "encoder_attention_heads",
    }

    backbone_config: dict | PreTrainedConfig | None = None
    hidden_size: int = 768
    encoder_layers: int = 6
    decoder_layers: int = 6
    encoder_ffn_dim: int = 2048
    decoder_ffn_dim: int = 2048
    encoder_attention_heads: int = 8
    decoder_attention_heads: int = 8
    encoder_dropout: float | int = 0.1
    dropout: float | int = 0.0
    activation_function: str = "relu"
    num_queries_one2one: int = 1500
    num_queries_one2many: int = 1500
    num_windows: int = 3
    proposal_scales: list[float] | tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
    proposal_min_size: int = 50
    rpe_hidden_dim: int = 512
    rpe_type: str = "linear"
    look_forward_twice: bool = True
    num_groups_input_proj: int = 32
    auxiliary_loss: bool = True
    class_cost: float = 2.0
    bbox_cost: float = 5.0
    giou_cost: float = 2.0
    cls_loss_coefficient: float = 2.0
    bbox_loss_coefficient: float = 5.0
    giou_loss_coefficient: float = 2.0
    focal_alpha: float = 0.25
    k_one2many: int = 6
    lambda_one2many: float = 1.0
    init_std: float = 0.02
    prior_prob: float = 0.01

    def __post_init__(self, **kwargs):
        # COCO has 91 category ids in the original checkpoint
        if not self.id2label and kwargs.get("num_labels") is None:
            kwargs["num_labels"] = 91
        super().__post_init__(**kwargs)


class Dinov3DetrImageProcessor(DeformableDetrImageProcessor):
    r"""
    Image processor of DINOv3 DETR. Pre-processing is the DETR one (resize, ImageNet normalisation, pad + pixel mask);
    the model additionally pads internally to a multiple of the backbone patch size. Post-processing converts the
    sigmoid scores / normalised boxes to `(x0, y0, x1, y1)` boxes (top-k over queries x classes, as in the original
    `PostProcess`).

    The checkpoint is evaluated with the shortest side resized to 2048 (DINOv3 paper, appendix D.9) instead of the
    800 / 1333 of the original DETR; the model pads both sides up to a multiple of the patch size. The paper gives no
    limit for the longest side, `4096` only guards against extreme aspect ratios.
    """

    size = {"shortest_edge": 2048, "longest_edge": 4096}

    def __init__(self, **kwargs):
        kwargs.setdefault("size", {"shortest_edge": 2048, "longest_edge": 4096})
        super().__init__(**kwargs)


class Dinov3DetrImageProcessorPil(DeformableDetrImageProcessorPil):
    r"""PIL backend of [`Dinov3DetrImageProcessor`]."""

    size = {"shortest_edge": 2048, "longest_edge": 4096}

    def __init__(self, **kwargs):
        kwargs.setdefault("size", {"shortest_edge": 2048, "longest_edge": 4096})
        super().__init__(**kwargs)


# ----------------------------------------------------------------------------------------------------------------
# Box helpers (xyxy <-> cxcywh, reparameterised deltas used by Plain-DETR)
# ----------------------------------------------------------------------------------------------------------------
def box_xyxy_to_cxcywh(x):
    x0, y0, x1, y1 = x.unbind(-1)
    return torch.stack([(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0), (y1 - y0)], dim=-1)


def delta2bbox(proposals, deltas, max_shape=None, wh_ratio_clip=16 / 1000):
    """Apply (dx, dy, dw, dh) deltas to cxcywh proposals; returns clipped xyxy boxes."""
    dxy, dwh = deltas[..., :2], deltas[..., 2:]
    pxy, pwh = proposals[..., :2], proposals[..., 2:]

    max_ratio = abs(math.log(wh_ratio_clip))
    dwh = dwh.clamp(min=-max_ratio, max=max_ratio)

    gxy = pxy + pwh * dxy
    gwh = pwh * dwh.exp()
    boxes = torch.cat([gxy - gwh * 0.5, gxy + gwh * 0.5], dim=-1)
    if max_shape is not None:
        max_h, max_w = max_shape
        x = boxes[..., 0::2].clamp(min=0).clamp(max=max_w)
        y = boxes[..., 1::2].clamp(min=0).clamp(max=max_h)
        boxes = torch.stack([x[..., 0], y[..., 0], x[..., 1], y[..., 1]], dim=-1)
    return boxes


# ----------------------------------------------------------------------------------------------------------------
# Outputs
# ----------------------------------------------------------------------------------------------------------------
@auto_docstring(
    custom_intro="Output of [`Dinov3DetrModel`], with the intermediate decoder states needed by the detection heads."
)
@dataclass
class Dinov3DetrModelOutput(ModelOutput):
    r"""
    last_hidden_state (`torch.FloatTensor` of shape `(batch_size, num_queries, hidden_size)`):
        Output of the last decoder layer (after the final layer norm).
    intermediate_hidden_states (`torch.FloatTensor` of shape `(batch_size, decoder_layers, num_queries, hidden_size)`):
        Output of every decoder layer (after the final layer norm).
    init_reference_points (`torch.FloatTensor` of shape `(batch_size, num_queries, 4)`):
        Proposal boxes (absolute `cxcywh` in pixels of the padded input) selected by the first stage.
    intermediate_reference_points (`torch.FloatTensor` of shape `(batch_size, decoder_layers, num_queries, 4)`):
        Refined reference boxes (absolute `cxcywh` in pixels) after each decoder layer.
    valid_sizes (`torch.FloatTensor` of shape `(batch_size, 2)`):
        `(height, width)` in pixels of the non-padded area (at feature-map granularity), used to clip the boxes.
    image_sizes (`torch.FloatTensor` of shape `(batch_size, 2)`):
        Exact `(height, width)` in pixels of the non-padded area of every image, used to normalise the boxes.
    enc_outputs_class (`torch.FloatTensor` of shape `(batch_size, num_proposals, num_labels)`):
        First-stage classification logits of every encoder proposal.
    enc_outputs_coord (`torch.FloatTensor` of shape `(batch_size, num_proposals, 4)`):
        First-stage boxes (absolute `cxcywh`) of every encoder proposal.
    enc_outputs_delta (`torch.FloatTensor` of shape `(batch_size, num_proposals, 4)`):
        First-stage raw box deltas.
    enc_output_proposals (`torch.FloatTensor` of shape `(batch_size, num_proposals, 4)`):
        Anchor proposals the first-stage deltas are applied to.
    encoder_last_hidden_state (`torch.FloatTensor` of shape `(batch_size, height * width, hidden_size)`):
        Output of the encoder.
    """

    last_hidden_state: torch.FloatTensor | None = None
    intermediate_hidden_states: torch.FloatTensor | None = None
    init_reference_points: torch.FloatTensor | None = None
    intermediate_reference_points: torch.FloatTensor | None = None
    valid_sizes: torch.FloatTensor | None = None
    image_sizes: torch.FloatTensor | None = None
    enc_outputs_class: torch.FloatTensor | None = None
    enc_outputs_coord: torch.FloatTensor | None = None
    enc_outputs_delta: torch.FloatTensor | None = None
    enc_output_proposals: torch.FloatTensor | None = None
    encoder_last_hidden_state: torch.FloatTensor | None = None


@auto_docstring(custom_intro="Output of [`Dinov3DetrForObjectDetection`].")
@dataclass
class Dinov3DetrObjectDetectionOutput(ModelOutput):
    r"""
    loss (`torch.FloatTensor`, *optional*):
        Total loss, returned when `labels` are provided.
    loss_dict (`dict`, *optional*):
        Individual loss terms.
    logits (`torch.FloatTensor` of shape `(batch_size, num_queries_one2one, num_labels)`):
        Classification logits of the one-to-one queries (sigmoid scores).
    pred_boxes (`torch.FloatTensor` of shape `(batch_size, num_queries_one2one, 4)`):
        Boxes of the one-to-one queries as `(center_x, center_y, width, height)` normalised by the size of each (non-padded) image.
    logits_one2many (`torch.FloatTensor` of shape `(batch_size, num_queries_one2many, num_labels)`, *optional*):
        Logits of the one-to-many queries (training mode only).
    pred_boxes_one2many (`torch.FloatTensor` of shape `(batch_size, num_queries_one2many, 4)`, *optional*):
        Boxes of the one-to-many queries (training mode only), normalised like `pred_boxes`.
    auxiliary_outputs (`list[dict]`, *optional*):
        Predictions of the intermediate decoder layers (one2one), when `config.auxiliary_loss`.
    last_hidden_state (`torch.FloatTensor` of shape `(batch_size, num_queries, hidden_size)`):
        Output of the last decoder layer (after the final layer norm).
    intermediate_hidden_states (`torch.FloatTensor` of shape `(batch_size, decoder_layers, num_queries, hidden_size)`):
        Output of every decoder layer (after the final layer norm).
    intermediate_reference_points (`torch.FloatTensor` of shape `(batch_size, decoder_layers, num_queries, 4)`):
        Refined reference boxes (absolute `cxcywh` in pixels) after each decoder layer.
    init_reference_points (`torch.FloatTensor` of shape `(batch_size, num_queries, 4)`):
        Proposal boxes (absolute `cxcywh` in pixels) selected by the first stage.
    enc_outputs_class (`torch.FloatTensor` of shape `(batch_size, num_proposals, num_labels)`):
        First-stage classification logits of every encoder proposal.
    enc_outputs_coord (`torch.FloatTensor` of shape `(batch_size, num_proposals, 4)`):
        First-stage boxes (absolute `cxcywh`) of every encoder proposal.
    enc_outputs_delta (`torch.FloatTensor` of shape `(batch_size, num_proposals, 4)`):
        First-stage raw box deltas.
    enc_output_proposals (`torch.FloatTensor` of shape `(batch_size, num_proposals, 4)`):
        Anchor proposals the first-stage deltas are applied to.
    encoder_last_hidden_state (`torch.FloatTensor` of shape `(batch_size, height * width, hidden_size)`):
        Output of the encoder.
    """

    loss: torch.FloatTensor | None = None
    loss_dict: dict | None = None
    logits: torch.FloatTensor | None = None
    pred_boxes: torch.FloatTensor | None = None
    logits_one2many: torch.FloatTensor | None = None
    pred_boxes_one2many: torch.FloatTensor | None = None
    auxiliary_outputs: list[dict] | None = None
    last_hidden_state: torch.FloatTensor | None = None
    intermediate_hidden_states: torch.FloatTensor | None = None
    intermediate_reference_points: torch.FloatTensor | None = None
    init_reference_points: torch.FloatTensor | None = None
    enc_outputs_class: torch.FloatTensor | None = None
    enc_outputs_coord: torch.FloatTensor | None = None
    enc_outputs_delta: torch.FloatTensor | None = None
    enc_output_proposals: torch.FloatTensor | None = None
    encoder_last_hidden_state: torch.FloatTensor | None = None


# ----------------------------------------------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------------------------------------------
class Dinov3DetrInputProjection(nn.Module):
    def __init__(self, in_channels, hidden_size, num_groups):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, hidden_size, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups, hidden_size)

    def forward(self, x):
        return self.norm(self.conv(x))


class Dinov3DetrProposalProjection(nn.Module):
    """Rescales the encoder feature map by `stride / in_stride` (a power of two) with strided (transposed) convs."""

    def __init__(self, hidden_size, stride, in_stride):
        super().__init__()
        num_convs = 0 if stride == in_stride else int(math.log2(max(stride, in_stride) / min(stride, in_stride)))
        conv = nn.Conv2d if stride > in_stride else nn.ConvTranspose2d
        self.convs = nn.ModuleList([conv(hidden_size, hidden_size, kernel_size=2, stride=2) for _ in range(num_convs)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(max(num_convs - 1, 0))])

    def forward(self, x):
        for i, conv in enumerate(self.convs):
            x = conv(x)
            if i < len(self.norms):
                x = F.gelu(self.norms[i](x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
        return x


class Dinov3DetrMLPPredictionHead(nn.Module):
    """Small MLP (3 layers) used for box regression."""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        dims = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + dims, dims + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def sine_position_embedding(pad_mask, num_pos_feats, temperature=10000, scale=2 * math.pi):
    """Normalised sine position embedding computed from a padding mask (`True` on padded pixels)."""
    not_mask = ~pad_mask
    y_embed = not_mask.cumsum(1, dtype=torch.float32)
    x_embed = not_mask.cumsum(2, dtype=torch.float32)
    eps = 1e-6
    y_embed = (y_embed - 0.5) / (y_embed[:, -1:, :] + eps) * scale
    x_embed = (x_embed - 0.5) / (x_embed[:, :, -1:] + eps) * scale

    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=pad_mask.device)
    dim_t = temperature ** (2 * (dim_t // 2) / num_pos_feats)

    pos_x = x_embed[:, :, :, None] / dim_t
    pos_y = y_embed[:, :, :, None] / dim_t
    pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
    pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
    return torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)


class Dinov3DetrPositionBiasMLP(nn.Module):
    """MLP mapping a 1D relative offset pair to one bias value per attention head."""

    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        self.linear1 = nn.Linear(2, hidden_dim, bias=True)
        self.linear2 = nn.Linear(hidden_dim, num_heads, bias=False)

    def forward(self, x):
        return self.linear2(F.relu(self.linear1(x)))


class Dinov3DetrAttention(nn.Module):
    """Multi-head attention with separate projections (replaces `nn.MultiheadAttention`)."""

    def __init__(self, hidden_size, num_heads, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.dropout = dropout
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, query, key, value, attention_mask=None):
        """`attention_mask` is boolean, broadcastable to `(batch, heads, q_len, k_len)`, `True` = may attend."""
        batch, q_len, dim = query.shape
        k_len = key.shape[1]
        head_dim = dim // self.num_heads
        q = self.q_proj(query).view(batch, q_len, self.num_heads, head_dim).transpose(1, 2)
        k = self.k_proj(key).view(batch, k_len, self.num_heads, head_dim).transpose(1, 2)
        v = self.v_proj(value).view(batch, k_len, self.num_heads, head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(batch, q_len, dim)
        return self.out_proj(out)


class Dinov3DetrGlobalCrossAttention(nn.Module):
    """Cross-attention of every query over the whole feature map, with a decomposed (x/y) relative position bias
    computed from the query's reference box."""

    def __init__(self, config: Dinov3DetrConfig, feature_stride: int):
        super().__init__()
        dim, num_heads = config.hidden_size, config.decoder_attention_heads
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.rpe_type = config.rpe_type
        self.feature_stride = feature_stride
        self.cpb_mlp1 = Dinov3DetrPositionBiasMLP(config.rpe_hidden_dim, num_heads)
        self.cpb_mlp2 = Dinov3DetrPositionBiasMLP(config.rpe_hidden_dim, num_heads)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, query, reference_points, key_input, value_input, spatial_shape, padding_mask=None):
        # reference_points: (B, Q, 4) absolute cxcywh in pixels
        height, width = spatial_shape
        stride = self.feature_stride
        ref_pts = torch.cat(
            [
                reference_points[..., :2] - reference_points[..., 2:] / 2,
                reference_points[..., :2] + reference_points[..., 2:] / 2,
            ],
            dim=-1,
        ).unsqueeze(2)  # (B, Q, 1, 4)
        pos_x = (
            torch.linspace(0.5, width - 0.5, width, dtype=torch.float32, device=ref_pts.device)[None, None, :, None]
            * stride
        )
        pos_y = (
            torch.linspace(0.5, height - 0.5, height, dtype=torch.float32, device=ref_pts.device)[None, None, :, None]
            * stride
        )

        delta_x = ref_pts[..., 0::2] - pos_x  # (B, Q, W, 2)
        delta_y = ref_pts[..., 1::2] - pos_y  # (B, Q, H, 2)
        if self.rpe_type == "abs_log8":
            delta_x = torch.sign(delta_x) * torch.log2(torch.abs(delta_x) + 1.0) / math.log2(8)
            delta_y = torch.sign(delta_y) * torch.log2(torch.abs(delta_y) + 1.0) / math.log2(8)
        elif self.rpe_type != "linear":
            raise ValueError(f"Unknown rpe_type {self.rpe_type}")

        delta_x, delta_y = delta_x.to(self.q.weight.dtype), delta_y.to(self.q.weight.dtype)
        rpe_x, rpe_y = self.cpb_mlp1(delta_x), self.cpb_mlp2(delta_y)  # (B, Q, W|H, heads)
        rpe = (rpe_x[:, :, None] + rpe_y[:, :, :, None]).flatten(2, 3)  # (B, Q, H*W, heads)
        attn_bias = rpe.permute(0, 3, 1, 2)  # (B, heads, Q, H*W)
        if padding_mask is not None:
            attn_bias = attn_bias + padding_mask[:, None, None] * -100.0

        batch, num_keys, dim = key_input.shape
        head_dim = dim // self.num_heads
        k = self.k(key_input).reshape(batch, num_keys, self.num_heads, head_dim).permute(0, 2, 1, 3)
        v = self.v(value_input).reshape(batch, num_keys, self.num_heads, head_dim).permute(0, 2, 1, 3)
        num_queries = query.shape[1]
        q = self.q(query).reshape(batch, num_queries, self.num_heads, head_dim).permute(0, 2, 1, 3)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias.contiguous(), scale=self.scale)
        out = out.transpose(1, 2).reshape(batch, num_queries, dim)
        return self.proj(out)


class Dinov3DetrEncoderLayer(nn.Module):
    """Post-norm encoder layer (as in the reference implementation)."""

    def __init__(self, config: Dinov3DetrConfig):
        super().__init__()
        self.self_attn = Dinov3DetrAttention(config.hidden_size, config.encoder_attention_heads)
        self.linear1 = nn.Linear(config.hidden_size, config.encoder_ffn_dim)
        self.linear2 = nn.Linear(config.encoder_ffn_dim, config.hidden_size)
        self.norm1 = nn.LayerNorm(config.hidden_size)
        self.norm2 = nn.LayerNorm(config.hidden_size)
        self.dropout = nn.Dropout(config.encoder_dropout)
        self.activation = ACT2FN[config.activation_function]

    def forward(self, hidden_states, position_embeddings, attention_mask=None):
        q = k = hidden_states + position_embeddings
        residual = self.self_attn(q, k, hidden_states, attention_mask=attention_mask)
        hidden_states = self.norm1(hidden_states + self.dropout(residual))
        residual = self.linear2(self.dropout(self.activation(self.linear1(hidden_states))))
        return self.norm2(hidden_states + self.dropout(residual))


class Dinov3DetrDecoderLayer(nn.Module):
    """Pre-norm decoder layer: self-attention, global cross-attention with RPE, FFN."""

    def __init__(self, config: Dinov3DetrConfig, feature_stride: int):
        super().__init__()
        self.cross_attn = Dinov3DetrGlobalCrossAttention(config, feature_stride)
        self.norm1 = nn.LayerNorm(config.hidden_size)
        self.self_attn = Dinov3DetrAttention(config.hidden_size, config.decoder_attention_heads, config.dropout)
        self.norm2 = nn.LayerNorm(config.hidden_size)
        self.linear1 = nn.Linear(config.hidden_size, config.decoder_ffn_dim)
        self.linear2 = nn.Linear(config.decoder_ffn_dim, config.hidden_size)
        self.norm3 = nn.LayerNorm(config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.activation = ACT2FN[config.activation_function]

    def forward(
        self,
        hidden_states,
        query_pos,
        reference_points,
        memory,
        memory_pos,
        spatial_shape,
        memory_padding_mask=None,
        self_attention_mask=None,
    ):
        normed = self.norm2(hidden_states)
        q = k = normed + query_pos
        hidden_states = hidden_states + self.dropout(self.self_attn(q, k, normed, attention_mask=self_attention_mask))

        normed = self.norm1(hidden_states)
        residual = self.cross_attn(
            normed + query_pos, reference_points, memory + memory_pos, memory, spatial_shape, memory_padding_mask
        )
        hidden_states = hidden_states + self.dropout(residual)

        normed = self.norm3(hidden_states)
        residual = self.linear2(self.dropout(self.activation(self.linear1(normed))))
        return hidden_states + self.dropout(residual)


class Dinov3DetrBackbone(nn.Module):
    """DINOv3 backbone returning a single stride-`patch_size` feature map (selected blocks concatenated on channels).

    With `num_windows > 0` the image is cut into `num_windows x num_windows` crops processed independently, plus one
    globally resized copy; both feature maps are stitched to the full grid and concatenated (2x channels).
    """

    def __init__(self, config: Dinov3DetrConfig):
        super().__init__()
        self.backbone = load_backbone(config)
        patch_size = config.backbone_config.patch_size
        self.patch_size = patch_size if isinstance(patch_size, int) else patch_size[0]
        self.num_windows = config.num_windows
        channels = sum(self.backbone.channels)
        self.num_channels = channels * 2 if self.num_windows > 0 else channels

    def _features(self, pixel_values):
        return torch.cat(self.backbone(pixel_values).feature_maps, dim=1)

    def forward(self, pixel_values, pad_mask):
        if self.num_windows <= 0:
            features = self._features(pixel_values)
        else:
            n = self.num_windows
            height, width = pixel_values.shape[-2:]
            win_h = math.ceil((height // n) / self.patch_size) * self.patch_size
            win_w = math.ceil((width // n) / self.patch_size) * self.patch_size
            heights = [win_h] * (n - 1) + [height - win_h * (n - 1)]
            widths = [win_w] * (n - 1) + [width - win_w * (n - 1)]
            rows, top = [], 0
            for h in heights:
                cols, left = [], 0
                for w in widths:
                    cols.append(self._features(pixel_values[..., top : top + h, left : left + w]))
                    left += w
                rows.append(torch.cat(cols, dim=-1))
                top += h
            window_features = torch.cat(rows, dim=-2)

            resized = F.interpolate(pixel_values, size=(win_h, win_w), mode="bilinear", antialias=True)
            global_features = self._features(resized)
            global_features = F.interpolate(
                global_features, size=window_features.shape[-2:], mode="bilinear", antialias=True
            )
            features = torch.cat([global_features, window_features], dim=1)
        mask = F.interpolate(pad_mask[None].float(), size=features.shape[-2:]).to(torch.bool)[0]
        return features, mask


# ----------------------------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------------------------
@auto_docstring
class Dinov3DetrPreTrainedModel(PreTrainedModel):
    config: Dinov3DetrConfig
    base_model_prefix = "model"
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _no_split_modules = [r"Dinov3DetrEncoderLayer", r"Dinov3DetrDecoderLayer"]

    def _init_weights(self, module):
        super()._init_weights(module)
        std = self.config.init_std
        if isinstance(module, Dinov3DetrModel):
            init.normal_(module.level_embed)
            bias_value = -math.log((1 - self.config.prior_prob) / self.config.prior_prob)
            for class_embed in module.class_embed:
                init.constant_(class_embed.bias, bias_value)
            for bbox_embed in module.bbox_embed:
                init.constant_(bbox_embed.layers[-1].weight, 0.0)
                init.constant_(bbox_embed.layers[-1].bias, 0.0)
        elif isinstance(module, nn.Linear):
            init.trunc_normal_(module.weight, std=std)
            if module.bias is not None:
                init.zeros_(module.bias)


@auto_docstring(
    custom_intro="DINOv3 detection transformer (Plain-DETR style) outputting raw decoder states, without heads."
)
class Dinov3DetrModel(Dinov3DetrPreTrainedModel):
    def __init__(self, config: Dinov3DetrConfig):
        super().__init__(config)
        hidden_size = config.hidden_size
        self.backbone = Dinov3DetrBackbone(config)
        self.patch_size = self.backbone.patch_size
        self.proposal_strides = [int(scale * self.patch_size) for scale in config.proposal_scales]

        self.input_proj = Dinov3DetrInputProjection(
            self.backbone.num_channels, hidden_size, config.num_groups_input_proj
        )
        self.level_embed = nn.Parameter(torch.zeros(1, hidden_size))
        self.encoder = nn.ModuleList([Dinov3DetrEncoderLayer(config) for _ in range(config.encoder_layers)])

        # two-stage proposal generation
        self.enc_output = nn.Linear(hidden_size, hidden_size)
        self.enc_output_norm = nn.LayerNorm(hidden_size)
        self.pos_trans = nn.Linear(hidden_size * 2, hidden_size * 2)
        self.pos_trans_norm = nn.LayerNorm(hidden_size * 2)
        self.enc_output_proj = nn.ModuleList(
            [Dinov3DetrProposalProjection(hidden_size, s, self.patch_size) for s in self.proposal_strides]
        )

        # mixed selection: learned content queries, positional queries come from the proposals
        num_queries = config.num_queries_one2one + config.num_queries_one2many
        self.query_embed = nn.Embedding(num_queries, hidden_size)

        self.decoder = nn.ModuleList(
            [Dinov3DetrDecoderLayer(config, self.patch_size) for _ in range(config.decoder_layers)]
        )
        self.decoder_norm = nn.LayerNorm(hidden_size)

        # per-layer prediction heads (+1 for the first-stage proposals)
        self.class_embed = nn.ModuleList(
            [nn.Linear(hidden_size, config.num_labels) for _ in range(config.decoder_layers + 1)]
        )
        self.bbox_embed = nn.ModuleList(
            [Dinov3DetrMLPPredictionHead(hidden_size, hidden_size, 4, 3) for _ in range(config.decoder_layers + 1)]
        )
        self.post_init()

    @staticmethod
    def _proposal_pos_embed(proposals, hidden_size):
        num_pos_feats = hidden_size // 2
        dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=proposals.device)
        dim_t = 10000 ** (2 * (dim_t // 2) / num_pos_feats)
        pos = (proposals * 2 * math.pi)[:, :, :, None] / dim_t
        return torch.stack((pos[:, :, :, 0::2].sin(), pos[:, :, :, 1::2].cos()), dim=4).flatten(2)

    def _generate_proposals(self, memory, memory_padding_mask, spatial_shape):
        batch, _, channels = memory.shape
        height, width = spatial_shape
        memory_map = memory.view(batch, height, width, channels).permute(0, 3, 1, 2)
        mask_map = memory_padding_mask.view(batch, height, width)

        levels, masks, shapes = [], [], []
        for proj in self.enc_output_proj:
            level = proj(memory_map)
            level_mask = F.interpolate(mask_map[None].float(), size=level.shape[-2:]).to(torch.bool)[0]
            levels.append(level.flatten(2).transpose(1, 2))
            masks.append(level_mask.flatten(1))
            shapes.append(level.shape[-2:])
        memory = torch.cat(levels, dim=1)
        memory_padding_mask = torch.cat(masks, dim=1)

        proposals = []
        for lvl, ((h, w), stride) in enumerate(zip(shapes, self.proposal_strides)):
            grid_y, grid_x = torch.meshgrid(
                torch.linspace(0, h - 1, h, dtype=torch.float32, device=memory.device),
                torch.linspace(0, w - 1, w, dtype=torch.float32, device=memory.device),
                indexing="ij",
            )
            grid = torch.cat([grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], -1)
            grid = (grid.unsqueeze(0).expand(batch, -1, -1, -1) + 0.5) * stride
            wh = torch.ones_like(grid) * self.config.proposal_min_size * (2.0**lvl)
            proposals.append(torch.cat((grid, wh), -1).view(batch, -1, 4))
        output_proposals = torch.cat(proposals, 1)

        h0, w0 = shapes[0]
        stride0 = self.proposal_strides[0]
        first_mask = memory_padding_mask[:, : h0 * w0].view(batch, h0, w0, 1)
        valid_h = torch.sum(~first_mask[:, :, 0, 0], 1, keepdim=True) * stride0
        valid_w = torch.sum(~first_mask[:, 0, :, 0], 1, keepdim=True) * stride0
        img_size = torch.cat([valid_w, valid_h, valid_w, valid_h], dim=-1).unsqueeze(1)

        valid = ((output_proposals > 0.01 * img_size) & (output_proposals < 0.99 * img_size)).all(-1, keepdim=True)
        fill = max(h0, w0) * stride0
        output_proposals = output_proposals.masked_fill(memory_padding_mask.unsqueeze(-1), fill)
        output_proposals = output_proposals.masked_fill(~valid, fill)

        output_memory = memory.masked_fill(memory_padding_mask.unsqueeze(-1), 0.0).masked_fill(~valid, 0.0)
        output_memory = self.enc_output_norm(self.enc_output(output_memory))
        return output_memory, output_proposals, (valid_h[:, None, :], valid_w[:, None, :])

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        pixel_values: torch.FloatTensor,
        pixel_mask: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Dinov3DetrModelOutput:
        r"""
        pixel_mask (`torch.LongTensor` of shape `(batch_size, height, width)`, *optional*):
            Mask to avoid performing attention on padding pixel values (`1` for real pixels, `0` for padding).
        """
        batch, _, img_h, img_w = pixel_values.shape
        if pixel_mask is None:
            pixel_mask = torch.ones((batch, img_h, img_w), dtype=torch.long, device=pixel_values.device)
        # the ViT needs sides that are multiples of the patch size: pad bottom/right and mask the padding
        pad_h, pad_w = (-img_h) % self.patch_size, (-img_w) % self.patch_size
        if pad_h or pad_w:
            pixel_values = F.pad(pixel_values, (0, pad_w, 0, pad_h))
            pixel_mask = F.pad(pixel_mask, (0, pad_w, 0, pad_h))
        image_sizes = torch.stack([pixel_mask.amax(2).sum(1), pixel_mask.amax(1).sum(1)], dim=-1).to(
            pixel_values.dtype
        )
        pad_mask = pixel_mask == 0

        features, mask = self.backbone(pixel_values, pad_mask)
        source = self.input_proj(features)
        pos = sine_position_embedding(mask, self.config.hidden_size // 2).to(source.dtype)
        spatial_shape = tuple(source.shape[-2:])

        source = source.flatten(2).transpose(1, 2)
        mask_flat = mask.flatten(1)
        pos = pos.flatten(2).transpose(1, 2) + self.level_embed[0].view(1, 1, -1)

        encoder_mask = (~mask_flat)[:, None, None, :]
        memory = source
        for layer in self.encoder:
            memory = layer(memory, pos, attention_mask=encoder_mask)

        # inference only uses the one-to-one queries; hybrid matching queries are for training
        num_one2one = self.config.num_queries_one2one
        num_queries = num_one2one + (self.config.num_queries_one2many if self.training else 0)

        output_memory, output_proposals, max_shape = self._generate_proposals(memory, mask_flat, spatial_shape)
        num_dec = self.config.decoder_layers
        enc_class = self.class_embed[num_dec](output_memory)
        enc_delta = self.bbox_embed[num_dec](output_memory)
        enc_coord = box_xyxy_to_cxcywh(delta2bbox(output_proposals, enc_delta, max_shape))

        topk = torch.topk(enc_class[..., 0], num_queries, dim=1)[1]
        reference_points = torch.gather(enc_coord, 1, topk.unsqueeze(-1).repeat(1, 1, 4)).detach()
        init_reference = reference_points

        pos_trans = self.pos_trans_norm(
            self.pos_trans(
                self._proposal_pos_embed(reference_points, self.config.hidden_size).to(self.pos_trans.weight.dtype)
            )
        )
        query_pos, _ = torch.split(pos_trans, self.config.hidden_size, dim=2)
        target = self.query_embed.weight[:num_queries].unsqueeze(0).expand(batch, -1, -1)

        # hybrid matching mask: one2one and one2many queries cannot see each other
        self_attention_mask = None
        if num_queries > num_one2one:
            blocked = torch.zeros(num_queries, num_queries, dtype=torch.bool, device=target.device)
            blocked[num_one2one:, :num_one2one] = True
            blocked[:num_one2one, num_one2one:] = True
            self_attention_mask = ~blocked

        hidden_states = target
        intermediate, intermediate_refs = [], []
        for lid, layer in enumerate(self.decoder):
            hidden_states = layer(
                hidden_states,
                query_pos,
                reference_points,
                memory,
                pos,
                spatial_shape,
                mask_flat,
                self_attention_mask,
            )
            normed = self.decoder_norm(hidden_states)
            delta = self.bbox_embed[lid](normed)
            new_reference_points = box_xyxy_to_cxcywh(delta2bbox(reference_points, delta, max_shape))
            reference_points = new_reference_points.detach()
            intermediate.append(normed)
            intermediate_refs.append(new_reference_points if self.config.look_forward_twice else reference_points)

        valid_sizes = torch.cat([max_shape[0][:, 0, :], max_shape[1][:, 0, :]], dim=-1).to(pixel_values.dtype)
        return Dinov3DetrModelOutput(
            last_hidden_state=intermediate[-1],
            intermediate_hidden_states=torch.stack(intermediate, dim=1),
            init_reference_points=init_reference,
            intermediate_reference_points=torch.stack(intermediate_refs, dim=1),
            valid_sizes=valid_sizes,
            image_sizes=image_sizes,
            enc_outputs_class=enc_class,
            enc_outputs_coord=enc_coord,
            enc_outputs_delta=enc_delta,
            enc_output_proposals=output_proposals,
            encoder_last_hidden_state=memory,
        )


@auto_docstring(
    custom_intro="DINOv3 DETR model with the Plain-DETR object detection heads (classification + box regression)."
)
class Dinov3DetrForObjectDetection(Dinov3DetrPreTrainedModel):
    def __init__(self, config: Dinov3DetrConfig):
        super().__init__(config)
        self.model = Dinov3DetrModel(config)
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        pixel_values: torch.FloatTensor,
        pixel_mask: torch.LongTensor | None = None,
        labels: list[dict] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Dinov3DetrObjectDetectionOutput:
        r"""
        pixel_mask (`torch.LongTensor` of shape `(batch_size, height, width)`, *optional*):
            Mask to avoid performing attention on padding pixel values (`1` for real pixels, `0` for padding).
        labels (`list[Dict]` of len `(batch_size,)`, *optional*):
            Labels for computing the detection loss: `class_labels` and `boxes` (normalised `cxcywh`, relative to the
            image size) of every image.
        """
        outputs = self.model(pixel_values, pixel_mask, **kwargs)
        hidden_states = outputs.intermediate_hidden_states
        init_reference = outputs.init_reference_points
        inter_references = outputs.intermediate_reference_points
        valid_sizes = outputs.valid_sizes
        max_shape = (valid_sizes[:, 0][:, None, None], valid_sizes[:, 1][:, None, None])

        num_one2one = self.config.num_queries_one2one
        classes, coords, references, deltas = [], [], [], []
        for level in range(hidden_states.shape[1]):
            reference = init_reference if level == 0 else inter_references[:, level - 1]
            classes.append(self.model.class_embed[level](hidden_states[:, level]))
            delta = self.model.bbox_embed[level](hidden_states[:, level])
            coords.append(box_xyxy_to_cxcywh(delta2bbox(reference, delta, max_shape)))
            references.append(reference)
            deltas.append(delta)
        outputs_class = torch.stack(classes)  # (L, B, Q, C)
        outputs_coord = torch.stack(coords)  # (L, B, Q, 4), absolute pixels

        loss, loss_dict, loss_auxiliary_outputs = None, None, None
        if labels is not None:
            enc_outputs = {
                "logits": outputs.enc_outputs_class,
                "pred_boxes": outputs.enc_outputs_coord,
                "pred_boxes_old": outputs.enc_output_proposals,
                "pred_deltas": outputs.enc_outputs_delta,
            }
            loss, loss_dict, loss_auxiliary_outputs = self.loss_function(
                logits=outputs_class[-1][:, :num_one2one],
                labels=labels,
                device=pixel_values.device,
                pred_boxes=outputs_coord[-1][:, :num_one2one],
                config=self.config,
                outputs_class=outputs_class,
                outputs_coord=outputs_coord,
                outputs_reference=torch.stack(references),
                outputs_delta=torch.stack(deltas),
                enc_outputs=enc_outputs,
                image_sizes=outputs.image_sizes,
            )

        # normalise by the size of each image, disregarding padding (DETR convention)
        image_sizes = outputs.image_sizes
        scale = torch.stack([image_sizes[:, 1], image_sizes[:, 0], image_sizes[:, 1], image_sizes[:, 0]], dim=-1)[
            None, :, None, :
        ]
        outputs_coord = outputs_coord / scale
        # the decoder clips boxes at feature-map granularity; clip exactly to the image (no-op for multiples of 8)
        corners = torch.cat(
            [outputs_coord[..., :2] - outputs_coord[..., 2:] / 2, outputs_coord[..., :2] + outputs_coord[..., 2:] / 2],
            dim=-1,
        )
        outputs_coord = box_xyxy_to_cxcywh(corners.clamp(0, 1))

        auxiliary_outputs = None
        if self.config.auxiliary_loss:
            auxiliary_outputs = [
                {"logits": c[:, :num_one2one], "pred_boxes": b[:, :num_one2one]}
                for c, b in zip(outputs_class[:-1], outputs_coord[:-1])
            ]
        has_one2many = outputs_class.shape[2] > num_one2one
        return Dinov3DetrObjectDetectionOutput(
            loss=loss,
            loss_dict=loss_dict,
            logits=outputs_class[-1][:, :num_one2one],
            pred_boxes=outputs_coord[-1][:, :num_one2one],
            logits_one2many=outputs_class[-1][:, num_one2one:] if has_one2many else None,
            pred_boxes_one2many=outputs_coord[-1][:, num_one2one:] if has_one2many else None,
            auxiliary_outputs=auxiliary_outputs,
            last_hidden_state=outputs.last_hidden_state,
            intermediate_hidden_states=outputs.intermediate_hidden_states,
            intermediate_reference_points=outputs.intermediate_reference_points,
            init_reference_points=outputs.init_reference_points,
            enc_outputs_class=outputs.enc_outputs_class,
            enc_outputs_coord=outputs.enc_outputs_coord,
            enc_outputs_delta=outputs.enc_outputs_delta,
            enc_output_proposals=outputs.enc_output_proposals,
            encoder_last_hidden_state=outputs.encoder_last_hidden_state,
        )


__all__ = [
    "Dinov3DetrConfig",
    "Dinov3DetrImageProcessor",
    "Dinov3DetrImageProcessorPil",
    "Dinov3DetrForObjectDetection",
    "Dinov3DetrModel",
    "Dinov3DetrPreTrainedModel",
]
