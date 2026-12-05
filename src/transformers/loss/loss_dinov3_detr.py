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
"""Loss of DINOv3 DETR: Plain-DETR "reparam" Hungarian matching + hybrid (one-to-one / one-to-many) supervision.

Ported from Plain-DETR (https://github.com/impiga/Plain-DETR, MIT license): `models/matcher.py`, `SetCriterion` in
`models/detr.py`, `train_hybrid` in `engine.py` and `bbox2delta` in `util/box_ops.py`. The DINOv3 repository only
ships the model; its matcher / criterion are not public, the values used here are those of its detection config.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..image_transforms import center_to_corners_format
from ..utils import is_accelerate_available, is_scipy_available
from .loss_for_object_detection import generalized_box_iou, sigmoid_focal_loss


if is_scipy_available():
    from scipy.optimize import linear_sum_assignment

if is_accelerate_available():
    from accelerate import PartialState
    from accelerate.utils import reduce


def bbox2delta(proposals, gt, pairwise=False):
    """Deltas `(dx, dy, dw, dh)` of `gt` w.r.t. `proposals` (both absolute `cxcywh`). With `pairwise=True`, broadcasts
    `[N, 4]` x `[M, 4]` to `[N, M, 4]` (used by the matcher), otherwise the boxes are paired element-wise."""
    if pairwise:
        proposals = proposals[:, None]
        gt = gt[None]
    px, py, pw, ph = proposals.float().unbind(-1)
    gx, gy, gw, gh = gt.float().unbind(-1)
    dx = (gx - px) / (pw + 0.1)
    dy = (gy - py) / (ph + 0.1)
    dw = torch.log(gw / (pw + 0.1))
    dh = torch.log(gh / (ph + 0.1))
    return torch.stack([dx, dy, dw, dh], dim=-1)


class Dinov3DetrHungarianMatcher(nn.Module):
    """Hungarian matcher with a focal classification cost, an L1 cost on re-parameterised deltas and a GIoU cost."""

    def __init__(
        self, class_cost: float = 2.0, bbox_cost: float = 5.0, giou_cost: float = 2.0, focal_alpha: float = 0.25
    ):
        super().__init__()
        self.focal_alpha = focal_alpha
        self.class_cost = class_cost
        self.bbox_cost = bbox_cost
        self.giou_cost = giou_cost

    @torch.no_grad()
    def forward(self, outputs, targets):
        batch_size, num_queries = outputs["logits"].shape[:2]
        out_prob = outputs["logits"].flatten(0, 1).sigmoid()
        out_bbox = outputs["pred_boxes"].flatten(0, 1)
        out_delta = outputs["pred_deltas"].flatten(0, 1)
        out_bbox_old = outputs["pred_boxes_old"].flatten(0, 1)

        target_ids = torch.cat([v["class_labels"] for v in targets])
        target_bbox = torch.cat([v["boxes"] for v in targets])

        alpha, gamma = self.focal_alpha, 2.0
        neg_cost_class = (1 - alpha) * (out_prob**gamma) * (-(1 - out_prob + 1e-8).log())
        pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
        class_cost = pos_cost_class[:, target_ids] - neg_cost_class[:, target_ids]

        target_delta = bbox2delta(out_bbox_old, target_bbox, pairwise=True)
        bbox_cost = torch.cdist(out_delta[:, None], target_delta, p=1).squeeze(1)
        giou_cost = -generalized_box_iou(center_to_corners_format(out_bbox), center_to_corners_format(target_bbox))

        cost_matrix = self.bbox_cost * bbox_cost + self.class_cost * class_cost + self.giou_cost * giou_cost
        max_value = torch.finfo(cost_matrix.dtype).max
        cost_matrix = torch.nan_to_num(cost_matrix, nan=max_value, posinf=max_value, neginf=max_value)
        cost_matrix = cost_matrix.view(batch_size, num_queries, -1).cpu()

        sizes = [len(v["boxes"]) for v in targets]
        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(cost_matrix.split(sizes, -1))]
        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]


def _num_boxes(targets, device):
    num_boxes = torch.as_tensor([sum(len(t["class_labels"]) for t in targets)], dtype=torch.float, device=device)
    world_size = 1
    if is_accelerate_available() and PartialState._shared_state != {}:
        num_boxes = reduce(num_boxes)
        world_size = PartialState().num_processes
    return torch.clamp(num_boxes / world_size, min=1).item()


def _source_permutation_idx(indices):
    batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
    return batch_idx, torch.cat([src for (src, _) in indices])


def _set_loss(matcher, outputs, targets, num_boxes, num_classes, focal_alpha):
    """Focal classification loss + L1 (on deltas) + GIoU loss for one set of predictions."""
    indices = matcher(outputs, targets)
    idx = _source_permutation_idx(indices)
    logits = outputs["logits"]

    target_classes_o = torch.cat([t["class_labels"][j] for t, (_, j) in zip(targets, indices)])
    target_classes = torch.full(logits.shape[:2], num_classes, dtype=torch.int64, device=logits.device)
    target_classes[idx] = target_classes_o
    onehot = torch.zeros(
        logits.shape[0], logits.shape[1], logits.shape[2] + 1, dtype=logits.dtype, device=logits.device
    )
    onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
    loss_ce = sigmoid_focal_loss(logits, onehot[:, :, :-1], num_boxes, alpha=focal_alpha, gamma=2) * logits.shape[1]

    source_boxes = outputs["pred_boxes"][idx]
    source_boxes_old = outputs["pred_boxes_old"][idx]
    target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)
    target_deltas = bbox2delta(source_boxes_old, target_boxes)
    loss_bbox = F.l1_loss(outputs["pred_deltas"][idx], target_deltas, reduction="none").sum() / num_boxes
    loss_giou = (
        1
        - torch.diag(
            generalized_box_iou(center_to_corners_format(source_boxes), center_to_corners_format(target_boxes))
        )
    ).sum() / num_boxes
    return {"loss_ce": loss_ce, "loss_bbox": loss_bbox, "loss_giou": loss_giou}


def Dinov3DetrForObjectDetectionLoss(
    logits,
    labels,
    device,
    pred_boxes,
    config,
    outputs_class=None,
    outputs_coord=None,
    outputs_reference=None,
    outputs_delta=None,
    enc_outputs=None,
    image_sizes=None,
    **kwargs,
):
    """
    Args:
        outputs_class / outputs_coord / outputs_reference / outputs_delta (`torch.Tensor` of shape `(layers, batch, queries, *)`):
            Per decoder layer logits, boxes (absolute `cxcywh` pixels), reference boxes the deltas apply to and
            raw deltas, for all queries (one-to-one first, then one-to-many).
        enc_outputs (`dict`):
            First-stage proposals: `logits`, `pred_boxes`, `pred_boxes_old`, `pred_deltas`.
        image_sizes (`torch.Tensor` of shape `(batch, 2)`):
            `(height, width)` of every image, to convert the normalised labels to pixels.
        labels (`list[dict]`):
            `class_labels` and `boxes` (normalised `cxcywh`, relative to the image size) per image.
    """
    scale = torch.stack([image_sizes[:, 1], image_sizes[:, 0], image_sizes[:, 1], image_sizes[:, 0]], dim=-1)
    targets = [
        {"class_labels": t["class_labels"], "boxes": t["boxes"].to(scale) * scale[i]} for i, t in enumerate(labels)
    ]

    matcher = Dinov3DetrHungarianMatcher(config.class_cost, config.bbox_cost, config.giou_cost, config.focal_alpha)
    num_classes, focal_alpha = config.num_labels, config.focal_alpha
    weights = {
        "loss_ce": config.cls_loss_coefficient,
        "loss_bbox": config.bbox_loss_coefficient,
        "loss_giou": config.giou_loss_coefficient,
    }

    def layer_outputs(start, stop):
        return [
            {
                "logits": c[:, start:stop],
                "pred_boxes": b[:, start:stop],
                "pred_boxes_old": r[:, start:stop],
                "pred_deltas": d[:, start:stop],
            }
            for c, b, r, d in zip(outputs_class, outputs_coord, outputs_reference, outputs_delta)
        ]

    num_one2one = config.num_queries_one2one
    one2one = layer_outputs(0, num_one2one)
    num_boxes = _num_boxes(targets, device)

    loss_dict = {}
    loss = 0.0

    def add(terms, suffix="", factor=1.0):
        nonlocal loss
        for name, value in terms.items():
            loss_dict[name + suffix] = value * factor
            loss = loss + weights[name] * value * factor

    add(_set_loss(matcher, one2one[-1], targets, num_boxes, num_classes, focal_alpha))
    auxiliary_outputs = None
    if config.auxiliary_loss:
        auxiliary_outputs = [{"logits": o["logits"], "pred_boxes": o["pred_boxes"]} for o in one2one[:-1]]
        for i, outputs in enumerate(one2one[:-1]):
            add(_set_loss(matcher, outputs, targets, num_boxes, num_classes, focal_alpha), f"_{i}")

    if enc_outputs is not None:  # first-stage proposals are supervised class-agnostically
        binary_targets = [{"class_labels": torch.zeros_like(t["class_labels"]), "boxes": t["boxes"]} for t in targets]
        add(_set_loss(matcher, enc_outputs, binary_targets, num_boxes, num_classes, focal_alpha), "_enc")

    # hybrid matching: one-to-many queries are matched with the targets repeated `k_one2many` times
    if config.k_one2many > 0 and outputs_class.shape[2] > num_one2one:
        many_targets = [
            {
                "class_labels": t["class_labels"].repeat(config.k_one2many),
                "boxes": t["boxes"].repeat(config.k_one2many, 1),
            }
            for t in targets
        ]
        many = layer_outputs(num_one2one, outputs_class.shape[2])
        many_num_boxes = _num_boxes(many_targets, device)
        add(
            _set_loss(matcher, many[-1], many_targets, many_num_boxes, num_classes, focal_alpha),
            "_one2many",
            config.lambda_one2many,
        )
        if config.auxiliary_loss:
            for i, outputs in enumerate(many[:-1]):
                add(
                    _set_loss(matcher, outputs, many_targets, many_num_boxes, num_classes, focal_alpha),
                    f"_{i}_one2many",
                    config.lambda_one2many,
                )

    return loss, loss_dict, auxiliary_outputs
