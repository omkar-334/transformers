"""CPU unit test of the eval-time class-aware linear soft-NMS."""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_eval import soft_nms_per_class

# two heavily overlapping boxes of class 0 (IoU = 0.9), one identical-position box of class 1, one far box of class 0
boxes = torch.tensor([[0, 0, 10, 10], [0, 0, 10, 9], [0, 0, 10, 10], [50, 50, 60, 60]], dtype=torch.float)
scores = torch.tensor([0.9, 0.8, 0.7, 0.6])
labels = torch.tensor([0, 0, 1, 0])
b, s, l = soft_nms_per_class(boxes, scores, labels, iou_thr=0.8, min_score=1e-3, max_det=10)
got = {(int(lab), round(float(sc), 4)) for sc, lab in zip(s, l)}
# class 0: 0.9 kept; box2 IoU=0.9>0.8 -> 0.8*(1-0.9)=0.08; far box untouched 0.6; class 1 untouched 0.7 (not suppressed by class 0)
expected = {(0, 0.9), (0, 0.08), (0, 0.6), (1, 0.7)}
assert got == expected, (got, expected)
assert s.tolist() == sorted(s.tolist(), reverse=True)
# max_det and min_score
_, s2, _ = soft_nms_per_class(boxes, scores, labels, max_det=2)
assert len(s2) == 2
_, s3, _ = soft_nms_per_class(boxes, scores, labels, min_score=0.5)
assert all(v > 0.5 for v in s3.tolist())
print("soft-NMS test OK", sorted(got))
