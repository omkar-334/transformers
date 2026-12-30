"""Import the ORIGINAL unilm/beit3 modeling_finetune with minimal shims for APIs removed from newer timm / heavy deps."""
import sys, types
sys.path.insert(0, "./research/beit3-ref")                 # torchscale
sys.path.insert(0, "./research/beit3-ref/unilm/beit3")     # original code
import timm.models
if "timm.models.registry" not in sys.modules:
    m = types.ModuleType("timm.models.registry"); m.register_model = lambda f: f; sys.modules["timm.models.registry"] = m
for name in ("utils",):               # original utils pulls in deepspeed etc.; only ClipLoss/get_rank/get_world_size are used by the retrieval head
    u = types.ModuleType(name)
    import torch, torch.nn.functional as F
    u.get_rank = lambda: 0; u.get_world_size = lambda: 1
    class ClipLoss(torch.nn.Module):
        def __init__(self, **kw): super().__init__()
        def forward(self, image_features, text_features, logit_scale):
            logits_per_image = logit_scale * image_features @ text_features.t(); logits_per_text = logits_per_image.t()
            labels = torch.arange(logits_per_image.shape[0]);
            loss = (F.cross_entropy(logits_per_image, labels) + F.cross_entropy(logits_per_text, labels)) / 2
            return loss, logits_per_image, logits_per_text
    u.ClipLoss = ClipLoss; sys.modules[name] = u
import modeling_finetune as orig
