"""Original torchscale BEiT-3 *large* (random init, non-trivial weights) -> converter's convert_state_dict -> HF; incl. bool_masked_pos path."""
import sys, torch
sys.path.insert(0, "./research/beit3-ref/scripts")
from ref_load import get_config
from torchscale.model.BEiT3 import BEiT3
sys.path.insert(0, "./src/transformers/models/beit3")
from convert_beit3_original_to_pytorch import convert_state_dict, SIZES
from transformers import Beit3Config, Beit3Model
torch.manual_seed(0)
ref = BEiT3(get_config("large", img_size=224)).eval()
with torch.no_grad():   # random init leaves LN/bias trivial: randomise everything so every path matters
    for p in ref.parameters(): p.add_(torch.randn_like(p) * 0.02)
sd = {"beit3." + k: v for k, v in ref.state_dict().items()}
hf = Beit3Model(Beit3Config(**SIZES["large"])).eval()
print(hf.load_state_dict(convert_state_dict(sd, "pretrain"), strict=False))
px = torch.randn(2, 3, 224, 224); ids = torch.randint(4, 64000, (2, 12)); pad = torch.zeros(2, 12, dtype=torch.bool); pad[1, 8:] = True
mpos = torch.zeros(2, 196, dtype=torch.bool); mpos[:, ::3] = True
for impl in ["eager", "sdpa"]:
    hf.config._attn_implementation = impl
    for name, rk, hk in [
        ("image", dict(visual_tokens=px), dict(pixel_values=px)),
        ("image+mask", dict(visual_tokens=px, vision_masked_position=mpos), dict(pixel_values=px, bool_masked_pos=mpos)),
        ("joint+pad", dict(visual_tokens=px, textual_tokens=ids, text_padding_position=pad), dict(pixel_values=px, input_ids=ids, attention_mask=(~pad).long())),
    ]:
        with torch.no_grad(): r = ref(**rk)["encoder_out"]; o = hf(**hk).last_hidden_state
        valid = torch.ones(r.shape[:2], dtype=torch.bool)
        if name == "joint+pad": valid[:, 197:] = (~pad)
        print(f"large {impl:5s} {name:10s} max|diff| = {(o - r).abs()[valid].max().item():.2e}  (|ref| max {r.abs().max().item():.1f})")
