import sys, torch
sys.path.insert(0, "./research/beit3-ref/scripts")
from ref_load import get_config
from torchscale.model.BEiT3 import BEiT3
from transformers import Beit3Model
W = "./research/beit3-ref/weights/beit3_base_patch16_224.pth"
sd = torch.load(W, map_location="cpu"); sd = sd.get("model", sd)
hf = Beit3Model.from_pretrained("./research/beit3-ref/converted/beit3-base").eval()
torch.manual_seed(0)
ids = torch.randint(4, 1000, (2, 12)); pad = torch.zeros(2, 12, dtype=torch.bool); pad[1, 8:] = True
for size in [224, 288, 384]:
    ref = BEiT3(get_config("base", img_size=size)).eval()
    ck = {k[6:]: v.clone() for k, v in sd.items() if k.startswith("beit3.")}
    # ---- original unilm/beit3 utils.load_model_and_may_interpolate (torchscale branch), verbatim ----
    key = "encoder.embed_positions.A.weight"; pe = ck[key]; emb = pe.shape[-1]
    num_patches = ref.vision_embed.num_patches; num_extra = ref.vision_embed.num_position_embeddings() + 2 - num_patches
    orig_size = int((pe.shape[-2] - num_extra) ** 0.5); new_size = int(num_patches ** 0.5)
    if orig_size != new_size:
        extra = pe[:num_extra].unsqueeze(0); pt = pe[num_extra:]
        pt = pt.reshape(-1, orig_size, orig_size, emb).permute(0, 3, 1, 2)
        pt = torch.nn.functional.interpolate(pt, size=(new_size, new_size), mode="bicubic", align_corners=False)
        ck[key] = torch.cat((extra, pt.permute(0, 2, 3, 1).flatten(1, 2)), dim=1).squeeze(0)
    print(f"size {size}: original load:", ref.load_state_dict(ck, strict=False))
    px = torch.randn(2, 3, size, size)
    with torch.no_grad():
        ri = ref(textual_tokens=None, visual_tokens=px)["encoder_out"]; hi = hf(pixel_values=px, interpolate_pos_encoding=True).last_hidden_state
        rj = ref(visual_tokens=px, textual_tokens=ids, text_padding_position=pad)["encoder_out"]
        hj = hf(pixel_values=px, input_ids=ids, attention_mask=(~pad).long(), interpolate_pos_encoding=True).last_hidden_state
    valid = torch.ones(rj.shape[:2], dtype=torch.bool); valid[:, 1 + (size // 16) ** 2:] = ~pad
    print(f"   image max|diff| = {(hi-ri).abs().max().item():.2e}   joint+pad max|diff| = {(hj-rj).abs()[valid].max().item():.2e}   (|ref| max {rj.abs().max().item():.0f})")
