import sys, torch
sys.path.insert(0, "./research/beit3-ref/scripts")
from ref_load import load
sys.path.insert(0, "./src/transformers/models/beit3")
from convert_beit3_original_to_pytorch import convert_beit3_checkpoint
W = "./research/beit3-ref/weights/beit3_large_patch16_224.pth"
ref, sd = load(W, size="large")
print("orig load:", ref.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith("beit3.")}, strict=False)); ref.eval()
hf = convert_beit3_checkpoint(W, "pretrain", "large", 224, "./research/beit3-ref/converted/beit3-large").eval()
print("params (M):", sum(p.numel() for p in hf.parameters()) / 1e6)
torch.manual_seed(0)
px = torch.randn(2, 3, 224, 224); ids = torch.randint(4, 64000, (2, 16)); pad = torch.zeros(2, 16, dtype=torch.bool); pad[1, 10:] = True
for name, rk, hk in [("image", dict(visual_tokens=px), dict(pixel_values=px)),
                     ("text", dict(textual_tokens=ids, text_padding_position=pad), dict(input_ids=ids, attention_mask=(~pad).long())),
                     ("joint+pad", dict(visual_tokens=px, textual_tokens=ids, text_padding_position=pad), dict(pixel_values=px, input_ids=ids, attention_mask=(~pad).long()))]:
    with torch.no_grad(): r = ref(**rk)["encoder_out"]; o = hf(**hk).last_hidden_state
    valid = torch.ones(r.shape[:2], dtype=torch.bool)
    if name != "image": valid[:, (0 if name == "text" else 197):] = ~pad
    print(f"LARGE real weights {name:9s} max|diff| = {(o-r).abs()[valid].max().item():.2e}  (|ref| max {r.abs().max().item():.1f}, mean {r.abs().mean().item():.2f})")
