import sys, torch
from transformers import Beit3Model
fx = torch.load("./research/beit3-ref/fixtures/base_fixtures.pt")
m = Beit3Model.from_pretrained("./research/beit3-ref/converted/beit3-base").eval()
mask = (~fx["padding_mask"]).long()
cases = {"image": dict(pixel_values=fx["pixel_values"]),
         "text": dict(input_ids=fx["input_ids"], attention_mask=mask),
         "joint": dict(pixel_values=fx["pixel_values"], input_ids=fx["input_ids"], attention_mask=mask)}
for impl in ["eager", "sdpa"]:
    m.config._attn_implementation = impl
    for name, kw in cases.items():
        with torch.no_grad(): o = m(**kw, output_hidden_states=True)
        ref = fx[name]
        valid = torch.ones(ref["encoder_out"].shape[:2], dtype=torch.bool)
        if name != "image":
            nv = 0 if name == "text" else 197
            valid[:, nv:] = mask.bool()   # padded text rows are not meaningful
        d = (o.last_hidden_state - ref["encoder_out"]).abs()[valid].max().item()
        # hidden_states[0]=embeddings, [i]=layer i output
        dl = max((o.hidden_states[i+1] - ref["layers"][i]).abs()[valid].max().item() for i in range(12))
        print(f"{impl:6s} {name:6s} final max|diff|={d:.2e}  per-layer max|diff|={dl:.2e}")
