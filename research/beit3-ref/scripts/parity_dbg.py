import torch
from transformers import Beit3Model
fx = torch.load("./research/beit3-ref/fixtures/base_fixtures.pt")
m = Beit3Model.from_pretrained("./research/beit3-ref/converted/beit3-base").eval()
mask = (~fx["padding_mask"]).long()
for impl in ["eager","sdpa"]:
    m.config._attn_implementation = impl
    with torch.no_grad(): o = m(pixel_values=fx["pixel_values"], input_ids=fx["input_ids"], attention_mask=mask, output_hidden_states=True)
    ref = fx["joint"]["layers"]
    print(impl)
    for i in [0,1,2,5,11]:
        d=(o.hidden_states[i+1]-ref[i]).abs(); r=ref[i].abs()
        print(f" L{i}: vis max {d[:,:197].max():.2e} (ref absmax {r[:,:197].max():.1f}) | text-valid max {d[0,197:207].max():.2e}, {d[1,197:].max():.2e} | pad rows {d[0,207:].max():.2e}")
