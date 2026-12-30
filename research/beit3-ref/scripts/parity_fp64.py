import sys, torch
sys.path.insert(0, "./research/beit3-ref/scripts")
from ref_load import load
import torchscale.component.feedforward_network as ff
def _fwd(self, x):  # same as original but without the fp32 round-trip of the activation (it would defeat an fp64 check)
    shp = x.shape; x = x.reshape(-1, x.size(-1)); x = self.fc1(x); x = self.activation_fn(x)
    x = self.activation_dropout_module(x)
    if self.ffn_layernorm is not None: x = self.ffn_layernorm(x)
    return self.dropout_module(self.fc2(x).view(shp))
ff.FeedForwardNetwork.forward = _fwd
from transformers import Beit3Model
fx = torch.load("./research/beit3-ref/fixtures/base_fixtures.pt")
ref, sd = load("./research/beit3-ref/weights/beit3_base_patch16_224.pth")
ref.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith("beit3.")}); ref = ref.double().eval()
m = Beit3Model.from_pretrained("./research/beit3-ref/converted/beit3-base", dtype=torch.float64).eval()
px, ids, pad = fx["pixel_values"].double(), fx["input_ids"], fx["padding_mask"]; mask = (~pad).long()
cases = {"image": (dict(visual_tokens=px), dict(pixel_values=px)),
 "text": (dict(textual_tokens=ids, text_padding_position=pad), dict(input_ids=ids, attention_mask=mask)),
 "joint": (dict(visual_tokens=px, textual_tokens=ids, text_padding_position=pad), dict(pixel_values=px, input_ids=ids, attention_mask=mask))}
for impl in ["eager", "sdpa"]:
    m.config._attn_implementation = impl
    for name, (rk, hk) in cases.items():
        with torch.no_grad(): r = ref(**rk)["encoder_out"]; o = m(**hk).last_hidden_state
        valid = torch.ones(r.shape[:2], dtype=torch.bool)
        if name != "image": valid[:, (0 if name == "text" else 197):] = mask.bool()
        print(f"fp64 {impl:5s} {name:6s} max|diff| = {(o-r).abs()[valid].max().item():.2e}")
