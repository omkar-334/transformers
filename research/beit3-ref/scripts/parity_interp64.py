import sys, torch
sys.path.insert(0, "./research/beit3-ref/scripts")
from ref_load import get_config
import torchscale.component.feedforward_network as ff
def _fwd(self, x):
    shp = x.shape; x = x.reshape(-1, x.size(-1)); x = self.activation_fn(self.fc1(x)); x = self.activation_dropout_module(x)
    if self.ffn_layernorm is not None: x = self.ffn_layernorm(x)
    return self.dropout_module(self.fc2(x).view(shp))
ff.FeedForwardNetwork.forward = _fwd
from torchscale.model.BEiT3 import BEiT3
from transformers import Beit3Model
sd = torch.load("./research/beit3-ref/weights/beit3_base_patch16_224.pth", map_location="cpu"); sd = sd.get("model", sd)
hf = Beit3Model.from_pretrained("./research/beit3-ref/converted/beit3-base", dtype=torch.float64, attn_implementation="eager").eval()
torch.manual_seed(0); ids = torch.randint(4, 1000, (2, 12)); pad = torch.zeros(2, 12, dtype=torch.bool); pad[1, 8:] = True
for size in [288, 384, 480]:
    ref = BEiT3(get_config("base", img_size=size)).eval()
    ck = {k[6:]: v.clone().double() for k, v in sd.items() if k.startswith("beit3.")}
    key = "encoder.embed_positions.A.weight"; pe = ck[key]; emb = pe.shape[-1]
    npch = ref.vision_embed.num_patches; extra_n = ref.vision_embed.num_position_embeddings() + 2 - npch
    o, n = int((pe.shape[-2] - extra_n) ** 0.5), int(npch ** 0.5)
    pt = pe[extra_n:].reshape(-1, o, o, emb).permute(0, 3, 1, 2)
    pt = torch.nn.functional.interpolate(pt, size=(n, n), mode="bicubic", align_corners=False)
    ck[key] = torch.cat((pe[:extra_n].unsqueeze(0), pt.permute(0, 2, 3, 1).flatten(1, 2)), dim=1).squeeze(0)
    ref = ref.double(); ref.load_state_dict(ck)
    px = torch.randn(2, 3, size, size, dtype=torch.float64)
    with torch.no_grad():
        ri = ref(textual_tokens=None, visual_tokens=px)["encoder_out"]; hi = hf(pixel_values=px, interpolate_pos_encoding=True).last_hidden_state
        rj = ref(visual_tokens=px, textual_tokens=ids, text_padding_position=pad)["encoder_out"]
        hj = hf(pixel_values=px, input_ids=ids, attention_mask=(~pad).long(), interpolate_pos_encoding=True).last_hidden_state
    valid = torch.ones(rj.shape[:2], dtype=torch.bool); valid[:, 1 + (size // 16) ** 2:] = ~pad
    print(f"FP64 size {size}: image max|diff| = {(hi-ri).abs().max().item():.2e}   joint+pad = {(hj-rj).abs()[valid].max().item():.2e}", flush=True)
