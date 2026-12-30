import sys, torch
sys.path.insert(0, "./research/beit3-ref")
from torchscale.architecture.config import EncoderConfig
from torchscale.model.BEiT3 import BEiT3

def get_config(size="base", img_size=224, normalize_output=True):
    d, h, l = (768, 12, 12) if size == "base" else (1024, 16, 24)
    return EncoderConfig(img_size=img_size, patch_size=16, vocab_size=64010, multiway=True,
        layernorm_embedding=False, normalize_output=normalize_output, no_output_layer=True,
        drop_path_rate=0, encoder_embed_dim=d, encoder_attention_heads=h, encoder_ffn_embed_dim=d*4,
        encoder_layers=l, checkpoint_activations=None)

def load(path, size="base", **kw):
    m = BEiT3(get_config(size, **kw)).eval()
    sd = torch.load(path, map_location="cpu")
    sd = sd.get("model", sd)
    return m, sd
if __name__ == "__main__":
    m, sd = load(sys.argv[1])
    print(len(sd), list(sd)[:8])
    sd2 = {k.replace("beit3.", "", 1) if k.startswith("beit3.") else k: v for k, v in sd.items()}
    print(m.load_state_dict(sd2, strict=False))
    print({k for k in sd if not k.startswith("beit3.")})
    for k, v in sd.items():
        if "layers.0." in k or "layers" not in k: print(k, tuple(v.shape))
