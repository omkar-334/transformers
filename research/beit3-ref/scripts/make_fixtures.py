import sys, torch
sys.path.insert(0, "./research/beit3-ref/scripts")
from ref_load import load
torch.manual_seed(0)
m, sd = load("./research/beit3-ref/weights/beit3_base_patch16_224.pth")
m.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith("beit3.")}); m.eval()
px = torch.randn(2, 3, 224, 224)
ids = torch.randint(4, 64000, (2, 16)); ids[:, 0] = 0; ids[0, 9] = 2; ids[0, 10:] = 1; ids[1, 15] = 2
pad = torch.zeros(2, 16, dtype=torch.bool); pad[0, 10:] = True
out = {"pixel_values": px, "input_ids": ids, "padding_mask": pad}
def run(name, **kw):
    hs = []
    hooks = [l.register_forward_hook(lambda mod, i, o: hs.append(o[0].clone())) for l in m.encoder.layers]
    with torch.no_grad(): r = m(**kw)
    [h.remove() for h in hooks]
    out[name] = {"encoder_out": r["encoder_out"], "layers": torch.stack(hs), "split": r["multiway_split_position"]}
run("image", visual_tokens=px)
run("text", textual_tokens=ids, text_padding_position=pad)
run("joint", visual_tokens=px, textual_tokens=ids, text_padding_position=pad)
torch.save(out, "./research/beit3-ref/fixtures/base_fixtures.pt")
for k in ("image", "text", "joint"): print(k, out[k]["encoder_out"].shape, out[k]["encoder_out"].abs().mean().item(), out[k]["split"])
