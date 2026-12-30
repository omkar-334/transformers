import modal
R = "./research/beit3-ref/"
app = modal.App("beit3-gpu-parity")
image = (modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "pillow", "sentencepiece", "safetensors", "kernels==0.19.1")
    .env({"PYTHONPATH": "/root/tf"})
    .add_local_dir("./src/transformers", "/root/tf/transformers", ignore=["**/__pycache__/**"])
    .add_local_dir(R + "converted", "/root/converted", ignore=["beit3-large/**"])
    .add_local_file(R + "fixtures/base_fixtures.pt", "/root/base_fixtures.pt"))

@app.function(image=image, gpu="T4", timeout=1200)
def run():
    import torch, transformers
    print("transformers", transformers.__version__, transformers.__file__, "| torch", torch.__version__, torch.cuda.get_device_name(0))
    from transformers import (Beit3Model, Beit3ForImageClassification, Beit3ForVisualQuestionAnswering, Beit3ForVisualReasoning,
                              Beit3ForImageTextRetrieval, Beit3ForCaptioning)
    dev = "cuda"
    # 1) base backbone on GPU vs ORIGINAL torchscale fixtures (made on CPU fp32)
    fx = torch.load("/root/base_fixtures.pt"); mask = (~fx["padding_mask"]).long()
    m = Beit3Model.from_pretrained("/root/converted/beit3-base").eval().to(dev)
    cases = {"image": dict(pixel_values=fx["pixel_values"]),
             "text": dict(input_ids=fx["input_ids"], attention_mask=mask),
             "joint": dict(pixel_values=fx["pixel_values"], input_ids=fx["input_ids"], attention_mask=mask)}
    print("== base backbone: GPU (fp32) vs ORIGINAL (fixtures)")
    for impl in ["eager", "sdpa"]:
        m.config._attn_implementation = impl
        for name, kw in cases.items():
            with torch.no_grad(): o = m(**{k: v.to(dev) for k, v in kw.items()}).last_hidden_state.cpu()
            ref = fx[name]["encoder_out"]; valid = torch.ones(ref.shape[:2], dtype=torch.bool)
            if name != "image": valid[:, (0 if name == "text" else 197):] = mask.bool()
            print(f"  {impl:5s} {name:5s} max|diff|={(o-ref).abs()[valid].max().item():.2e} (ref absmax {ref.abs().max().item():.0f})")
    # 2) bf16/fp16 sanity: relative error vs fp32 GPU
    m.config._attn_implementation = "sdpa"; kw = {k: v.to(dev) for k, v in cases["joint"].items()}
    with torch.no_grad(): r32 = m(**kw).last_hidden_state
    for dt in [torch.float16, torch.bfloat16]:
        m16 = Beit3Model.from_pretrained("/root/converted/beit3-base", dtype=dt).eval().to(dev)
        kw16 = {k: (v.to(dt) if v.is_floating_point() else v) for k, v in kw.items()}
        with torch.no_grad(): o = m16(**kw16).last_hidden_state.float()
        print(f"  {dt} joint rel-err vs fp32 = {((o-r32).norm()/r32.norm()).item():.2e}, finite={bool(torch.isfinite(o).all())}")
    # 3) heads: GPU vs CPU (CPU already verified vs original), same inputs
    g = torch.Generator().manual_seed(0)
    def px(size, b=2): return torch.randn(b, 3, size, size, generator=g)
    def ids(L, b=2):
        x = torch.randint(4, 1000, (b, L), generator=g); am = torch.ones(b, L, dtype=torch.long); am[1, L//2:] = 0; return x, am
    def cmp(name, a, b): print(f"  {name}: max|diff|={(a.cpu()-b.cpu()).abs().max().item():.2e} (absmax {b.abs().max().item():.1f})")
    print("== heads: GPU vs CPU")
    def both(cls, path, kwf, getter):
        mc = cls.from_pretrained(path).eval(); mg = cls.from_pretrained(path).eval().to(dev)
        kw = kwf()
        with torch.no_grad(): c = mc(**kw); gg = mg(**{k: v.to(dev) for k, v in kw.items()})
        return getter(c), getter(gg)
    i, a = ids(64); x = px(224)
    c, gg = both(Beit3ForImageClassification, "/root/converted/beit3-base-in1k", lambda: dict(pixel_values=x), lambda o: o.logits); cmp("in1k logits", gg, c); print("   argmax equal:", (c.argmax(-1)==gg.cpu().argmax(-1)).all().item())
    x = px(480); c, gg = both(Beit3ForVisualQuestionAnswering, "/root/converted/beit3-base-vqa", lambda: dict(pixel_values=x, input_ids=i, attention_mask=a), lambda o: o.logits); cmp("vqa logits", gg, c)
    x2 = torch.stack([px(224), px(224)], 1); c, gg = both(Beit3ForVisualReasoning, "/root/converted/beit3-base-nlvr2", lambda: dict(pixel_values=x2, input_ids=i, attention_mask=a), lambda o: o.logits); cmp("nlvr2 logits", gg, c)
    x = px(384); c, gg = both(Beit3ForImageTextRetrieval, "/root/converted/beit3-base-retrieval", lambda: dict(pixel_values=x, input_ids=i, attention_mask=a), lambda o: o.logits_per_image); cmp("retrieval logits", gg, c)
    x = px(480); ic, ac = ids(20); c, gg = both(Beit3ForCaptioning, "/root/converted/beit3-base-captioning", lambda: dict(pixel_values=x, input_ids=ic, attention_mask=ac), lambda o: o.logits); cmp("captioning logits", gg, c)
    # 4) captioning generate() GPU vs CPU
    mc = Beit3ForCaptioning.from_pretrained("/root/converted/beit3-base-captioning").eval(); mg = mc.to(dev) if False else Beit3ForCaptioning.from_pretrained("/root/converted/beit3-base-captioning").eval().to(dev)
    x = px(480, 1); bos = torch.tensor([[0]])
    with torch.no_grad():
        oc = mc.generate(pixel_values=x, input_ids=bos, max_new_tokens=12, do_sample=False)
        og = mg.generate(pixel_values=x.to(dev), input_ids=bos.to(dev), max_new_tokens=12, do_sample=False).cpu()
    print("== generate (random image):\n  cpu:", oc.tolist(), "\n  gpu:", og.tolist(), "\n  identical:", torch.equal(oc, og))
    # 5) backward on GPU
    mg = Beit3ForImageClassification.from_pretrained("/root/converted/beit3-base-in1k").to(dev).train()
    mg(pixel_values=px(224).to(dev), labels=torch.tensor([1, 2]).to(dev)).loss.backward()
    print("== GPU backward OK, grads finite:", all(torch.isfinite(p.grad).all().item() for p in mg.parameters() if p.grad is not None))

@app.local_entrypoint()
def main(): run.remote()
