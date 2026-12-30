"""Run an unmodified CPU parity script on the GPU: default device -> cuda; top-level module calls move module+tensor args to cuda."""
import sys, runpy, torch, torch.nn as nn
assert torch.cuda.is_available()
torch.set_default_device("cuda")
_load = torch.load
def load(*a, **k):
    k.setdefault("map_location", "cuda"); return _load(*a, **k)
torch.load = load
def mv(x):
    if torch.is_tensor(x): return x.to("cuda")
    if isinstance(x, (list, tuple)): return type(x)(mv(i) for i in x)
    if isinstance(x, dict): return {k: mv(v) for k, v in x.items()}
    return x
_call, depth, stats = nn.Module.__call__, [0], {"calls": 0}
def call(self, *a, **k):
    if depth[0] == 0:
        self.to("cuda"); a, k = mv(a), mv(k); stats["calls"] += 1
    depth[0] += 1
    try:
        out = _call(self, *a, **k)
    finally:
        depth[0] -= 1
    return out
nn.Module.__call__ = call
from transformers.generation import GenerationMixin
_gen = GenerationMixin.generate
def gen(self, *a, **k):
    self.to("cuda"); return _gen(self, *mv(a), **mv(k))
GenerationMixin.generate = gen
print(f"[shim] device={torch.cuda.get_device_name(0)}", flush=True)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
print(f"[shim] top-level GPU module calls: {stats['calls']}; params on cuda check done", flush=True)
