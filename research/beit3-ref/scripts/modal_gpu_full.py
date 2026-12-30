import modal, os, pathlib
R = "./research/beit3-ref/"; W = "./"
app = modal.App("beit3-gpu-full")
def repo_ignore(p):
    p = pathlib.PurePath(p); s = p.as_posix()
    if "__pycache__" in s or s.endswith(".pyc"): return True
    parts = p.parts
    if "models" in parts and parts[0] == "tests":
        i = parts.index("models"); return len(parts) > i + 1 and parts[i + 1] not in ("beit3", "__init__.py")
    return False
image = (modal.Image.debian_slim(python_version="3.11").apt_install("git")
    .pip_install("torch", "torchvision", "transformers", "pillow", "sentencepiece==0.2.0", "safetensors", "kernels==0.19.1",
                 "pytest", "pytest-timeout", "pytest-xdist", "parameterized", "accelerate", "psutil", "timm", "fairscale", "einops", "datasets", "requests", "numpy", "regex")
    .pip_install("torchscale", extra_options="--no-deps")
    .env({"PYTHONPATH": "/root/repo/src", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
    .add_local_dir(W + "src/transformers", "/root/repo/src/transformers", ignore=repo_ignore)
    .add_local_dir(W + "tests", "/root/repo/tests", ignore=repo_ignore)
    .add_local_dir(W + "utils", "/root/repo/utils", ignore=repo_ignore)
    .add_local_file(W + "conftest.py", "/root/repo/conftest.py").add_local_file(W + "pyproject.toml", "/root/repo/pyproject.toml")
    .add_local_file(W + "setup.py", "/root/repo/setup.py")
    .add_local_dir(R + "unilm", "/root/ref/unilm", ignore=repo_ignore)
    .add_local_dir(R + "tok", "/root/ref/tok").add_local_dir(R + "weights", "/root/ref/weights")
    .add_local_dir(R + "converted", "/root/ref/converted", ignore=["beit3-large/**"])
    .add_local_dir(R + "fixtures", "/root/ref/fixtures")
    .add_local_dir(R + "modal_scripts", "/root/ref/scripts"))

import subprocess
def sh(cmd, cwd, env=None, timeout=3000):
    e = dict(os.environ); e.update(env or {})
    r = subprocess.run(cmd, cwd=cwd, env=e, capture_output=True, text=True, timeout=timeout)
    out = r.stdout + "\n--- stderr ---\n" + r.stderr
    return f"$ {' '.join(cmd)}  (exit {r.returncode})\n" + out

@app.function(image=image, gpu="A10G", timeout=7200)
def parity():
    import torch
    outs = [f"torch {torch.__version__} | {torch.cuda.get_device_name(0)} | cc {torch.cuda.get_device_capability(0)}"]
    for s in ["parity_base", "parity_fp64", "parity_cls", "parity_heads", "parity_large_random", "parity_large_real", "caption_generate", "imagenet_eval"]:
        try: o = sh(["python", "/root/ref/scripts/gpu_shim.py", f"/root/ref/scripts/{s}.py"], "/root/ref/scripts", env=({"USE_HUB_KERNELS": "NO"} if s == "parity_fp64" else {}), timeout=3300)
        except Exception as ex: o = f"{s}: EXC {ex!r}"
        o = "\n".join(l for l in o.split("\n") if "Loading weights" not in l and "━" not in l)
        print(f"\n######## {s}\n{o[-6000:]}", flush=True); outs.append(f"######## {s}\n{o}")
    return "\n".join(outs)

@app.function(image=image, gpu="A10G:2", timeout=7200)
def pytests():
    import torch
    outs = [f"torch {torch.__version__} | {torch.cuda.device_count()}x {torch.cuda.get_device_name(0)}"]
    for tag, env in [("default", {}), ("RUN_SLOW=1", {"RUN_SLOW": "1"})]:
        if tag == "default":
            dbg = """
import torch, sys
sys.path.insert(0, '/root/repo')
from torch.nn.attention import sdpa_kernel
from tests.models.beit3 import test_modeling_beit3 as T
t = T.Beit3ModelTest('test_model'); t.setUp()
for cls in t.all_model_classes:
    cfg, inp = t.model_tester.prepare_config_and_inputs_for_common()
    m = cls(cfg).to('cuda', torch.float16).eval(); m.config._attn_implementation = 'sdpa'
    inp = {k: (v.to('cuda', torch.float16) if v.is_floating_point() else v.to('cuda')) for k, v in inp.items() if k != 'attention_mask'}
    try:
        with sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION), torch.no_grad(): m(**inp)
        print('FLASH OK  ', cls.__name__)
    except Exception as e: print('FLASH FAIL', cls.__name__, str(e)[:80])
"""
            outs.append("######## flash per-class\n" + sh(["python", "-c", dbg], "/root/repo"))
            print(outs[-1], flush=True)
        o = sh(["python", "-m", "pytest", "tests/models/beit3", "-q", "-rsfE", "--tb=short", "-p", "no:cacheprovider", "--timeout=900"], "/root/repo", env=env, timeout=3300)
        print(f"\n######## pytest [{tag}]\n{o[-7000:]}", flush=True); outs.append(f"######## pytest [{tag}]\n{o}")
    return "\n".join(outs)

@app.local_entrypoint()
def main():
    a = parity.spawn(); b = pytests.spawn()
    for name, h in [("pytests", b), ("parity", a)]:
        try: txt = h.get()
        except Exception as ex: txt = f"FAILED: {ex!r}"
        open(R + f"modal_gpu_logs/{name}.log", "w").write(txt); print(f"=== {name} done, log saved ===")
