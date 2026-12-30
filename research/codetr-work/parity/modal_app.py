"""Short, detached GPU run of `gpu_eval.py` on Modal. Hard cost guards: one A10G, 15 min timeout, no retries, no volumes.

    modal run --detach parity/modal_app.py --n 60 --parity 3
    modal app logs <app-id>          # read the `RESULT ...` lines
    modal app list                   # make sure nothing is left running afterwards
"""
import modal

SRC = "./research/codetr-work/snapshot/src"
PARITY = "./research/codetr-work/parity"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.15.0", "torchvision==0.29.2", "numpy==2.3.5", "pillow==13.0.0", "pycocotools",
        "huggingface-hub==2.5.0", "hf-xet", "safetensors==0.8.0", "tokenizers==0.23.3", "regex", "pyyaml",
        "requests", "tqdm", "packaging", "filelock",
    )
    .env({"PYTHONPATH": "/root/src", "PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(SRC, "/root/src", ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_file(f"{PARITY}/reference_codetr.py", "/root/parity/reference_codetr.py")
    .add_local_file(f"{PARITY}/gpu_eval.py", "/root/parity/gpu_eval.py")
)

app = modal.App("co-detr-parity-tmp", image=image)


@app.function(gpu="A10G", cpu=6, timeout=12600, retries=0, max_containers=1)
def run(n: int, parity: int, short: int, long: int):
    import sys

    sys.path.insert(0, "/root/parity")
    import gpu_eval

    return gpu_eval.main(n=n, parity=parity, short=short, long=long, cache_dir="/tmp/coco")


@app.local_entrypoint()
def main(n: int = 60, parity: int = 3, short: int = 1280, long: int = 2048):
    # fire-and-forget: keeps running on Modal even if this client is killed; read results with `modal app logs`
    call = run.spawn(n, parity, short, long)
    print("SPAWNED", call.object_id)
