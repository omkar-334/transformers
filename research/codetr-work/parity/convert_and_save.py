import sys
sys.path.insert(0, "./research/codetr-work/transformers/src/transformers/models/co_detr")
import importlib.util
spec = importlib.util.spec_from_file_location("convert_co_detr_to_hf",
    "./research/codetr-work/transformers/src/transformers/models/co_detr/convert_co_detr_to_hf.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
model = mod.convert("./research/codetr-work/ckpt/vit-large-coco/pytorch_model.pth",
                    "./research/codetr-work/ckpt/co-detr-vit-large-coco-hf")
print(sum(p.numel() for p in model.parameters()) / 1e6, "M params")
