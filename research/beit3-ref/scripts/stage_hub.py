import sys, json, shutil, os, torch
sys.path.insert(0, "./src/transformers/models/beit3")
from convert_beit3_original_to_pytorch import convert_beit3_checkpoint
from transformers import Beit3Processor, XLMRobertaTokenizer, ViTImageProcessor, ConvNextImageProcessor, AutoConfig
from PIL import Image
W = "./research/beit3-ref/weights/"; S = "./research/beit3-ref/hub_staging/"
USER = "omkar334"
# (repo, pth, task, size, image_size, kind, one-line description, pipeline_tag)
SPECS = [
 ("beit3-base-patch16-224", "beit3_base_patch16_224", "pretrain", "base", 224, "vl", "Pre-trained BEiT-3 base backbone (`Beit3Model`).", "feature-extraction"),
 ("beit3-large-patch16-224", "beit3_large_patch16_224", "pretrain", "large", 224, "vl", "Pre-trained BEiT-3 large backbone (`Beit3Model`).", "feature-extraction"),
 ("beit3-base-patch16-224-in1k", "beit3_base_patch16_224_in1k", "image_classification", "base", 224, "in1k", "BEiT-3 base fine-tuned on ImageNet-1k (`Beit3ForImageClassification`).", "image-classification"),
 ("beit3-base-patch16-224-nlvr2", "beit3_base_patch16_224_nlvr2", "nlvr2", "base", 224, "vl", "BEiT-3 base fine-tuned on NLVR2 (`Beit3ForVisualReasoning`, takes a pair of images and a statement).", "image-text-to-text"),
 ("beit3-base-patch16-384-coco-retrieval", "beit3_base_patch16_384_coco_retrieval", "retrieval", "base", 384, "vl", "BEiT-3 base fine-tuned for COCO image-text retrieval (`Beit3ForImageTextRetrieval`).", "zero-shot-image-classification"),
 ("beit3-base-patch16-480-vqa", "beit3_base_patch16_480_vqa", "vqa", "base", 480, "vl", "BEiT-3 base fine-tuned on VQAv2 (`Beit3ForVisualQuestionAnswering`); the 3129 logits index the VQAv2 answer vocabulary of the original `answer2label.txt`.", "visual-question-answering"),
 ("beit3-base-patch16-480-coco-captioning", "beit3_base_patch16_480_coco_captioning", "captioning", "base", 480, "vl", "BEiT-3 base fine-tuned for COCO captioning (`Beit3ForCaptioning`).", "image-to-text"),
]
if __name__ == '__main__':
    only = sys.argv[1:]

    tok = XLMRobertaTokenizer.from_pretrained("./research/beit3-ref/tok")
    imnet_labels = AutoConfig.from_pretrained("google/vit-base-patch16-224").id2label   # standard ImageNet-1k order (verified: 285=Egyptian cat, 281=tabby)
    for repo, pth, task, size, img, kind, desc, tag in SPECS:
        if only and repo not in only: continue
        out = S + repo; shutil.rmtree(out, ignore_errors=True)
        m = convert_beit3_checkpoint(W + pth + ".pth", task, size, img, out)
        if kind == "in1k":
            m.config.id2label = {int(k): v for k, v in imnet_labels.items()}; m.config.label2id = {v: int(k) for k, v in imnet_labels.items()}
            m.save_pretrained(out)
            ip = ConvNextImageProcessor(size={"shortest_edge": img}, crop_pct=1.0, resample=3, image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225])
        else:
            ip = ViTImageProcessor(size={"height": img, "width": img}, resample=3, image_mean=[0.5] * 3, image_std=[0.5] * 3)
        Beit3Processor(image_processor=ip, tokenizer=tok).save_pretrained(out)
        print(repo, sorted(os.listdir(out)), f"{sum(p.numel() for p in m.parameters())/1e6:.1f}M params", flush=True)
