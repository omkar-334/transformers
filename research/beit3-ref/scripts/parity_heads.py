import sys, os, io, urllib.request, torch
sys.path.insert(0, "./research/beit3-ref/scripts")
import orig_import as O
from PIL import Image
from torchvision import transforms as T
from transformers import XLMRobertaTokenizer, Beit3ForVisualQuestionAnswering, Beit3ForVisualReasoning, Beit3ForImageTextRetrieval
sys.path.insert(0, "./src/transformers/models/beit3")
from convert_beit3_original_to_pytorch import convert_beit3_checkpoint
W = "./research/beit3-ref/weights/"
tok = XLMRobertaTokenizer.from_pretrained("./research/beit3-ref/tok")
img = Image.open(io.BytesIO(urllib.request.urlopen("http://images.cocodataset.org/val2017/000000039769.jpg").read())).convert("RGB")
img2 = img.transpose(Image.FLIP_LEFT_RIGHT).resize((300, 200))
def px(size, im=img): return T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize((.5,)*3, (.5,)*3)])(im).unsqueeze(0)
def txt(texts, L=64):
    e = tok(texts, padding="max_length", max_length=L, truncation=True, return_tensors="pt")
    return e["input_ids"], e["attention_mask"], (e["attention_mask"] == 0)   # original padding_mask: True = pad
def load_orig(model, ckpt):
    sd = torch.load(W + ckpt + ".pth", map_location="cpu"); sd = sd.get("model", sd)
    print("  original load:", model.load_state_dict(sd, strict=False)); return model.eval()
def report(name, a, b): print(f"  {name}: max|diff| = {(a-b).abs().max().item():.2e}   (ref absmax {b.abs().max().item():.2f})")

if os.path.exists(W + "beit3_base_patch16_480_vqa.pth"):
    print("VQA 480")
    ids, am, pm = txt(["What are the cats doing?", "How many cats are there?"]); x = px(480).repeat(2, 1, 1, 1)
    ref = load_orig(O.orig.beit3_base_patch16_480_vqav2(), "beit3_base_patch16_480_vqa")
    hf = convert_beit3_checkpoint(W + "beit3_base_patch16_480_vqa.pth", "vqa", "base", 480, "./research/beit3-ref/converted/beit3-base-vqa").eval()
    with torch.no_grad(): r = ref(image=x, question=ids, padding_mask=pm); h = hf(pixel_values=x, input_ids=ids, attention_mask=am).logits
    report("logits", h, r); print("  top3 answers HF:", h[0].topk(3).indices.tolist(), "orig:", r[0].topk(3).indices.tolist())

if os.path.exists(W + "beit3_base_patch16_224_nlvr2.pth"):
    print("NLVR2 224")
    ids, am, pm = txt(["There are two cats.", "A dog is shown."]); xa = px(224).repeat(2, 1, 1, 1); xb = torch.cat([px(224, img2), px(224, img2)])
    ref = load_orig(O.orig.beit3_base_patch16_224_nlvr2(), "beit3_base_patch16_224_nlvr2")
    hf = convert_beit3_checkpoint(W + "beit3_base_patch16_224_nlvr2.pth", "nlvr2", "base", 224, "./research/beit3-ref/converted/beit3-base-nlvr2").eval()
    with torch.no_grad(): r = ref(image_a=xa, image_b=xb, text_description=ids, padding_mask=pm); h = hf(pixel_values=torch.stack([xa, xb], 1), input_ids=ids, attention_mask=am).logits
    report("logits", h, r); print("  probs HF:", h.softmax(-1).tolist(), "orig:", r.softmax(-1).tolist())

if os.path.exists(W + "beit3_base_patch16_384_coco_retrieval.pth"):
    print("Retrieval 384")
    texts = ["two cats lying on a pink couch", "a dog running on the beach", "a plate of food"]
    ids, am, pm = txt(texts); x = torch.cat([px(384), px(384, img2)])
    ref = load_orig(O.orig.beit3_base_patch16_384_retrieval(), "beit3_base_patch16_384_coco_retrieval")
    hf = convert_beit3_checkpoint(W + "beit3_base_patch16_384_coco_retrieval.pth", "retrieval", "base", 384, "./research/beit3-ref/converted/beit3-base-retrieval").eval()
    with torch.no_grad():
        rv, _ = ref(image=x, only_infer=True); _, rl = ref(text_description=ids, padding_mask=pm, only_infer=True)
        o = hf(pixel_values=x, input_ids=ids, attention_mask=am)
        o2 = hf(pixel_values=x, input_ids=ids[:2], attention_mask=am[:2], return_loss=True)   # matched 2x2 pairs for the loss
        rloss, _, _ = ref.criterion(rv, rl[:2], ref.logit_scale.exp())
    report("image_embeds", o.image_embeds, rv); report("text_embeds", o.text_embeds, rl)
    rlogits = (ref.logit_scale.exp() * rv @ rl.t()); report("logits_per_image", o.logits_per_image, rlogits)
    print("  best caption per image HF:", o.logits_per_image.argmax(-1).tolist(), "orig:", rlogits.argmax(-1).tolist())
    print(f"  contrastive loss HF {o2.loss.item():.6f} vs original {rloss.item():.6f}")

if os.path.exists(W + "beit3_base_patch16_480_coco_captioning.pth"):
    from transformers import Beit3ForCaptioning
    print("Captioning 480")
    ids, am, pm = txt(["a couple of cats laying on a pink couch", "two cats"], L=20); x = px(480).repeat(2, 1, 1, 1)
    ref = load_orig(O.orig.beit3_base_patch16_480_captioning(), "beit3_base_patch16_480_coco_captioning")
    hf = convert_beit3_checkpoint(W + "beit3_base_patch16_480_coco_captioning.pth", "captioning", "base", 480, "./research/beit3-ref/converted/beit3-base-captioning").eval()
    with torch.no_grad():
        r, _ = ref(image=x, text_ids=ids, padding_mask=pm, language_masked_pos=None); h = hf(pixel_values=x, input_ids=ids, attention_mask=am).logits
    valid = am.bool(); print(f"  logits (valid text positions) max|diff| = {(h-r).abs()[valid].max().item():.2e}  (ref absmax {r.abs().max().item():.1f})")
    print("  argmax equal:", bool((h.argmax(-1) == r.argmax(-1))[valid].all()))
