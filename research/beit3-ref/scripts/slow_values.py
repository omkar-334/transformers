import sys, torch
from PIL import Image
from transformers import AutoProcessor, Beit3Model, Beit3ForImageClassification, Beit3ForImageTextRetrieval, Beit3ForVisualQuestionAnswering, Beit3ForVisualReasoning, Beit3ForCaptioning
S = sys.argv[1]
img = Image.open("tests/fixtures/tests_samples/COCO/000000039769.png").convert("RGB")
r = lambda t: [round(x, 4) for x in t.flatten().tolist()]
P = lambda n: AutoProcessor.from_pretrained(S + n)
texts = ["two cats lying on a pink couch", "a dog running on the beach", "a plate of food"]
kw = dict(padding="max_length", max_length=64, return_tensors="pt")
with torch.no_grad():
    n = "beit3-base-patch16-224"; p = P(n); m = Beit3Model.from_pretrained(S + n).eval()
    o = m(**p(images=img, return_tensors="pt")); print("VAL BASE", tuple(o.last_hidden_state.shape), r(o.last_hidden_state[0, :2, :3]))
    n = "beit3-base-patch16-224-in1k"; p = P(n); m = Beit3ForImageClassification.from_pretrained(S + n).eval()
    l = m(**p(images=img, return_tensors="pt")).logits; t = l[0].topk(3); print("VAL IN1K", tuple(l.shape), t.indices.tolist(), r(t.values), m.config.id2label[t.indices[0].item()])
    n = "beit3-base-patch16-384-coco-retrieval"; p = P(n); m = Beit3ForImageTextRetrieval.from_pretrained(S + n).eval()
    o = m(**p(images=img, text=texts, **kw)) if False else None
    ins = p(images=[img] * 3, text=texts, **kw); o = m(**ins)
    print("VAL RETR", tuple(o.logits_per_image.shape), r(o.logits_per_image[0]), "best", o.logits_per_image[0].argmax().item())
    n = "beit3-base-patch16-480-vqa"; p = P(n); m = Beit3ForVisualQuestionAnswering.from_pretrained(S + n).eval()
    l = m(**p(images=img, text=["What are the cats doing?"], **kw)).logits; t = l[0].topk(3); print("VAL VQA", tuple(l.shape), t.indices.tolist(), r(t.values))
    n = "beit3-base-patch16-224-nlvr2"; p = P(n); m = Beit3ForVisualReasoning.from_pretrained(S + n).eval()
    a = p.image_processor(img, return_tensors="pt").pixel_values; b = p.image_processor(img.transpose(Image.FLIP_LEFT_RIGHT), return_tensors="pt").pixel_values
    t = p(text=["There are two cats."], **kw); l = m(input_ids=t.input_ids, attention_mask=t.attention_mask, pixel_values=torch.stack([a, b], 1)).logits
    print("VAL NLVR2", tuple(l.shape), r(l), r(l.softmax(-1)))
    n = "beit3-base-patch16-480-coco-captioning"; p = P(n); m = Beit3ForCaptioning.from_pretrained(S + n).eval()
    pv = p(images=img, return_tensors="pt").pixel_values
    g = m.generate(input_ids=torch.tensor([[0]]), pixel_values=pv, max_new_tokens=20, do_sample=False)
    print("VAL CAP", g[0].tolist(), repr(p.tokenizer.decode(g[0], skip_special_tokens=True)))
