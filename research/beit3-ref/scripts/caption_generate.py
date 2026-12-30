import sys, io, urllib.request, torch
sys.path.insert(0, "./research/beit3-ref/scripts")
import orig_import as O
from PIL import Image
from torchvision import transforms as T
from transformers import Beit3ForCaptioning, XLMRobertaTokenizer
W = "./research/beit3-ref/weights/"
tok = XLMRobertaTokenizer.from_pretrained("./research/beit3-ref/tok")
img = Image.open(io.BytesIO(urllib.request.urlopen("http://images.cocodataset.org/val2017/000000039769.jpg").read())).convert("RGB")
x = T.Compose([T.Resize((480, 480), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize((.5,)*3, (.5,)*3)])(img).unsqueeze(0)
ref = O.orig.beit3_base_patch16_480_captioning().eval(); sd = torch.load(W + "beit3_base_patch16_480_coco_captioning.pth", map_location="cpu"); ref.load_state_dict(sd.get("model", sd))
hf = Beit3ForCaptioning.from_pretrained("./research/beit3-ref/converted/beit3-base-captioning").eval()
N = 20
# original-style greedy decoding (recomputing everything, equivalent to its incremental state)
ids = [tok.bos_token_id]
with torch.no_grad():
    for _ in range(N):
        t = torch.tensor([ids + [tok.mask_token_id]])
        lg, _ = ref(image=x, text_ids=t, padding_mask=torch.zeros_like(t, dtype=torch.bool), language_masked_pos=None)
        nxt = lg[0, -1].argmax().item(); ids.append(nxt)
        if nxt == tok.eos_token_id: break
with torch.no_grad():
    out = hf.generate(input_ids=torch.tensor([[tok.bos_token_id]]), pixel_values=x, max_new_tokens=N, do_sample=False, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
print("original greedy:", tok.decode(ids, skip_special_tokens=True)); print("HF generate    :", tok.decode(out[0], skip_special_tokens=True))
print("token ids identical:", ids == out[0].tolist(), len(ids))
