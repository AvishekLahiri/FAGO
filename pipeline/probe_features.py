"""Frozen-encoder features for the linear probes.
image: C-RADIOv4-H; each figure is padded to a white square. text: Qwen3-Embedding-8B on section, caption and first citing sentence.

Usage: probe_features.py image|text --work WORK_DIR --name train|test --labels ../benchmark/train.jsonl
       -> WORK_DIR/feat_<image|text>_<name>.npy, one row per line of the labels file"""
import argparse, json, os, sys
import numpy as np, torch
from PIL import Image

MEAN_IN, STD_IN = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def square(im):
    im = im.convert("RGB"); w, h = im.size; s = max(w, h)
    c = Image.new("RGB", (s, s), (255, 255, 255)); c.paste(im, ((s - w) // 2, (s - h) // 2)); return c


def to_tensor(im, res, mean, std):
    im = square(im).resize((res, res), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.).permute(2, 0, 1)
    return (x - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[:, None, None]


def load_image_encoder():
    """returns (fn(batch_tensor)->emb, res, mean, std)"""
    from transformers import AutoModel
    m = AutoModel.from_pretrained("nvidia/C-RADIOv4-H", trust_remote_code=True).cuda().eval()
    def f(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(x * torch.tensor(STD_IN, device=x.device)[:, None, None] + torch.tensor(MEAN_IN, device=x.device)[:, None, None])
        summ, feat = (out.summary, out.features) if hasattr(out, "summary") else out
        return torch.cat([summ, feat.mean(1)], -1)
    return f, 512, MEAN_IN, STD_IN  # RADIO normalises internally: we undo ours above (input in [0,1])


def text_feats(recs):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("Qwen/Qwen3-Embedding-8B", device="cuda", model_kwargs={"torch_dtype": torch.bfloat16})
    inst = "Instruct: Classify the type and purpose of this scientific figure from its caption\nQuery: "
    txt = []
    for r in recs:
        men = r["mentions"][0]["text"][:400] if r["mentions"] else ""
        txt.append(inst + f"Section: {r['section']}. Caption: {r['caption'][:1500]} Cited as: {men}")
    return m.encode(txt, batch_size=8, normalize_embeddings=True, show_progress_bar=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("enc", choices=["image", "text"]); ap.add_argument("--work", required=True)
    ap.add_argument("--name", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    R = {r["fig_id"]: r for r in map(json.loads, open(os.path.join(a.work, f"figures_{a.name}.jsonl")))}
    recs = [R[json.loads(l)["fig_id"]] for l in open(a.labels)]
    out = os.path.join(a.work, f"feat_{a.enc}_{a.name}.npy")
    if a.enc == "text":
        np.save(out, text_feats(recs).astype(np.float32)); print(out); return
    f, res, mean, std = load_image_encoder(); E = []
    with torch.no_grad():
        for i in range(0, len(recs), a.bs):
            x = torch.stack([to_tensor(Image.open(os.path.join(a.work, r["image"])), res, mean, std) for r in recs[i:i + a.bs]]).cuda()
            E.append(f(x).float().cpu().numpy())
    E = np.concatenate(E); np.save(out, E); print(out, E.shape)


if __name__ == "__main__":
    main()
