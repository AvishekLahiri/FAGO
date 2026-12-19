"""LoRA fine-tuning of an open-weight VLM on the training split of the benchmark.

Prompt = exactly the prompt of annotate.py (guide + clarifications + paper context + figure), target =
the reference JSON. Loss only on the answer tokens. K-fold by paper, so each fold's adapter is scored on unseen papers;
serve the adapters with vLLM (--enable-lora) and annotate each fold's held-out ids with annotate.py --ids test_fK.txt --model fK.

Usage: train_lora.py --model PATH --work WORK_DIR --name train --out DIR [--folds 1 (all figures -> DIR/full) | --folds 3] [--fold k] [--epochs 2] [--max-side 1024]

FP8 checkpoints (e.g. Qwen3.8-27B-FP8) are trained as stored: the frozen block-FP8 weights are dequantised to bf16
per layer on the fly (forward and backward), so the adapter is fitted to exactly the weights vLLM serves.
The loss is computed only on the answer positions (logits_to_keep), which avoids a seq x 248k-vocab logit tensor.
"""
import argparse, json, math, os, random, sys, time
import numpy as np, torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import annotate as AA

KEYS = ["vt", "fn", "tasks", "methods", "datasets", "metrics", "panels", "kw"]


class _FP8Lin(torch.autograd.Function):
    """y = x W^T with W stored as block-FP8 (128x128 scales); W is dequantised per call and never stored for backward."""
    @staticmethod
    def forward(ctx, x, w, sinv, bs0, bs1):
        ctx.save_for_backward(w, sinv); ctx.bs = (bs0, bs1)
        return torch.nn.functional.linear(x, _deq(w, sinv, bs0, bs1, x.dtype))

    @staticmethod
    def backward(ctx, gy):
        w, sinv = ctx.saved_tensors
        return gy @ _deq(w, sinv, *ctx.bs, gy.dtype), None, None, None, None


def _deq(w, sinv, b0, b1, dt):
    s = sinv.repeat_interleave(b0, 0)[:w.shape[0]].repeat_interleave(b1, 1)[:, :w.shape[1]]
    return (w.to(torch.float32) * s).to(dt)


def patch_fp8():
    from transformers.integrations import finegrained_fp8 as F8
    def fwd(self, x):
        if self.weight.element_size() > 1: return torch.nn.functional.linear(x, self.weight, self.bias)
        b0, b1 = self.block_size or self.weight.shape
        y = _FP8Lin.apply(x, self.weight, self.weight_scale_inv, b0, b1)
        return y if self.bias is None else y + self.bias
    F8.FP8Linear.forward = fwd


def target(g):
    return json.dumps({k: g.get(k, []) for k in KEYS}, ensure_ascii=False)


def build(proc, r, g, work, max_side):
    im = Image.open(os.path.join(work, r["image"])).convert("RGB")
    if max(im.size) > max_side: im.thumbnail((max_side, max_side))
    msgs = [{"role": "system", "content": [{"type": "text", "text": AA.PROMPT}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": AA.context(r)}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    full = prompt + target(g) + "<|im_end|>\n"
    enc = proc(text=[full], images=[im], return_tensors="pt")
    plen = proc(text=[prompt], images=[im], return_tensors="pt")["input_ids"].shape[1]
    labels = enc["input_ids"].clone(); labels[:, :plen] = -100
    enc["labels"] = labels; enc["plen"] = plen
    return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--name", default="train", help="reads WORK_DIR/figures_NAME.jsonl and papers_NAME.jsonl")
    ap.add_argument("--labels", default=os.path.join(HERE, "..", "benchmark", "train.jsonl"))
    ap.add_argument("--folds", type=int, default=1); ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--epochs", type=float, default=2); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-side", type=int, default=1024)
    a = ap.parse_args()
    from transformers import AutoProcessor, AutoModelForImageTextToText, AutoConfig
    from peft import LoraConfig, get_peft_model
    for l in open(os.path.join(a.work, f"papers_{a.name}.jsonl")):
        p = json.loads(l); AA.PAPERS[p["paper"]] = p
    R = {r["fig_id"]: r for r in map(json.loads, open(os.path.join(a.work, f"figures_{a.name}.jsonl")))}
    G = {r["fig_id"]: r for r in map(json.loads, open(a.labels))}
    ids = list(G)
    y = [G[i]["vt"] for i in ids]; grp = [i.rsplit("-", 1)[0] for i in ids]
    os.makedirs(a.out, exist_ok=True)
    if a.folds == 1:  # final adapter on all reference figures, saved as <out>/full
        splits = [(list(range(len(ids))), [])]
    else:
        splits = list(StratifiedGroupKFold(a.folds, shuffle=True, random_state=0).split(ids, y, grp))
        for k, (tr, te) in enumerate(splits):
            open(os.path.join(a.out, f"test_f{k}.txt"), "w").write("\n".join(ids[j] for j in te) + "\n")
    name = lambda k: "full" if a.folds == 1 else f"f{k}"
    proc = AutoProcessor.from_pretrained(a.model)
    for k, (tr, te) in enumerate(splits):
        if a.fold >= 0 and k != a.fold: continue
        if os.path.exists(os.path.join(a.out, name(k), "adapter_config.json")): print("skip fold", k); continue
        torch.manual_seed(k); random.seed(k)
        patch_fp8()
        cfg_m = AutoConfig.from_pretrained(a.model); qc = getattr(cfg_m, "quantization_config", None)
        if qc:  # Qwen3.8-FP8 lists the MoE router "mlp.gate", which transformers substring-matches to the dense
            # mlp.gate_proj and then loads its FP8 bytes as bf16 without scales; drop those entries.
            qc["modules_to_not_convert"] = [m for m in qc.get("modules_to_not_convert", []) if not m.endswith("mlp.gate")]
        model = AutoModelForImageTextToText.from_pretrained(a.model, config=cfg_m, dtype=torch.bfloat16, device_map="cuda")
        for p_ in model.parameters(): p_.requires_grad_(False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                         target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
        model = get_peft_model(model, cfg); model.print_trainable_parameters()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
        tr_ids = [ids[j] for j in tr]
        nsteps = math.ceil(len(tr_ids) * a.epochs / a.accum); step = 0; t0 = time.time()
        sched = lambda s: min(1.0, (s + 1) / 5) * 0.5 * (1 + math.cos(math.pi * s / nsteps))  # warmup 5 + cosine
        order = []
        while len(order) < len(tr_ids) * a.epochs:
            o = tr_ids[:]; random.shuffle(o); order += o
        order = order[:int(len(tr_ids) * a.epochs)]
        model.train(); losses = []
        for n, fid in enumerate(order, 1):
            enc = build(proc, R[fid], G[fid], a.work, a.max_side); plen = enc.pop("plen")
            enc = {kk: v.cuda() for kk, v in enc.items()}; labels = enc.pop("labels")
            keep = labels.shape[1] - plen + 1  # logits at positions plen-1 .. end-1 predict the answer tokens
            logits = model(**enc, logits_to_keep=keep).logits[:, :-1].float()
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels[:, plen:].reshape(-1)) / a.accum; loss.backward(); losses.append(loss.item() * a.accum)
            if n % a.accum == 0 or n == len(order):
                for gp in opt.param_groups: gp["lr"] = a.lr * sched(step)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(); step += 1
                if step % 10 == 0:
                    print(f"fold {k} step {step}/{nsteps} loss {np.mean(losses[-80:]):.4f} {time.time() - t0:.0f}s", flush=True)
        model.save_pretrained(os.path.join(a.out, name(k)))
        del model, opt; torch.cuda.empty_cache()
    print("done")


if __name__ == "__main__":
    main()
