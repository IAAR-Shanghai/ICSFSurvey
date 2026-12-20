"""
Replication of the consistency profile (Section 2.2 and Appendix A of the survey).

Design choices:
1) Matched sample size: |Y| = 10 at every level. The main statistic is the unbiased pairwise
   agreement p2_hat = sum_v n_v(n_v-1) / (n(n-1)), an unbiased estimator of sum_v p_v^2 that
   does not depend on n. The modal share is recorded as well, for comparison.
2) Deterministic decoding configurations may inflate agreement: ten configurations are used and
   the stochastic subset is recorded separately, so that their contribution can be removed.
3) Out-of-set answers: extraction is constrained to each item's legal answer set, and the share
   of legal answers (validity) is recorded at every level.
4) Depth confound of the latent probe: besides single-head isolation, a direct logit attribution
   (DLA) probe is run. It leaves the forward pass intact and decodes each head's contribution to
   the residual stream through the final norm and lm_head, so every block is treated identically.
"""

import argparse
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DIGITS = [str(d) for d in range(10)]

# ---------------------------------------------------------------- tasks

def make_counting_tasks(n=40, seed=0):
    rng = random.Random(seed)
    items = []
    while len(items) < n * 3:
        k = rng.randint(2, 8)
        s = "".join("." if rng.random() < 0.5 else "!" for _ in range(k))
        gold = s.count(".")
        if 1 <= gold <= 9:
            items.append({"q": f'How many full stops (periods) are there: "{s}"',
                          "gold": str(gold), "legal": DIGITS})
        if len(items) > 500:
            break
    return items[:n]


def load_gsm8k(n=40):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = []
    for r in ds:
        m = re.search(r"####\s*(-?[\d,]+)", r["answer"])
        if not m:
            continue
        g = m.group(1).replace(",", "")
        if not (g.isdigit() and 0 <= int(g) <= 9):
            continue
        items.append({"q": r["question"], "gold": g, "legal": DIGITS})
        if len(items) >= n:
            break
    return items


def load_factual(n=40):
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "high_school_mathematics", split="test")
    items = []
    for r in ds:
        ch = r["choices"]
        q = (r["question"] + "\n" + "\n".join(f"{i}. {c}" for i, c in enumerate(ch))
             + "\nAnswer with the option number only.")
        items.append({"q": q, "gold": str(r["answer"]),
                      "legal": [str(i) for i in range(len(ch))]})
        if len(items) >= n:
            break
    return items


TASKS = {"counting": make_counting_tasks, "gsm8k": load_gsm8k, "mmlu_math": load_factual}

# ---------------------------------------------------------------- metrics


def pairwise_agreement(samples):
    """Unbiased pairwise agreement: the probability that two independent samples agree.
    Its expectation does not depend on |Y|."""
    v = [s for s in samples if s is not None]
    n = len(v)
    if n < 2:
        return None
    c = Counter(v)
    return sum(k * (k - 1) for k in c.values()) / (n * (n - 1))


def modal_share(samples):
    v = [s for s in samples if s is not None]
    if not v:
        return None
    return Counter(v).most_common(1)[0][1] / len(v)


def validity(samples, legal):
    v = [s for s in samples if s is not None]
    if not v:
        return 0.0
    return sum(1 for x in v if x in legal) / len(v)


def summarize(samples, legal):
    return {"samples": samples,
            "pair_agr": pairwise_agreement(samples),
            "modal": modal_share(samples),
            "validity": validity(samples, legal),
            "n": sum(1 for s in samples if s is not None)}


def extract(text, legal):
    """'Answer: X' if X is legal; otherwise the last legal integer in the text; otherwise None."""
    m = re.search(r"Answer:\s*(-?\d+)", text)
    if m and m.group(1) in legal:
        return m.group(1)
    nums = re.findall(r"-?\d+", text)
    for x in reversed(nums):
        if x in legal:
            return x
    return None

# ---------------------------------------------------------------- the three levels


def build_prompt(tok, q, cot):
    instr = (f"{q}\n\nThink step by step, then end your reply with 'Answer: <number>'."
             if cot else f"{q}\n\nReply with the final number only.")
    return tok.apply_chat_template([{"role": "user", "content": instr}],
                                   tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def response_layer(model, tok, item, n=10):
    ids = tok(build_prompt(tok, item["q"], True), return_tensors="pt").to(model.device)
    outs = []
    for _ in range(n):
        g = model.generate(**ids, do_sample=True, top_p=0.9, temperature=0.7,
                           max_new_tokens=256, pad_token_id=tok.eos_token_id)
        outs.append(extract(tok.decode(g[0][ids["input_ids"].shape[1]:],
                                       skip_special_tokens=True), item["legal"]))
    return outs


# Ten decoding configurations; the first two are deterministic and can be left out in the analysis
DEC_CFGS = [
    ("greedy",   dict(do_sample=False), True),
    ("beam4",    dict(do_sample=False, num_beams=4), True),
    ("samp10",   dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0), False),
    ("samp07",   dict(do_sample=True, temperature=0.7, top_k=0, top_p=1.0), False),
    ("samp13",   dict(do_sample=True, temperature=1.3, top_k=0, top_p=1.0), False),
    ("topk50",   dict(do_sample=True, top_k=50, temperature=1.0), False),
    ("topk10",   dict(do_sample=True, top_k=10, temperature=1.0), False),
    ("topp90",   dict(do_sample=True, top_p=0.9, temperature=1.0), False),
    ("topp95",   dict(do_sample=True, top_p=0.95, temperature=1.0), False),
    ("topp70",   dict(do_sample=True, top_p=0.7, temperature=1.0), False),
]


@torch.no_grad()
def decoding_layer(model, tok, item):
    ids = tok(build_prompt(tok, item["q"], False), return_tensors="pt").to(model.device)
    outs = []
    for _, cfg, _ in DEC_CFGS:
        g = model.generate(**ids, max_new_tokens=48,
                           pad_token_id=tok.eos_token_id, **cfg)
        outs.append(extract(tok.decode(g[0][ids["input_ids"].shape[1]:],
                                       skip_special_tokens=True), item["legal"]))
    return outs


class _Capture:
    """Capture the input of o_proj in a block (the concatenated per-head attention outputs)."""

    def __init__(self, attn):
        self.attn, self.h, self.val = attn, None, None

    def _hook(self, mod, args):
        self.val = args[0].detach()

    def __enter__(self):
        self.h = self.attn.o_proj.register_forward_pre_hook(self._hook)
        return self

    def __exit__(self, *a):
        self.h.remove()


class HeadIsolate:
    """Single-head isolation: keep head h and zero the others. The severity of this intervention
    depends on depth; it is kept for comparison with the depth-matched probe."""

    def __init__(self, attn, nh, hd, keep):
        self.m, self.nh, self.hd, self.keep, self.h = attn.o_proj, nh, hd, keep, None

    def _hook(self, mod, args):
        x = args[0]
        b, s, hid = x.shape
        x = x.view(b, s, self.nh, self.hd).clone()
        mask = torch.zeros(self.nh, device=x.device, dtype=x.dtype)
        mask[self.keep] = 1.0
        return ((x * mask.view(1, 1, -1, 1)).view(b, s, hid),) + args[1:]

    def __enter__(self):
        self.h = self.m.register_forward_pre_hook(self._hook)
        return self

    def __exit__(self, *a):
        self.h.remove()


@torch.no_grad()
def latent_dla(model, tok, item, layer_idxs, digit_ids, legal_ids):
    """Depth-matched probe: direct logit attribution.
    The forward pass is not perturbed; each head's contribution to the residual stream is decoded
    on its own through the final norm and lm_head, so every block is treated identically.
    """
    ids = tok(build_prompt(tok, item["q"], False), return_tensors="pt").to(model.device)
    layers = model.model.layers
    cfg = model.config
    nh = cfg.num_attention_heads
    hd = getattr(cfg, "head_dim", cfg.hidden_size // nh)

    caps = [_Capture(layers[li].self_attn) for li in layer_idxs]
    for c in caps:
        c.__enter__()
    try:
        model(**ids)
    finally:
        for c in caps:
            c.__exit__()

    norm = model.model.norm
    head = model.lm_head
    per_layer = {}
    for li, cap in zip(layer_idxs, caps):
        attn_out = cap.val[0, -1]                       # (nh*hd,)
        W = layers[li].self_attn.o_proj.weight          # (hidden, nh*hd)
        answers = []
        for h in range(nh):
            sl = torch.zeros_like(attn_out)
            sl[h * hd:(h + 1) * hd] = attn_out[h * hd:(h + 1) * hd]
            contrib = torch.nn.functional.linear(sl.unsqueeze(0), W)   # (1, hidden)
            logits = head(norm(contrib))[0]
            pick = int(torch.stack([logits[d] for d in legal_ids]).argmax())
            answers.append(str(pick))
        per_layer[li] = answers
    return per_layer


@torch.no_grad()
def latent_isolate(model, tok, item, layer_idxs, legal_ids):
    ids = tok(build_prompt(tok, item["q"], False), return_tensors="pt").to(model.device)
    cfg = model.config
    nh = cfg.num_attention_heads
    hd = getattr(cfg, "head_dim", cfg.hidden_size // nh)
    layers = model.model.layers
    per_layer = {}
    for li in layer_idxs:
        answers = []
        for h in range(nh):
            with HeadIsolate(layers[li].self_attn, nh, hd, h):
                out = model(**ids)
            lg = out.logits[0, -1]
            answers.append(str(int(torch.stack([lg[d] for d in legal_ids]).argmax())))
        per_layer[li] = answers
    return per_layer

# ---------------------------------------------------------------- main


def run(model_id, task, n_items, n_probe, out_dir, n_resp, seed=0):
    print(f"[load] {model_id}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda:0").eval()

    digit_ids = [tok.encode(d, add_special_tokens=False)[-1] for d in DIGITS]
    nl = model.config.num_hidden_layers
    nh = model.config.num_attention_heads
    layer_idxs = sorted({int(round(i * (nl - 1) / (n_probe - 1))) for i in range(n_probe)})
    rng = random.Random(seed)
    # |Y| = 10 at the latent level too: sample 10 heads without replacement (when there are >= 10)
    head_sample = sorted(rng.sample(range(nh), min(10, nh)))
    print(f"[cfg] layers={nl} probe={layer_idxs} heads={nh} head_sample={head_sample}",
          flush=True)

    items = TASKS[task](n_items)
    print(f"[data] {task}: {len(items)} items", flush=True)

    recs, t0 = [], time.time()
    for i, it in enumerate(items):
        legal_ids = [digit_ids[int(x)] for x in it["legal"]]
        r = {"idx": i, "gold": it["gold"], "legal": it["legal"]}

        r["response"] = summarize(response_layer(model, tok, it, n_resp), it["legal"])

        dec = decoding_layer(model, tok, it)
        r["decoding"] = summarize(dec, it["legal"])
        r["decoding_stochastic"] = summarize(
            [x for x, (_, _, det) in zip(dec, DEC_CFGS) if not det], it["legal"])

        dla = latent_dla(model, tok, it, layer_idxs, digit_ids, legal_ids)
        iso = latent_isolate(model, tok, it, layer_idxs, legal_ids)
        r["latent_dla"] = {str(k): summarize([v[h] for h in head_sample], it["legal"])
                           for k, v in dla.items()}
        r["latent_isolate"] = {str(k): summarize([v[h] for h in head_sample], it["legal"])
                               for k, v in iso.items()}
        recs.append(r)
        el = time.time() - t0
        def _f(v):
            return "n/a" if v is None else ("%.2f" % v)
        print("[%d/%d] resp=%s dec=%s eta=%.0fs" % (
            i + 1, len(items), _f(r["response"]["pair_agr"]),
            _f(r["decoding"]["pair_agr"]), el / (i + 1) * (len(items) - i - 1)),
            flush=True)

    tag = f"{model_id.split('/')[-1]}__{task}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    meta = {"model": model_id, "task": task, "dtype": "bfloat16", "batch_size": 1,
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "n_layers": nl, "n_heads": nh, "layers_probed": layer_idxs,
            "head_sample": head_sample, "n_response_samples": n_resp,
            "n_decoding_cfgs": len(DEC_CFGS),
            "decoding_cfg_names": [c[0] for c in DEC_CFGS],
            "seed": seed, "protocol": "v3-matched-n"}
    with open(Path(out_dir) / f"{tag}.json", "w") as f:
        json.dump({"meta": meta, "records": recs}, f, indent=1)
    print(f"[done] {tag}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--n-items", type=int, default=40)
    ap.add_argument("--n-resp", type=int, default=10)
    ap.add_argument("--probe-layers", type=int, default=8)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    run(a.model, a.task, a.n_items, a.probe_layers, a.out, a.n_resp)
