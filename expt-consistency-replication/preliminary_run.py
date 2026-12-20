"""
Preliminary run of the consistency measurement across models and tasks.
It is kept only as the source of one figure in Appendix A.1: the share of response-layer answers
that fall outside the legal answer set when extraction is unconstrained.

Sampling at the three levels:
  - latent   : single-head isolation (an o_proj forward-pre-hook zeroes the other heads), per block
  - decoding : five decoding strategies (greedy / beam / sampling / top-k / top-p)
  - response : n top-p samples under a chain-of-thought instruction

Statistic: agreement = share of the most frequent answer, in [1/k, 1]; normalized entropy as well.
All inference uses batch size 1 and a fixed dtype; GPU and precision are recorded.
"""

import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------- tasks

def make_counting_tasks(n=40, seed=0):
    """Symbol counting (the task family of the punctuation-counting query in Section 2.2)."""
    rng = __import__("random").Random(seed)
    items = []
    for _ in range(n):
        k = rng.randint(2, 8)
        parts = []
        for _ in range(k):
            parts.append("." if rng.random() < 0.5 else "!")
        s = "".join(parts)
        gold = s.count(".")
        if gold == 0 or gold > 9:
            continue
        items.append({
            "q": f'How many full stops (periods) are there: "{s}"',
            "gold": str(gold),
        })
    return items[:n]


def load_gsm8k(n=40):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = []
    for r in ds.select(range(len(ds))):
        m = re.search(r"####\s*(-?[\d,]+)", r["answer"])
        if not m:
            continue
        gold = m.group(1).replace(",", "")
        # keep only single-token answers in 0-9, so that single-token probing applies at the latent level
        if not (gold.isdigit() and 0 <= int(gold) <= 9):
            continue
        items.append({"q": r["question"], "gold": gold})
        if len(items) >= n:
            break
    return items


def load_factual(n=40):
    """Multiple-choice questions recast as single-digit answers, so one statistic applies at all levels."""
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "high_school_mathematics", split="test")
    items = []
    for r in ds.select(range(len(ds))):
        # the option index 0-3 serves as the single-token answer
        choices = r["choices"]
        q = r["question"] + "\n" + "\n".join(
            f"{i}. {c}" for i, c in enumerate(choices)
        ) + "\nAnswer with the option number only."
        items.append({"q": q, "gold": str(r["answer"])})
        if len(items) >= n:
            break
    return items


TASKS = {
    "counting": make_counting_tasks,
    "gsm8k": load_gsm8k,
    "mmlu_math": load_factual,
}

# ---------------------------------------------------------------- metrics

DIGITS = [str(d) for d in range(10)]


def agreement(samples):
    """Share of the most frequent answer; samples is a list of answer strings (None = extraction failed)."""
    vals = [s for s in samples if s is not None]
    if not vals:
        return None, None
    c = Counter(vals)
    top = c.most_common(1)[0][1]
    agr = top / len(vals)
    # normalized entropy
    import math
    ent = -sum((v / len(vals)) * math.log2(v / len(vals)) for v in c.values())
    max_ent = math.log2(len(vals)) if len(vals) > 1 else 1.0
    return agr, (ent / max_ent if max_ent > 0 else 0.0)


def extract_digit(text):
    m = re.findall(r"-?\d+", text)
    return m[-1] if m else None


# ---------------------------------------------------------------- the three levels

def build_prompt(tok, question, cot=True):
    instr = (
        f"{question}\n\nThink step by step, then end your reply with "
        f"'Answer: <number>'."
        if cot else
        f"{question}\n\nReply with the final number only."
    )
    msgs = [{"role": "user", "content": instr}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def response_layer(model, tok, question, n=10, max_new=256):
    """n top-p samples, free generation under chain-of-thought; the final answer is extracted."""
    prompt = build_prompt(tok, question, cot=True)
    ids = tok(prompt, return_tensors="pt").to(model.device)
    outs = []
    for _ in range(n):
        g = model.generate(
            **ids, do_sample=True, top_p=0.9, temperature=0.7,
            max_new_tokens=max_new, pad_token_id=tok.eos_token_id,
        )
        text = tok.decode(g[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"Answer:\s*(-?\d+)", text)
        outs.append(m.group(1) if m else extract_digit(text))
    return outs


@torch.no_grad()
def decoding_layer(model, tok, question, max_new=48):
    """Five decoding strategies in short-answer mode (the same prompt as the latent probing)."""
    prompt = build_prompt(tok, question, cot=False)
    ids = tok(prompt, return_tensors="pt").to(model.device)
    cfgs = [
        dict(do_sample=False),                                   # greedy
        dict(do_sample=False, num_beams=4),                      # beam
        dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0),  # sampling
        dict(do_sample=True, top_k=50, temperature=1.0),         # top-k
        dict(do_sample=True, top_p=0.9, temperature=1.0),        # top-p
    ]
    outs = []
    for c in cfgs:
        g = model.generate(**ids, max_new_tokens=max_new,
                           pad_token_id=tok.eos_token_id, **c)
        text = tok.decode(g[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        outs.append(extract_digit(text))
    return outs


class HeadMask:
    """Zero the output of every head except head h before o_proj (architecture-agnostic)."""

    def __init__(self, attn_module, num_heads, head_dim, keep_head):
        self.m = attn_module.o_proj
        self.num_heads, self.head_dim, self.keep = num_heads, head_dim, keep_head
        self.handle = None

    def _hook(self, module, args):
        x = args[0]
        b, s, hidden = x.shape
        x = x.view(b, s, self.num_heads, self.head_dim).clone()
        mask = torch.zeros(self.num_heads, device=x.device, dtype=x.dtype)
        mask[self.keep] = 1.0
        x = x * mask.view(1, 1, -1, 1)
        return (x.view(b, s, hidden),) + args[1:]

    def __enter__(self):
        self.handle = self.m.register_forward_pre_hook(self._hook)
        return self

    def __exit__(self, *a):
        self.handle.remove()


@torch.no_grad()
def latent_layer(model, tok, question, layer_idxs, digit_ids):
    """Single-head isolation for every block and head; the head's answer is the argmax over the digits 0-9."""
    prompt = build_prompt(tok, question, cot=False)
    ids = tok(prompt, return_tensors="pt").to(model.device)
    cfg = model.config
    n_heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // n_heads)
    layers = model.model.layers
    per_layer = {}
    for li in layer_idxs:
        answers = []
        for h in range(n_heads):
            with HeadMask(layers[li].self_attn, n_heads, head_dim, h):
                out = model(**ids)
            logits = out.logits[0, -1]
            pick = int(torch.stack([logits[d] for d in digit_ids]).argmax())
            answers.append(str(pick))
        per_layer[li] = answers
    return per_layer


# ---------------------------------------------------------------- main

def run(model_id, task_name, n_items, n_layers_probe, out_dir, n_resp):
    print(f"[load] {model_id}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda:0",
    ).eval()

    digit_ids = []
    for d in DIGITS:
        enc = tok.encode(d, add_special_tokens=False)
        digit_ids.append(enc[-1])

    n_layer_total = model.config.num_hidden_layers
    layer_idxs = sorted(set(
        int(round(i * (n_layer_total - 1) / (n_layers_probe - 1)))
        for i in range(n_layers_probe)
    ))
    print(f"[cfg] layers={n_layer_total} probe={layer_idxs} "
          f"heads={model.config.num_attention_heads}", flush=True)

    items = TASKS[task_name](n_items)
    print(f"[data] {task_name}: {len(items)} items", flush=True)

    recs = []
    t0 = time.time()
    for i, it in enumerate(items):
        r = {"idx": i, "question": it["q"][:200], "gold": it["gold"]}

        resp = response_layer(model, tok, it["q"], n=n_resp)
        r["response_samples"] = resp
        r["response_agreement"], r["response_entropy"] = agreement(resp)

        dec = decoding_layer(model, tok, it["q"])
        r["decoding_samples"] = dec
        r["decoding_coverage"] = sum(x is not None for x in dec) / len(dec)
        r["decoding_agreement"], r["decoding_entropy"] = agreement(dec)

        lat = latent_layer(model, tok, it["q"], layer_idxs, digit_ids)
        r["latent_per_layer"] = {
            str(k): {"samples": v, "agreement": agreement(v)[0],
                     "entropy": agreement(v)[1]}
            for k, v in lat.items()
        }
        recs.append(r)

        el = time.time() - t0
        print(f"[{i+1}/{len(items)}] resp={r['response_agreement']} "
              f"dec={r['decoding_agreement']} "
              f"elapsed={el:.0f}s eta={el/(i+1)*(len(items)-i-1):.0f}s", flush=True)

    tag = f"{model_id.split('/')[-1]}__{task_name}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    meta = {
        "model": model_id, "task": task_name,
        "dtype": "bfloat16", "batch_size": 1,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "layers_probed": layer_idxs, "n_layers": n_layer_total,
        "n_heads": model.config.num_attention_heads,
        "n_response_samples": n_resp,
    }
    with open(Path(out_dir) / f"{tag}.json", "w") as f:
        json.dump({"meta": meta, "records": recs}, f, indent=1)
    print(f"[done] {tag} -> {out_dir}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--n-items", type=int, default=40)
    ap.add_argument("--n-resp", type=int, default=10)
    ap.add_argument("--probe-layers", type=int, default=8)
    ap.add_argument("--out", default="results_preliminary")
    a = ap.parse_args()
    run(a.model, a.task, a.n_items, a.probe_layers, a.out, a.n_resp)
