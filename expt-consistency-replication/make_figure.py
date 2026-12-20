"""
The hourglass figure of Section 2.2: the consistency profile under the two latent probes,
drawn as mirrored bands.
The statistic is the unbiased pairwise agreement a; the half-width of a band is (1-a)/2, mirrored
about the centre line, so a narrower band means higher agreement. Orange: single-head isolation;
blue: direct logit attribution (DLA).
Dashed lines mark the chance level: the agreement 1/k of answers drawn uniformly from the k legal
options (0.10 for ten digits, 0.25 for the four MMLU options), converted to a band half-width.
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES, OUT = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.6,
                     "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42})
INK, MUTED, HAIR = "#2b2b2b", "#9a9a9a", "#dcdcdc"
ISO_C, DLA_C = "#c1683a", "#3d6289"
CHANCE_C = "#6f6f6f"

TASKS = [("counting", "Symbolic\ncounting"), ("gsm8k", "GSM8K"), ("mmlu_math", "MMLU-Math")]
MODELS = [("Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B"),
          ("Qwen3-4B-Instruct-2507", "Qwen3-4B"),
          ("Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
          ("Mistral-7B-Instruct-v0.3", "Mistral-7B")]

D = {}
for f in glob.glob(os.path.join(RES, "*.json")):
    d = json.load(open(f))
    D[(d["meta"]["model"].split("/")[-1], d["meta"]["task"])] = d


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def profile(d, probe):
    recs, nl = d["records"], d["meta"]["n_layers"]
    pr = [str(x) for x in d["meta"]["layers_probed"]]
    xs = [int(p) / (nl - 1) for p in pr]
    ys = [mean([r[probe][p]["pair_agr"] for r in recs]) for p in pr]
    xs += [1.30, 1.62]
    ys += [mean([r["decoding"]["pair_agr"] for r in recs]),
           mean([r["response"]["pair_agr"] for r in recs])]
    return np.array(xs), np.array(ys)


def smooth(x, y, n=320):
    xi = np.linspace(x.min(), x.max(), n)
    yi = np.interp(xi, x, y)
    k = np.hanning(9); k /= k.sum()
    return xi, np.convolve(np.pad(yi, 4, mode="edge"), k, mode="valid")


fig, axes = plt.subplots(3, 4, figsize=(7.1, 3.55), sharex=True, sharey=True)
fig.subplots_adjust(left=0.115, right=0.995, top=0.855, bottom=0.135,
                    wspace=0.12, hspace=0.20)

for i, (tk, tlab) in enumerate(TASKS):
    for j, (mk, mlab) in enumerate(MODELS):
        ax = axes[i][j]
        d = D.get((mk, tk))
        if not d:
            ax.axis("off"); continue
        for probe, c in [("latent_isolate", ISO_C), ("latent_dla", DLA_C)]:
            x, y = profile(d, probe)
            xi, yi = smooth(x, y)
            half = (1.0 - yi) / 2.0
            ax.fill_between(xi, -half, half, color=c, alpha=0.17, lw=0)
            ax.plot(xi, half, color=c, lw=0.9, solid_capstyle="round")
            ax.plot(xi, -half, color=c, lw=0.9, solid_capstyle="round")
        # chance level: half-width (1 - 1/k)/2, one dashed line above and one below
        ch = mean([1.0 / len(r["legal"]) for r in d["records"]])
        for sgn in (1, -1):
            ax.axhline(sgn * (1.0 - ch) / 2.0, color=CHANCE_C, lw=0.7,
                       ls=(0, (3.2, 2.2)), zorder=1)
        ax.axhline(0, color=HAIR, lw=0.45, zorder=0)
        for xv in (1.16, 1.46):
            ax.axvline(xv, color=HAIR, lw=0.5, zorder=0)
        ax.set_xlim(-0.04, 1.74)
        ax.set_ylim(-0.50, 0.50)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color(MUTED); ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=MUTED, length=2, width=0.5, pad=1.5)
        if i == 0:
            ax.set_title(mlab, fontsize=7.0, color=INK, pad=4)
        if j == 0:
            ax.set_ylabel(tlab, fontsize=6.6, color=INK, labelpad=4)
            ax.set_yticks([-0.4, 0, 0.4])
            ax.set_yticklabels(["0.2", "1.0", "0.2"], fontsize=5.8)
        if i == 2:
            ax.set_xticks([0, 0.5, 1.0, 1.30, 1.62])
            ax.set_xticklabels(["first", "mid", "last", "dec.", "resp."], fontsize=5.8)

h = [plt.Line2D([], [], color=DLA_C, lw=1.7, label="direct logit attribution"),
     plt.Line2D([], [], color=ISO_C, lw=1.7,
                label="single-head isolation"),
     plt.Line2D([], [], color=CHANCE_C, lw=0.9, ls=(0, (3.2, 2.2)), label="chance level")]
fig.legend(handles=h, fontsize=6.4, frameon=False, ncol=3, loc="upper center",
           bbox_to_anchor=(0.56, 1.015), handlelength=1.8, columnspacing=2.2)
fig.supylabel("agreement $a$", fontsize=7.2, color=INK, x=0.012)

fig.savefig(os.path.join(OUT, "consistency_profile.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "consistency_profile.png"), dpi=280, bbox_inches="tight")
print("saved")
