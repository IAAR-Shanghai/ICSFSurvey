"""Regenerates Tables A.1 and A.2 of the survey from the per-question answers in results/ and
prints the numbers that the paper quotes from this experiment.

Usage: python analysis.py results results_preliminary OUT_appendix_table.tex

All arithmetic is exact (integers and fractions) and values are rounded half up at the end.
With 40 questions per setting many means lie exactly on a rounding boundary (for example
183/200 = 0.915); floating-point summation rounds such values differently on different Python
versions, whereas exact arithmetic does not depend on the environment.

Definitions (as in Appendix A of the survey):
  a        unbiased pairwise agreement sum_v n_v(n_v-1) / [n(n-1)]; samples with no legal answer
           are left out
  chance   agreement of answers drawn uniformly from the legal set, 1/k
  single   accuracy of one sample; extraction failures count as wrong
  vote     accuracy of the majority answer among the ten samples; ties among the most frequent
           answers are split evenly, and a question with no legal sample counts as wrong
  AUROC    response-layer agreement as a predictor of a correct majority answer; ties are split
           as for vote, i.e. a question counts as a positive with weight vote and as a negative
           with weight 1 - vote (the standard weighted AUROC; the positive and negative parts of
           one question have equal scores and count 0.5); questions not covered at the response
           layer (fewer than two legal samples) are left out
  guess    accuracy of always giving the most common gold answer, whatever the question
  head     per-head constancy of a latent probe: the share of questions on which a head gives
           its own most frequent answer, averaged over the ten heads; a value near 1 means the
           reading is set by the head and not by the question
Intervals are 95% percentile intervals from 4000 bootstrap resamples of the questions.
"""
import glob
import json
import os
import random
import sys
from collections import Counter
from fractions import Fraction as Fr

RES_V3, RES_V2, OUT_TEX = sys.argv[1], sys.argv[2], sys.argv[3]
MODELS = ["Qwen2.5-1.5B-Instruct", "Qwen3-4B-Instruct-2507", "Qwen2.5-7B-Instruct",
          "Mistral-7B-Instruct-v0.3"]
SHORT = {"Qwen2.5-1.5B-Instruct": "Qwen2.5-1.5B", "Qwen3-4B-Instruct-2507": "Qwen3-4B",
         "Qwen2.5-7B-Instruct": "Qwen2.5-7B", "Mistral-7B-Instruct-v0.3": "Mistral-7B"}
TASKS = ["counting", "gsm8k", "mmlu_math"]
TNAME = {"counting": "Counting", "gsm8k": "GSM8K", "mmlu_math": "MMLU-Math"}
B = 4000
L = 2520          # lcm(1..10): for n <= 10 both n(n-1) and the number of tied modes divide it


def load(res):
    out = {}
    for f in glob.glob(os.path.join(res, "*.json")):
        d = json.load(open(f))
        out[(d["meta"]["model"].split("/")[-1], d["meta"]["task"])] = d
    return out


def pair(s):
    """Pairwise agreement as an integer numerator over L; None with fewer than two legal samples."""
    v = [x for x in s if x is not None]
    n = len(v)
    if n < 2:
        return None
    c = Counter(v)
    return sum(k * (k - 1) for k in c.values()) * (L // (n * (n - 1)))


def modes(s):
    v = [x for x in s if x is not None]
    if not v:
        return []
    c = Counter(v)
    top = max(c.values())
    return [k for k, n in c.items() if n == top]


def vote_w(s, gold):
    """Weight of a correct majority answer, as an integer over L: L for a unique correct mode,
    L/k when the gold answer is one of k tied modes, 0 otherwise."""
    m = modes(s)
    return L // len(m) if gold in m else 0


def mean_int(nums, den=L):
    nums = [x for x in nums if x is not None]
    return Fr(sum(nums), den * len(nums))


def boot_int(nums, den=L, seed=0):
    """Bootstrap over integer numerators; one seeded random stream per call."""
    rng = random.Random(seed)
    n = len(nums)
    ms = sorted(sum(nums[rng.randrange(n)] for _ in range(n)) for _ in range(B))
    return Fr(ms[int(.025 * B)], den * n), Fr(ms[int(.975 * B)], den * n)


def auroc_int(scores, w):
    """Exact weighted AUROC. scores: agreement numerators; w: weights of a correct majority answer (over L)."""
    num = den = 0
    n = len(scores)
    for i in range(n):
        wi = w[i]
        if wi == 0:
            continue
        si = scores[i]
        for j in range(n):
            ww = wi * (L - w[j])
            if ww == 0:
                continue
            sj = scores[j]
            num += ww * (2 if si > sj else (1 if si == sj else 0))
            den += 2 * ww
    return Fr(num, den) if den else None


def boot_auroc(scores, w, seed=0):
    rng = random.Random(seed)
    n = len(scores)
    out = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        a = auroc_int([scores[i] for i in idx], [w[i] for i in idx])
        if a is not None:
            out.append(a)
    out.sort()
    return out[int(.025 * len(out))], out[min(int(.975 * len(out)), len(out) - 1)]


def q(x, nd=2):
    """Round half up, exactly, to nd decimals; returns a string."""
    x = Fr(x)
    neg = x < 0
    x = abs(x)
    scaled = x * 10 ** nd
    r = (scaled.numerator * 2 + scaled.denominator) // (2 * scaled.denominator)
    s = "%d.%0*d" % (r // 10 ** nd, nd, r % 10 ** nd)
    return ("-" if neg and r != 0 else "") + s


def qs(x, nd=2):
    s = q(x, nd)
    return s if s.startswith("-") else "+" + s


D = load(RES_V3)
ST = {}
for m in MODELS:
    for t in TASKS:
        d = D[(m, t)]
        R = d["records"]
        LY = [str(x) for x in d["meta"]["layers_probed"]]
        f, l = LY[0], LY[-1]
        st = {"chance": Fr(sum(Fr(1, len(r["legal"])) for r in R), len(R))}
        ad = [pair(r["decoding"]["samples"]) for r in R]
        ar = [pair(r["response"]["samples"]) for r in R]
        dl = [a - b for a, b in zip(ad, ar) if a is not None and b is not None]
        st["a_dec"], st["a_resp"], st["delta"] = mean_int(ad), mean_int(ar), mean_int(dl)
        st["ci"] = boot_int(dl)
        st["a_dec8"] = mean_int([pair(r["decoding_stochastic"]["samples"]) for r in R])
        st["dec_vote"] = mean_int([vote_w(r["decoding"]["samples"], r["gold"]) for r in R])
        st["resp_vote"] = mean_int([vote_w(r["response"]["samples"], r["gold"]) for r in R])
        st["dec_single"] = Fr(sum(sum(1 for x in r["decoding"]["samples"] if x == r["gold"]) for r in R),
                              sum(len(r["decoding"]["samples"]) for r in R))
        st["resp_single"] = Fr(sum(sum(1 for x in r["response"]["samples"] if x == r["gold"]) for r in R),
                               sum(len(r["response"]["samples"]) for r in R))
        cov = [r for r in R if pair(r["response"]["samples"]) is not None]
        sc = [pair(r["response"]["samples"]) for r in cov]
        w = [vote_w(r["response"]["samples"], r["gold"]) for r in cov]
        st["auroc"], st["auroc_ci"] = auroc_int(sc, w), boot_auroc(sc, w)
        st["auroc_n"] = len(cov)
        # all ten samples legal and identical
        full = [r for r in R if all(x is not None for x in r["response"]["samples"])
                and len(set(r["response"]["samples"])) == 1]
        st["unan"] = len(full)
        st["unan_wrong"] = sum(1 for r in full if r["response"]["samples"][0] != r["gold"])
        # vote minus single: per-question difference (over L), with a bootstrap interval
        dvs = [vote_w(r["response"]["samples"], r["gold"])
               - sum(1 for x in r["response"]["samples"] if x == r["gold"]) * (L // len(r["response"]["samples"]))
               for r in R]
        st["vote_minus_single"] = (mean_int(dvs), ) + boot_int(dvs)
        # do the two deterministic configurations (greedy, beam search) give the same answer?
        st["det_differ"] = sum(1 for r in R if r["decoding"]["samples"][0] is not None
                               and r["decoding"]["samples"][1] is not None
                               and r["decoding"]["samples"][0] != r["decoding"]["samples"][1])
        names = d["meta"]["decoding_cfg_names"]
        subs = {"all": list(range(len(names))),
                "stoch": [i for i, n in enumerate(names) if n not in ("greedy", "beam4")],
                "t1": [i for i, n in enumerate(names) if n != "samp13"],
                "t1stoch": [i for i, n in enumerate(names) if n not in ("greedy", "beam4", "samp13")]}
        for k, idx in subs.items():
            dd = []
            for r in R:
                a = pair([r["decoding"]["samples"][i] for i in idx])
                b = pair(r["response"]["samples"])
                if a is not None and b is not None:
                    dd.append(a - b)
            st["sub_" + k] = (mean_int(dd), ) + boot_int(dd)
        for probe, tag in (("latent_dla", "dla"), ("latent_isolate", "iso")):
            for layer, pos in ((f, "first"), (l, "last")):
                a = [pair(r[probe][layer]["samples"]) for r in R]
                st["%s_%s" % (tag, pos)] = (mean_int(a), ) + boot_int([x for x in a if x is not None])
                md = [Fr(Counter(x for x in r[probe][layer]["samples"] if x is not None).most_common(1)[0][1],
                         sum(1 for x in r[probe][layer]["samples"] if x is not None)) for r in R]
                st["%s_%s_modal" % (tag, pos)] = sum(md) / len(md)
                cnt = Counter()
                for r in R:
                    for v in set(modes(r[probe][layer]["samples"])):
                        cnt[v] += 1
                st["%s_%s_s" % (tag, pos)] = Fr(cnt.most_common(1)[0][1], len(R))
            st["%s_acc_last" % tag] = mean_int([vote_w(r[probe][l]["samples"], r["gold"]) for r in R])
            st["%s_all" % tag] = [mean_int([pair(r[probe][ly]["samples"]) for r in R]) for ly in LY]
            st["%s_all_ci" % tag] = [boot_int([x for x in (pair(r[probe][ly]["samples"]) for r in R) if x is not None])
                                     for ly in LY]
            for layer, pos in ((f, "first"), (l, "last")):
                per_head = []
                for j in range(len(R[0][probe][layer]["samples"])):
                    col = [r[probe][layer]["samples"][j] for r in R]
                    per_head.append(Fr(Counter(col).most_common(1)[0][1], len(col)))
                st["%s_%s_head" % (tag, pos)] = sum(per_head) / len(per_head)
        st["gold_share"] = Fr(Counter(r["gold"] for r in R).most_common(1)[0][1], len(R))
        st["qcov_dec"] = Fr(sum(1 for r in R if sum(x is not None for x in r["decoding"]["samples"]) >= 2), len(R))
        st["qcov_resp"] = Fr(sum(1 for r in R if sum(x is not None for x in r["response"]["samples"]) >= 2), len(R))
        ST[(m, t)] = st

# ------------------------------------------------------------------ tables
def qm(x, nd=2):
    """Signed value with a math-mode minus, for the tables."""
    t = q(x, nd)
    return ("$-$" + t[1:]) if t.startswith("-") else ("+" + t)


rowsA, rowsB = [], []
for m in MODELS:
    for i, t in enumerate(TASKS):
        s = ST[(m, t)]
        star = "$^{*}$" if (s["ci"][0] > 0 or s["ci"][1] < 0) else ""
        # star: the AUROC interval excludes 0.5; dagger: the interval for the gain of the majority vote over a single sample has a lower bound above 0 at two decimals
        astar = "$^{*}$" if (s["auroc_ci"][0] > Fr(1, 2) or s["auroc_ci"][1] < Fr(1, 2)) else ""
        dvs_ = s["vote_minus_single"]
        dag = "$^{\\dagger}$" if (dvs_[1] > 0 and q(dvs_[1]) != "0.00") else ""
        rowsA.append("%s & %s & %s & %s & %s & %s & %s%s & $[%s, %s]$ & %s & %s & %s & %s \\\\" % (
            SHORT[m] if i == 0 else "", TNAME[t], q(s["chance"]), q(s["qcov_dec"]), q(s["a_dec"]), q(s["a_resp"]),
            qm(s["delta"]), star, qs(s["ci"][0]), qs(s["ci"][1]),
            q(s["dec_vote"]), q(s["resp_single"]), q(s["resp_vote"]) + dag, q(s["auroc"]) + astar))
        cell = lambda k: "%s\\,[%s, %s]" % (q(s[k][0]), q(s[k][1]), q(s[k][2]))
        rowsB.append("%s & %s & %s & %s & %s & %s & %s & %s & %s & %s \\\\" % (
            SHORT[m] if i == 0 else "", TNAME[t], q(s["chance"]), q(s["gold_share"]),
            cell("dla_first"), cell("dla_last"), q(s["dla_acc_last"]),
            cell("iso_first"), cell("iso_last"), q(s["iso_acc_last"])))
    rowsA.append("\\addlinespace[3pt]")
    rowsB.append("\\addlinespace[3pt]")
rowsA.pop()
rowsB.pop()

tex = r"""\begin{table*}[t!]
\caption{Decoding- and response-layer agreement, accuracy and their relation across four models and three tasks (40 questions per setting).}
\label{tab:hourglass_full}
\centering
\begin{threeparttable}
\scriptsize\centering
\setlength{\tabcolsep}{4.5pt}\renewcommand{\arraystretch}{1.1}
\begin{tabular}{@{}llrrrrrcrrrr@{}}
\toprule
& & & & \multicolumn{4}{c}{\textbf{Agreement}} & \multicolumn{3}{c}{\textbf{Accuracy}} & \\
\cmidrule(lr){5-8}\cmidrule(lr){9-11}
\textbf{Model} & \textbf{Task} & chance & cov. & $a_{\text{dec}}$ & $a_{\text{resp}}$ & $\Delta$ & 95\% CI & dec., vote & resp., single & resp., vote & AUROC \\
\midrule
""" + "\n".join(rowsA) + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}\footnotesize
\item $a$ is the agreement of Eq.~\ref{eq:pairwise_agreement} and \textit{cov.} the decoding-layer coverage. $\Delta$ is the mean of $a_{\text{dec}} - a_{\text{resp}}$ over the questions covered at both layers; it can differ from the difference of the two columns through rounding and, where coverage is below 1, through the questions left out. \textit{vote} and \textit{single} are the accuracy of the majority answer and of one sample; AUROC is that of response-layer agreement as a predictor of a correct majority answer. $^{*}$ marks a 95\% bootstrap interval that excludes zero ($\Delta$) or $0.5$ (AUROC); $^{\dagger}$ marks a majority-vote accuracy whose gain over a single sample has an interval with a lower bound above $0.00$.
\end{tablenotes}
\end{threeparttable}
\end{table*}

\begin{table*}[t!]
\caption{Latent-layer readings of the two probes for the settings of Table~\ref{tab:hourglass_full}.}
\label{tab:hourglass_latent}
\centering
\begin{threeparttable}
\scriptsize\centering
\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.1}
\begin{tabular}{@{}llrrllrllr@{}}
\toprule
& & & & \multicolumn{3}{c}{\textbf{Direct logit attribution}} & \multicolumn{3}{c}{\textbf{Single-head isolation}} \\
\cmidrule(lr){5-7}\cmidrule(l){8-10}
\textbf{Model} & \textbf{Task} & chance & guess & $a$, first & $a$, last & acc., last & $a$, first & $a$, last & acc., last \\
\midrule
""" + "\n".join(rowsB) + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}\footnotesize
\item \textit{first} and \textit{last} are the shallowest and deepest probed block; brackets give 95\% bootstrap intervals. \textit{guess} is the accuracy of always giving the most common gold answer and \textit{acc.} that of the majority answer.
\end{tablenotes}
\end{threeparttable}
\end{table*}
"""
open(OUT_TEX, "w").write(tex)

# ------------------------------------------------------------------ numbers quoted in the text
P = print
allst = [ST[(m, t)] for m in MODELS for t in TASKS]
KEYS = [(m, t) for m in MODELS for t in TASKS]
nm = lambda k: "%s/%s" % (SHORT[k[0]], TNAME[k[1]])
rng = lambda vals, nd=2: "%s–%s" % (q(min(vals), nd), q(max(vals), nd))
half = Fr(1, 2)
P("== Numbers quoted in the paper (computed exactly from the per-question answers, rounded half up) ==")
sig = [s for s in allst if s["ci"][0] > 0]
P("T1  settings with a_resp < a_dec: %d/12; interval excludes zero: %d/12; drops in those settings: %s" % (
    sum(1 for s in allst if s["delta"] > 0), len(sig), rng([s["delta"] for s in sig])))
for t in TASKS:
    ss = [ST[(m, t)] for m in MODELS]
    P("    %-9s interval excludes zero in %d/4; range of Delta %s to %s" % (TNAME[t], sum(1 for s in ss if s["ci"][0] > 0), qs(min(s["delta"] for s in ss)), qs(max(s["delta"] for s in ss))))
for k, nm_ in (("all", "all ten"), ("stoch", "the eight stochastic"), ("t1", "the nine with T<=1.0"), ("t1stoch", "the seven stochastic with T<=1.0")):
    P("T2  decoding configurations [%s]: interval excludes zero in %d/12, Delta > 0 in %d/12" % (
        nm_, sum(1 for s in allst if s["sub_" + k][1] > 0), sum(1 for s in allst if s["sub_" + k][0] > 0)))
P("T11 drop in a_dec when the two deterministic configurations are removed: %s; questions on which greedy and beam search give different legal answers: %d/480" % (
    rng([s["a_dec"] - s["a_dec8"] for s in allst], 3), sum(s["det_differ"] for s in allst)))
g = [ST[(m, "gsm8k")] for m in MODELS]
P("T3  GSM8K accuracy, vote: decoding %s, response %s; single: decoding %s, response %s" % (
    rng([s["dec_vote"] for s in g]), rng([s["resp_vote"] for s in g]), rng([s["dec_single"] for s in g]), rng([s["resp_single"] for s in g])))
more_acc = [k for k in KEYS if ST[k]["resp_vote"] > ST[k]["dec_vote"]]
P("T15 settings in which the response-layer vote is more accurate than the decoding-layer vote: %d/12; of these, with lower response-layer agreement (Delta > 0): %d; among the eight settings with a significant drop: %d" % (
    len(more_acc), sum(1 for k in more_acc if ST[k]["delta"] > 0), sum(1 for k in more_acc if ST[k]["ci"][0] > 0)))
P("    the others: " + ", ".join("%s (dec %s, resp %s)" % (nm(k), q(ST[k]["dec_vote"]), q(ST[k]["resp_vote"])) for k in KEYS if k not in more_acc))
P("T4  AUROC range %s; above 0.5 in %d/12; bootstrap lower bound above 0.5 in %d/12" % (
    rng([s["auroc"] for s in allst]), sum(1 for s in allst if s["auroc"] > half), sum(1 for s in allst if s["auroc_ci"][0] > half)))
for t in TASKS:
    P("    %-9s AUROC %s; lower bound above 0.5 in %d/4" % (TNAME[t], rng([ST[(m, t)]["auroc"] for m in MODELS]), sum(1 for m in MODELS if ST[(m, t)]["auroc_ci"][0] > half)))
P("    marks in Table A.1: AUROC stars %d; majority-vote daggers %d (%s)" % (
    sum(1 for s in allst if s["auroc_ci"][0] > half or s["auroc_ci"][1] < half),
    sum(1 for s in allst if s["vote_minus_single"][1] > 0 and q(s["vote_minus_single"][1]) != "0.00"),
    ", ".join("%s lower bound %s" % (nm(k), qs(ST[k]["vote_minus_single"][1])) for k in KEYS if ST[k]["vote_minus_single"][1] > 0 and q(ST[k]["vote_minus_single"][1]) != "0.00")))
P("    settings whose interval includes 0.5: " + ", ".join("%s [%s, %s]" % (nm(k), q(ST[k]["auroc_ci"][0]), q(ST[k]["auroc_ci"][1])) for k in KEYS if not ST[k]["auroc_ci"][0] > half))
P("    settings with fewer than 40 questions in the AUROC: " + ", ".join("%s %d" % (nm(k), ST[k]["auroc_n"]) for k in KEYS if ST[k]["auroc_n"] < 40))
P("T5  vote minus single at the response layer, per setting, with [interval]; guess = accuracy of the constant guess")
inscope = [k for k in KEYS if ST[k]["resp_single"] > ST[k]["gold_share"]]
for k in KEYS:
    s = ST[k]; d = s["vote_minus_single"]
    P("    %-22s single %s vote %s diff %s [%s, %s] | guess %s | %s" % (
        nm(k), q(s["resp_single"]), q(s["resp_vote"]), qs(d[0]), qs(d[1]), qs(d[2]), q(s["gold_share"]),
        "single above the constant guess" if k in inscope else "single not above the constant guess"))
P("    settings with single above the constant guess: %d; vote >= single in %d (> in %d), interval excludes zero in %d, range of the difference %s to %s" % (
    len(inscope), sum(1 for k in inscope if ST[k]["vote_minus_single"][0] >= 0), sum(1 for k in inscope if ST[k]["vote_minus_single"][0] > 0),
    sum(1 for k in inscope if ST[k]["vote_minus_single"][1] > 0),
    qs(min(ST[k]["vote_minus_single"][0] for k in inscope)), qs(max(ST[k]["vote_minus_single"][0] for k in inscope))))
pos = [k for k in inscope if ST[k]["vote_minus_single"][0] > 0]
clear = [k for k in pos if ST[k]["vote_minus_single"][1] > 0 and q(ST[k]["vote_minus_single"][1]) != "0.00"]
P("    of the %d settings in which the vote is more accurate: lower bound of the interval (two decimals) above 0.00 in %d (%s), equal to 0.00 in %d" % (
    len(pos), len(clear), rng([ST[k]["vote_minus_single"][1] for k in clear]),
    sum(1 for k in pos if q(ST[k]["vote_minus_single"][1]) == "0.00")))
out = [k for k in KEYS if k not in inscope]
P("    the other %d: vote >= single in %d, range of the difference %s to %s, interval excludes zero in %d" % (
    len(out), sum(1 for k in out if ST[k]["vote_minus_single"][0] >= 0),
    qs(min(ST[k]["vote_minus_single"][0] for k in out)), qs(max(ST[k]["vote_minus_single"][0] for k in out)),
    sum(1 for k in out if ST[k]["vote_minus_single"][1] > 0 or ST[k]["vote_minus_single"][2] < 0)))
P("    all twelve: vote >= single in %d" % sum(1 for k in KEYS if ST[k]["vote_minus_single"][0] >= 0))
for t in TASKS:
    u = sum(ST[(m, t)]["unan"] for m in MODELS); w_ = sum(ST[(m, t)]["unan_wrong"] for m in MODELS)
    P("T6  %-9s questions on which all ten samples are legal and identical: %d, of which wrong: %d" % (TNAME[t], u, w_))
u = sum(s["unan"] for s in allst); w_ = sum(s["unan_wrong"] for s in allst)
P("    total %d questions, wrong %d (accuracy %s)" % (u, w_, q(Fr(u - w_, u))))
mm = [ST[(m, "mmlu_math")] for m in MODELS]
P("T16 MMLU, response layer: vote %s, single %s; constant guess %s; models whose vote is not above the constant guess: %d/4" % (
    ", ".join(q(s["resp_vote"]) for s in mm), ", ".join(q(s["resp_single"]) for s in mm), q(mm[0]["gold_share"]),
    sum(1 for s in mm if s["resp_vote"] <= s["gold_share"])))
P("T7  DLA agreement: first block %s, last block %s; all probed blocks %s; vote accuracy at the last block %s" % (
    rng([s["dla_first"][0] for s in allst]), rng([s["dla_last"][0] for s in allst]),
    rng([x for s in allst for x in s["dla_all"]]), rng([s["dla_acc_last"] for s in allst])))
P("    DLA setting-by-block cells below the chance level: %d/%d; more than 0.05 above it: %d" % (
    sum(1 for s in allst for x in s["dla_all"] if x < s["chance"]), sum(len(s["dla_all"]) for s in allst),
    sum(1 for s in allst for x in s["dla_all"] if x > s["chance"] + Fr(1, 20))))
for k_, ts in ((10, ("counting", "gsm8k")), (4, ("mmlu_math", ))):
    P("    DLA, all probed blocks, tasks with %d options: %s (chance level %s)" % (
        k_, rng([x for m in MODELS for t in ts for x in ST[(m, t)]["dla_all"]]), q(Fr(1, k_))))
P("    DLA, largest distance from the chance level: %s; setting-by-block cells with the interval wholly below chance %d/%d, wholly above %d" % (
    q(max(abs(x - s["chance"]) for s in allst for x in s["dla_all"])),
    sum(1 for s in allst for c in s["dla_all_ci"] if c[1] < s["chance"]), sum(len(s["dla_all"]) for s in allst),
    sum(1 for s in allst for c in s["dla_all_ci"] if c[0] > s["chance"])))
P("    DLA first to last block: mean %s, largest rise %s; at two decimals higher %d / equal %d / lower %d; exactly lower %d" % (
    qs(sum(s["dla_last"][0] - s["dla_first"][0] for s in allst) / 12), qs(max(s["dla_last"][0] - s["dla_first"][0] for s in allst)),
    sum(1 for s in allst if q(s["dla_last"][0]) > q(s["dla_first"][0])), sum(1 for s in allst if q(s["dla_last"][0]) == q(s["dla_first"][0])),
    sum(1 for s in allst if q(s["dla_last"][0]) < q(s["dla_first"][0])), sum(1 for s in allst if s["dla_last"][0] < s["dla_first"][0])))
P("    DLA below decoding (first / last block): %d/12, %d/12; vote accuracy at the last block not above the constant guess: %d/12" % (
    sum(1 for s in allst if s["dla_first"][0] < s["a_dec"]), sum(1 for s in allst if s["dla_last"][0] < s["a_dec"]),
    sum(1 for s in allst if s["dla_acc_last"] <= s["gold_share"])))
P("T8  isolation agreement: first block %s, last block %s; last block above decoding in %d/12; vote accuracy at the last block %s" % (
    rng([s["iso_first"][0] for s in allst]), rng([s["iso_last"][0] for s in allst]),
    sum(1 for s in allst if s["iso_last"][0] > s["a_dec"]), rng([s["iso_acc_last"] for s in allst])))
P("    settings in which isolation agreement peaks before the last block: %d/12" % sum(1 for s in allst if max(s["iso_all"]) > s["iso_all"][-1]))
for tag, nm_ in (("iso", "isolation"), ("dla", "DLA")):
    P("T9  %s per-head constancy: first block %s (>=0.90 in %d settings), last block %s (>=0.90 in %d)" % (
        nm_, rng([s[tag + "_first_head"] for s in allst]), sum(1 for s in allst if s[tag + "_first_head"] >= Fr(9, 10)),
        rng([s[tag + "_last_head"] for s in allst]), sum(1 for s in allst if s[tag + "_last_head"] >= Fr(9, 10))))
    P("    %s first block, share of questions on which one and the same answer is the most frequent or tied for it: =1.00 in %d settings, >=0.90 in %d" % (
        nm_, sum(1 for s in allst if s[tag + "_first_s"] == 1), sum(1 for s in allst if s[tag + "_first_s"] >= Fr(9, 10))))
P("    accuracy of the constant guess: " + ", ".join("%s %s" % (TNAME[t], q(ST[(MODELS[0], t)]["gold_share"])) for t in TASKS))
P("T10 coverage (questions with at least two legal samples): response minimum %s; decoding =1.00 in %d settings, minimum %s; decoding per setting: %s" % (
    q(min(s["qcov_resp"] for s in allst), 3), sum(1 for s in allst if s["qcov_dec"] == 1), q(min(s["qcov_dec"] for s in allst), 3),
    ", ".join(q(ST[k]["qcov_dec"], 3) for k in KEYS)))
avg = lambda vals: sum(vals) / len(vals)
P("T13 mean rise from first to last block: isolation, pairwise agreement %s / modal share %s; DLA, pairwise agreement %s / modal share %s" % (
    qs(avg([s["iso_last"][0] - s["iso_first"][0] for s in allst])), qs(avg([s["iso_last_modal"] - s["iso_first_modal"] for s in allst])),
    qs(avg([s["dla_last"][0] - s["dla_first"][0] for s in allst])), qs(avg([s["dla_last_modal"] - s["dla_first_modal"] for s in allst]))))

# Share of response-layer answers outside the legal set under unconstrained extraction
# (the preliminary run: same prompt, sampling and 256-token budget)
V2 = load(RES_V2)
P("T14 response-layer answers outside the legal set under unconstrained extraction:")
for t, legal in (("counting", set("0123456789")), ("gsm8k", set("0123456789")), ("mmlu_math", set("0123"))):
    sh = []
    for m in MODELS:
        xs = [x for r in V2[(m, t)]["records"] for x in r["response_samples"]]
        sh.append((Fr(sum(1 for x in xs if x is not None and str(x) not in legal), len(xs)),
                   Fr(sum(1 for x in xs if x is None), len(xs)), len(V2[(m, t)]["records"]),
                   Fr(sum(1 for x in xs if x is not None and str(int(str(x))) not in legal), len(xs))))
    P("    %-9s outside the set %s; no number extracted %s; questions per setting %s" % (TNAME[t], rng([a for a, _, _, _ in sh], 3), rng([b for _, b, _, _ in sh], 3), sorted(set(c for _, _, c, _ in sh))))
    P("    %-9s outside the set when answers are read as numbers (00 counts as 0): %s" % (TNAME[t], rng([d for _, _, _, d in sh], 3)))
