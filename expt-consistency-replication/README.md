# Replication of the Consistency Profile

Code, per-question answers and analysis scripts for the replication reported in Section 2.2 ("The Hourglass Profile of Internal Consistency") and Appendix A of the survey.

## What is measured

For every question, answers are collected at three levels of one model:

- **response**: ten samples (top-p 0.9, temperature 0.7) under a chain-of-thought instruction, up to 256 new tokens;
- **decoding**: one answer under each of ten decoding configurations (greedy, beam search, sampling at three temperatures, two top-k and three top-p settings) under a direct-answer instruction, up to 48 new tokens;
- **latent**: the answer read from each of ten attention heads at eight blocks, by two probes: single-head isolation and direct logit attribution.

Generation parameters that a configuration does not set keep each model's own defaults (for the Qwen models a top-k of 20 and a top-p of 0.8, and for the two Qwen2.5 models a repetition penalty of 1.05 to 1.1).

Consistency at a level is the pairwise agreement $a = \sum_v n_v(n_v-1) / [n(n-1)]$ among the ten answers, i.e. the probability that two of them agree. Twelve settings are covered: four models (Qwen2.5-1.5B-Instruct, Qwen3-4B-Instruct-2507, Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3) on three tasks (symbol counting, GSM8K, the high-school mathematics subset of MMLU), with 40 questions per setting. All answers are single digits, and extraction is constrained to each question's legal answer set.

## Files

| Path | Content |
| --- | --- |
| `replication.py` | Runs one (model, task) setting and writes `results/<model>__<task>.json`. |
| `results/` | The per-question answers extracted at every level, one file per setting. |
| `analysis.py` | Regenerates Tables A.1 and A.2 (`appendix_table.tex`) and prints the numbers that the paper quotes from this experiment (`numbers.txt`). Exact rational arithmetic, rounded half up; no dependencies. |
| `make_figure.py` | Draws the hourglass figure of Section 2.2 (`consistency_profile.pdf`) from `results/`. |
| `preliminary_run.py`, `results_preliminary/` | An earlier run with unconstrained answer extraction and five decoding strategies. Used only for one statement in Appendix A.1: the share of response-layer answers outside the legal answer set. |

Each result file has the form `{"meta": {...}, "records": [...]}`. A record holds the gold answer, the legal answer set, and for each level the list of ten extracted answers (`null` when no legal answer could be extracted) together with the agreement computed from it. The raw model replies were not stored.

## Reproducing the tables and the figure

```bash
python analysis.py results results_preliminary appendix_table.tex > numbers.txt
python make_figure.py results .        # needs matplotlib and numpy
```

## Rerunning a setting

```bash
python replication.py --model Qwen/Qwen2.5-7B-Instruct --task gsm8k --out results
```

This needs `torch`, `transformers` and `datasets`, and one GPU. The runs reported in the paper used bfloat16, batch size 1, PyTorch 2.13 and Transformers 5.14 on an NVIDIA RTX PRO 6000; each result file records its own configuration under `meta`. Sampling is not seeded, so a rerun reproduces the statistics, not the individual answers.

## Limitations

The limitations of this experiment are listed in Appendix A.3 of the survey. In particular, the response level is sampled under a chain-of-thought instruction and the decoding level under a direct-answer instruction, and a response that is cut off or ends in an out-of-range answer contributes a number from its reasoning text.
