# Is a second batch better spent on training? And how large should the boost be?

[Raw results](noise.jsonl) · [Runner](noise.py) · [Analysis](analyze_noise.py) · [Earlier CPU study](README.md)

The [first noise study](README.md#noise-and-persistence-results) had no pooled Adam control and used one learning rate tuned without added noise. These 4,980 CPU runs add both, and vary the trust settings under noise.

Every method and learning rate runs on six seeds. Seeds 620–622 select the rate with the highest mean reward per method and condition. **All numbers below come from seeds 610–612**, with the paired difference per seed in brackets. Differences are percentage points of mean reward over 12 checkpoints. Three seeds are exploratory, and no correction is made for the number of comparisons.

## Findings

**Train on the second batch.** With a fixed target, using both batches to train Adam beat using the second one to score directions by 6.99, 8.35 and 10.87 points at 0×, 1× and 4× added noise. It won on every seed. With a target that changes every 64 steps the gaps were 2.35, 2.48 and 1.48.

**The right boost depends on the noise.** On the 16-action linear policy with a fixed target, tuned rates and one batch:

| Added noise | Adam | 1.25× − Adam | 2× − Adam | 4× − Adam | 4× − its length control |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0× | 71.31% | −0.06 [−0.01, −0.57, +0.41] | +0.30 [+0.42, +0.36, +0.12] | +0.33 [+0.57, +0.68, −0.26] | −0.93 [−0.92, −0.38, −1.51] |
| 1× | 62.59% | +0.72 [+0.64, +0.89, +0.62] | +2.01 [+1.83, +2.23, +1.97] | +1.94 [+2.11, +2.64, +1.06] | +0.79 [+1.00, +0.93, +0.45] |
| 4× | 31.27% | +1.01 [+0.79, +0.96, +1.29] | +2.82 [+2.35, +2.53, +3.59] | +3.76 [+3.38, +3.09, +4.81] | +2.59 [+2.72, +1.71, +3.35] |

The same comparison when every method trains on both batches:

| Added noise | Pooled Adam | 1.25× − pooled | 2× − pooled | 4× − pooled | 4× − its length control |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0× | 78.08% | +0.31 [+0.45, +0.25, +0.23] | +0.44 [+0.39, +0.30, +0.62] | −0.10 [+0.32, −0.05, −0.57] | −0.44 [+0.15, −0.58, −0.89] |
| 1× | 71.74% | +0.04 [+0.19, −0.08, +0.01] | +0.27 [+0.17, +0.16, +0.48] | +1.21 [+1.44, +0.95, +1.22] | −0.14 [−0.12, −0.32, +0.01] |
| 4× | 42.96% | +0.60 [+0.55, +0.54, +0.70] | +2.05 [+2.09, +1.89, +2.19] | +2.95 [+2.79, +2.55, +3.52] | +1.96 [+2.07, +1.67, +2.15] |

At 4× noise the larger boost beats both tuned Adam and a step of the same length in Adam's direction, so the direction itself helps. Without added noise it loses to its length control.

**This did not carry over to a neural policy.** On the 524,288-weight policy at 10× added noise, which gives the noise matrix about the same spectral norm relative to the gradient, the 4× boost lost to Adam and to its length control on every seed:

| Samples per update | Adam | 1.25× − Adam | 4× − Adam | 4× − its length control |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 22.28% | −0.10 [−0.15, +0.98, −1.12] | −2.48 [−0.66, −2.49, −4.28] | −2.20 [−0.62, −5.12, −0.87] |
| 512 | 23.27% | −0.42 [+0.06, −0.32, −1.00] | −2.49 [−1.00, −3.40, −3.07] | −3.99 [−3.88, −4.74, −3.35] |

**The gain is largest when the target is simple.** We redrew the linear teacher at four ranks and tuned each method again at 4× noise ([600 runs](rank.jsonl)). The rule always boosts eight directions, and 16 is full rank.

| Teacher rank | Adam | 4× − Adam | 4× − its length control |
| ---: | ---: | ---: | ---: |
| 2 | 42.87% | +7.36 [+8.23, +5.90, +7.93] | +6.45 [+6.93, +4.69, +7.73] |
| 4 | 38.82% | +4.08 [+4.63, +3.81, +3.80] | +3.53 [+3.86, +3.21, +3.51] |
| 8 | 34.00% | +3.65 [+3.67, +3.40, +3.87] | +2.17 [+1.97, +1.88, +2.66] |
| 16 | 29.75% | +3.08 [+3.15, +2.54, +3.53] | +1.60 [+1.77, +1.28, +1.75] |

A matching rank is not required, but the gain falls as the signal spreads over more directions. The neural policies may sit further along that trend. We did not measure the rank of their signal.

**Window, SVD timing and the current batch mattered little.** One change at a time from the 1.25× rule with a 128-step window and an SVD every step, on the linear policy with one batch:

| Change | 0× noise | 4× noise |
| --- | ---: | ---: |
| Window 12 | −0.07 [+0.11, −0.02, −0.30] | +0.09 [+0.10, −0.04, +0.21] |
| Window 48 | −0.03 [−0.02, +0.07, −0.15] | +0.15 [+0.10, +0.26, +0.07] |
| Window 256 | +0.08 [+0.10, +0.07, +0.06] | −0.04 [−0.01, −0.04, −0.08] |
| Window 384 (all history) | +0.07 [+0.10, +0.05, +0.06] | −0.05 [−0.01, −0.05, −0.09] |
| Include the current batch | +0.03 [+0.07, +0.03, −0.00] | −0.03 [−0.03, +0.07, −0.14] |
| SVD every 32 steps | −0.28 [−0.16, −0.23, −0.44] | −0.25 [−0.17, −0.22, −0.36] |
| SVD every 32 steps and reset history | −0.18 [−0.14, −0.16, −0.26] | −0.25 [−0.22, −0.21, −0.31] |

Refreshing the SVD every step gained about 0.3 points on every seed, with and without noise. Windows beyond 128 changed reward by less than 0.1 points.

## Method notes

- **Pooled** arms average two independent batches of 256 before the optimizer. Each batch receives its own noise draw. A pooled boost scores directions using past pooled gradients only.
- **Rates.** Linear grids cover 0.003–0.3 for the first comparison, 0.01–0.1 for the settings table and seven rates from 0.003 to 0.1 for the boost tables. Neural rates are 0.01, 0.03, 0.06 and 0.1. No rate selected in the boost tables lies at the edge of its grid.
- **Reproducibility.** Runs used an Apple M5 and cluster CPUs. 71 of 72 repeated runs from the first study match their recorded checkpoints to within 4e-7. Rounding can flip a sampled action: repeats across machines shift mean reward by at most 0.04 points at rates up to 0.03, and by up to 0.46 at 0.1.

## Reproduce

```sh
python cpu/analyze_noise.py
python cpu/check_analysis.py
for grid in linear settings 4096 boost boost4096 rank; do
  python cpu/noise.py "$grid"
done > rerun-noise.jsonl  # Rows with study "rank" belong in rank.jsonl.
```

`--part` and `--parts` split a grid across workers. The linear grids take minutes on one machine. The neural grids take about an hour of CPU time per 50 runs.
