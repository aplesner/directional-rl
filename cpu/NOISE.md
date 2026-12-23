# Is a second batch better spent on training? And how large should the boost be?

[Raw results](noise.jsonl) · [Runner](noise.py) · [Analysis](analyze_noise.py) · [Earlier CPU study](README.md) · [Paired CPU controls](CONTROLS.md)

This audit uses the original 4,380 [noise records](noise.jsonl) and 600 [rank records](rank.jsonl). The first 144-run [CPU study](README.md#noise-and-persistence-results) already compared pooling and scoring on the neural tasks. Its linear noise experiment lacked a pooling arm. The later grids here contain that arm, including the three original seeds at the original rate.

Each method and rate runs on six seeds. Seeds 620–622 select the rate with the highest mean reward for each method and condition. For evaluation we reuse seeds 610–612 from the earlier study. These are exploratory comparisons. Seeing these seeds in the earlier work limits their value as a fresh test. The tables report the mean over 12 checkpoints, with differences in percentage points and paired differences by seed in brackets. No adjustment was made for multiple comparisons.

## Pooling versus independent scoring

Both methods sample 512 actions per update. Pooled Adam trains on the average of both batch gradients. The independent method (`shadow`) trains on the first batch and estimates trust from the second stream's history, with a 1.25× cap. The table shows **pooled Adam minus independent scoring** on the 16-action linear task. At the original 0.03 rate, pooling won all 18 comparisons across three seeds, three noise levels and two teacher schedules.

| Target | Noise | Both at 0.03 (linear grid) | Tuned on linear grid | Tuned on boost grid |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 0× | +4.50 | +5.93 | +6.99 |
| Fixed | 1× | +6.73 | +6.73 | +8.35 |
| Fixed | 4× | +11.47 | +11.47 | +10.87 |
| Changes every 64 steps | 0× | +2.35 | +2.35 | — |
| Changes every 64 steps | 1× | +2.48 | +2.48 | — |
| Changes every 64 steps | 4× | +1.48 | +1.48 | — |

The earlier headline numbers for the fixed teacher used the finer `boost` grid. Only `linear` included changing teachers. Its five rates were 0.003, 0.01, 0.03, 0.1 and 0.3. The finer grid had seven rates from 0.003 through 0.1. The two grids overlap and reuse the same seeds.

The result combines the benefit of training on more examples with averaging two independent draws of injected noise. Noise is added **before** averaging, scaled to each minibatch gradient's norm. The labels 1× and 4× therefore describe the added noise per batch. They do not fix the signal-to-noise ratio of the actual optimizer input. See [Paired CPU controls](CONTROLS.md) for the follow-up.

## How boost size interacts with noise

The following two tables use the `boost` grid with a fixed teacher. The first uses one training batch of 256 actions. A 4× cap means each selected component is multiplied by up to four, depending on trust.

| Added noise | Adam | 1.25× − Adam | 2× − Adam | 4× − Adam | 4× − its length control |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0× | 71.31% | −0.06 [−0.01, −0.57, +0.41] | +0.30 [+0.42, +0.36, +0.12] | +0.33 [+0.57, +0.68, −0.26] | −0.93 [−0.92, −0.38, −1.51] |
| 1× | 62.59% | +0.72 [+0.64, +0.89, +0.62] | +2.01 [+1.83, +2.23, +1.97] | +1.94 [+2.11, +2.64, +1.06] | +0.79 [+1.00, +0.93, +0.45] |
| 4× | 31.27% | +1.01 [+0.79, +0.96, +1.29] | +2.82 [+2.35, +2.53, +3.59] | +3.76 [+3.38, +3.09, +4.81] | +2.59 [+2.72, +1.71, +3.35] |

The next comparison uses both training batches, for 512 actions per update.

| Added noise | Pooled Adam | 1.25× − pooled | 2× − pooled | 4× − pooled | 4× − its length control |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0× | 78.08% | +0.31 [+0.45, +0.25, +0.23] | +0.44 [+0.39, +0.30, +0.62] | −0.10 [+0.32, −0.05, −0.57] | −0.44 [+0.15, −0.58, −0.89] |
| 1× | 71.74% | +0.04 [+0.19, −0.08, +0.01] | +0.27 [+0.17, +0.16, +0.48] | +1.21 [+1.44, +0.95, +1.22] | −0.14 [−0.12, −0.32, +0.01] |
| 4× | 42.96% | +0.60 [+0.55, +0.54, +0.70] | +2.05 [+2.09, +1.89, +2.19] | +2.95 [+2.79, +2.55, +3.52] | +1.96 [+2.07, +1.67, +2.15] |

The length control computes the proposed boost **on its own trajectory** and rescales the Adam update to that length. As the two policies diverge, their actual step lengths can differ. The high-noise results favor the directional rule over this specific length rule. They do not establish an effect at exactly identical realized step lengths.

### Same-rate check

We compared the 4× boost and its length control **at each common learning rate**, across the three evaluation seeds. Each cell gives the range of the rate-specific mean differences in points and the number of positive seed-rate pairs. Repeated rates on the same seed do not give independent replications.

| Task | Noise | One batch | Two pooled batches |
| --- | ---: | ---: | ---: |
| Linear | 0× | −0.93 to +0.96 (7/21) | −0.81 to +0.43 (5/21) |
| Linear | 1× | +0.57 to +2.00 (21/21) | −0.14 to +1.33 (17/21) |
| Linear | 4× | +1.68 to +2.64 (21/21) | +1.83 to +2.63 (21/21) |
| Neural | 10× | −3.12 to +0.16 (3/12) | −4.42 to −0.48 (1/12) |

At 4× added noise on the linear task, the gain over the length control persisted at all seven rates. Both single-batch methods selected 0.01, and both pooled methods selected 0.017. The script also prints paired differences for the 1.25× cap and, where available, the 2× cap.

## Neural comparison

On the 524,288-weight policy at 10× added noise, the tuned 4× boost lost to tuned Adam and to its tuned length control on every evaluation seed. We did not record spectral norms. The 10× neural and 4× linear conditions differ in noise level, architecture, task and action count, so this comparison cannot isolate a scaling effect.

| Samples per update | Adam | 1.25× − Adam | 4× − Adam | 4× − its length control |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 22.28% | −0.10 [−0.15, +0.98, −1.12] | −2.48 [−0.66, −2.49, −4.28] | −2.20 [−0.62, −5.12, −0.87] |
| 512 | 23.27% | −0.42 [+0.06, −0.32, −1.00] | −2.49 [−1.00, −3.40, −3.07] | −3.99 [−3.88, −4.74, −3.35] |

## Teacher rank

We redrew the linear teacher at four ranks and tuned each method again at 4× noise ([600 runs](rank.jsonl)). The rule selects eight directions. A rank of 16 is full rank for the teacher matrix. Even the rank-eight row uses a different teacher draw from the boost grid.

| Teacher rank | Adam | 4× − Adam | 4× − its length control |
| ---: | ---: | ---: | ---: |
| 2 | 42.87% | +7.36 [+8.23, +5.90, +7.93] | +6.45 [+6.93, +4.69, +7.73] |
| 4 | 38.82% | +4.08 [+4.63, +3.81, +3.80] | +3.53 [+3.86, +3.21, +3.51] |
| 8 | 34.00% | +3.65 [+3.67, +3.40, +3.87] | +2.17 [+1.97, +1.88, +2.66] |
| 16 | 29.75% | +3.08 [+3.15, +2.54, +3.53] | +1.60 [+1.77, +1.28, +1.75] |

The observed gain declined with teacher rank. Changing the teacher can also change the number and frequency of winning actions and the difficulty of the task. We did not measure gradient signal rank or isolate its effect.

## Trust settings

Each row compares a variant against the 1.25× rule with a lagged 128-step window and an SVD every step on the linear policy with one batch. The last row changes both refresh frequency and history retention. All displayed variants and the baseline selected 0.03 on their respective grids.

| Change | 0× noise | 4× noise |
| --- | ---: | ---: |
| Window 12 | −0.07 [+0.11, −0.02, −0.30] | +0.09 [+0.10, −0.04, +0.21] |
| Window 48 | −0.03 [−0.02, +0.07, −0.15] | +0.15 [+0.10, +0.26, +0.07] |
| Window 256 | +0.08 [+0.10, +0.07, +0.06] | −0.04 [−0.01, −0.04, −0.08] |
| Window 384 (all history) | +0.07 [+0.10, +0.05, +0.06] | −0.05 [−0.01, −0.05, −0.09] |
| Include the current batch | +0.03 [+0.07, +0.03, −0.00] | −0.03 [−0.03, +0.07, −0.14] |
| SVD every 32 steps | −0.28 [−0.16, −0.23, −0.44] | −0.25 [−0.17, −0.22, −0.36] |
| SVD every 32 steps and reset history | −0.18 [−0.14, −0.16, −0.26] | −0.25 [−0.22, −0.21, −0.31] |

With rolling history, refreshing every step gained 0.28 and 0.25 points on average over refreshing every 32 steps. At a fixed 32-step refresh, retaining history instead of resetting changed reward by −0.10 points without added noise and less than 0.01 at 4×. Windows beyond 128 changed mean reward by less than 0.1 points. Including the current batch can [inflate apparent predictiveness](../rolling/PROBES.md) even when reward changes little.

## Method notes

- **Pooled** arms average two independent batches of 256 before the optimizer. Each batch receives its own noise draw. A pooled boost scores directions using past pooled gradients only.
- **Rates.** The settings grid uses 0.01, 0.03 and 0.1. The neural boost grid uses 0.01, 0.03, 0.06 and 0.1. No method in either boost table selected an endpoint. The separate `4096` grid also compares pooled and independent scoring at 0.003, 0.01 and 0.03.
- **Reproducibility.** Across different CPU environments, 70 of 72 original-study repeats match every checkpoint within 4×10⁻⁷ in reward, and 71 within 10⁻⁶. Across overlapping boost and baseline grids the largest absolute differences in mean reward were 0.0388 points at rates through 0.03 and 0.4624 points at 0.1. These are observations about the saved files. The validator checks grid completeness, run metadata, reward bounds and shared prefixes within grids without requiring the same cross-machine discrepancies in a rerun.

## Reproduce

```sh
python cpu/analyze_noise.py
python cpu/check_analysis.py
for grid in linear settings 4096 boost boost4096; do
  python cpu/noise.py "$grid"
done > rerun-noise.jsonl
python cpu/noise.py rank > rerun-rank.jsonl
python cpu/analyze_noise.py --noise rerun-noise.jsonl --rank rerun-rank.jsonl
```

`--part` and `--parts` split a grid across workers. The linear grids take minutes on one machine. The neural grids take about an hour of CPU time per 50 runs.
