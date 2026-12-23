# Does a second batch help by averaging noise?

[All 198 CPU runs](controls.jsonl) · [Experiment](controls.py) · [Analysis](analyze_controls.py) · [Prior noise grids](NOISE.md) · [Download the report](https://raw.githubusercontent.com/aplesner/directional-rl/main/directional-rl-report.html)

**Pooling won the original comparison on every paired seed. The size of that win depended strongly on how the noise was generated.** At the highest noise level and a fixed target, the gap fell from 11.47 to 0.92 percentage points when we shared the noise draw. A separate experiment found that simple weights based on the order of the singular values also captured the directional benefit under heavy Gaussian noise.

## 1. Reproduce the original comparison

Every run spends 196,608 actions, in two batches of 256 for each of 384 updates. Pooled Adam trains on the average of both gradients. Split scoring trains on the first batch and uses the history of the second to score eight directions from the first stream's past momentum, with a 1.25× cap. Both branches share the same task and initial policy. Random streams for contexts and sampling are paired across methods. Once policies diverge, sampled actions can differ.

We held the learning rate at 0.03 for every run. The [earlier tuned estimates](NOISE.md#pooling-versus-independent-scoring) used different grids for fixed and changing targets. The table here directly repeats the original fixed-rate setting on the same seeds. All 36 overlapping runs reproduced **every checkpoint** in the archived linear grid. This checks reproducibility on known seeds, without adding independent evidence.

Each evaluation measures the probability of choosing the correct action on 4,096 fixed validation contexts. The main score averages 12 evaluations at 32-step intervals. Differences are percentage points computed before rounding. Brackets list seeds 610, 611 and 612 in order.

| Target | Noise | Pooled Adam | Split scoring | Pooled − split | Final gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 0× | 75.02% | 70.51% | +4.50 [+4.45, +4.68, +4.38] | +2.59 |
| Fixed | 1× | 70.12% | 63.39% | +6.73 [+6.97, +6.99, +6.22] | +4.88 |
| Fixed | 4× | 42.95% | 31.49% | +11.47 [+12.02, +10.89, +11.50] | +12.52 |
| Changes every 64 steps | 0× | 18.68% | 16.33% | +2.35 [+1.96, +2.34, +2.76] | +1.64 |
| Changes every 64 steps | 1× | 16.64% | 14.17% | +2.48 [+2.41, +2.20, +2.82] | +1.36 |
| Changes every 64 steps | 4× | 10.79% | 9.31% | +1.48 [+1.47, +1.61, +1.35] | +1.62 |

The first switch follows the evaluation at step 64. Dropping the first two checkpoints reduces the changing-target gaps to +0.89, +0.91 and +0.71. The optimizer keeps its moments and gradient history across switches. The 18 comparisons reuse three seeds.

## 2. Change only the dependence between the noise draws

The original experiment adds Gaussian noise **to each gradient** before pooling. At level σ, a batch gradient with Frobenius norm a receives a noise matrix with expected squared norm σ²a². For two gradients of norms a and b, the conditional expected squared norm of the noise in their average is

- σ²(a² + b²)/4 with independent standard Gaussian draws,
- σ²(a + b)²/4 with the same standard Gaussian draw for both batches.

Each batch still scales the draw with its own norm. Sharing the draw preserves both marginal noise laws conditional on the raw gradients. It leaves the contexts and action draws independent between batches. With equal norms it doubles the noise power in the average. It also correlates training and scoring noise for the split policy. The end-to-end difference includes these changes and their effects on later policies.

| Feedback | Fixed pooled | Fixed split | Gap | Changing pooled | Changing split | Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared 1× | 66.40% | 63.36% | +3.04 | 15.34% | 13.99% | +1.35 |
| Shared 4× | 32.31% | 31.39% | +0.92 | 9.46% | 9.37% | +0.09 |
| Sparse successes | 38.27% | 28.67% | +9.60 | 10.43% | 9.43% | +1.00 |

At fixed 4×, sharing noise reduced pooled reward by 10.65 points and split reward by only 0.09. On the changing task the shared 4× gaps were −0.03, +0.24 and +0.05. These are sensitivities to one synthetic noise model.

**Sparse feedback** tests a different source of variance. Independently retain each correct training reward with probability 1/16 and weight retained successes by 16. This preserves expected reward conditional on the sampled action. The chance baseline stays at 1/16. Training uses no Gaussian noise here and evaluation always uses the true teacher. The variance and covariance of this estimator can differ from the Gaussian conditions.

## 3. Does history identify better directions?

The prior length control matched the proposed norm on its own evolving trajectory. Different trajectories and selected learning rates can produce different actual step lengths. Here we train on **both** batches in each arm, hold the rate fixed and separate the direction from two other choices.

1. Record the sequence of 384 pooled Adam step lengths for each seed and condition.
2. After 32 identical updates, apply the 4× rolling trust rule to pooled gradients, rescale its step to the recorded Adam length and record its angle to the local unmodified Adam step. Trust uses at most 128 past gradients projected onto the top eight rank-one modes of the previous first moment. Each coefficient gets a multiplier of one plus three times the positive mean projection divided by the RMS projection.
3. On separate trajectories, use the same recorded lengths and angles. Change just the direction of the turn. **Uniform** uses the projection of the Adam step onto all eight modes with equal weights. **Rank** weights those projections by 8/8, 7/8, …, 1/8 in descending singular-value order. Each policy computes the modes from its own prior momentum.

Specifically, let u be the unit vector along the current Adam step and v the unit component of the candidate direction perpendicular to u. Apply a step of length L along cos(θ)u + sin(θ)v. Matrix angles use the Frobenius inner product. The largest relative step-length error was below 7 × 10⁻⁹ and the largest angle error below 5 × 10⁻⁹ radians in the proposed float32 updates. The controls borrow scalar schedules from the paired reference runs. This is an offline diagnostic.

| Target | Noise | Trust − pooled Adam | Trust − uniform | Trust − rank |
| --- | --- | ---: | ---: | ---: |
| Fixed | None added | +0.08 | +0.40 | −0.03 |
| Fixed | Independent 1× | +0.23 | +0.24 | +0.21 |
| Fixed | Independent 4× | +1.71 | +0.34 | −0.17 |
| Fixed | Shared 1× | +0.83 | +0.30 | +0.27 |
| Fixed | Shared 4× | +1.92 | +0.37 | −0.36 |
| Fixed | Sparse successes | −0.17 | −0.28 | −0.11 |
| Changing | None added | −0.58 | −0.14 | −0.12 |
| Changing | Independent 1× | −0.47 | −0.25 | −0.13 |
| Changing | Independent 4× | +0.16 | +0.06 | −0.05 |
| Changing | Shared 1× | −0.16 | +0.08 | +0.11 |
| Changing | Shared 4× | +0.16 | +0.02 | −0.04 |
| Changing | Sparse successes | −0.18 | −0.17 | −0.20 |

At fixed 4× independent noise, the gain over Adam was positive for each seed (+1.73, +1.45, +1.95). Rank weighting scored slightly higher than trust on each seed (trust minus rank −0.05, −0.33, −0.13). Their order reversed at 1×. On the changing 4× independent task the advantage over pooled Adam was only +0.01 after the first switch. Evidence for a useful direction under one noise model does not establish that the history score is necessary.

## 4. Can the comparison run without replay?

We added this exploratory check **after** inspecting the previous results. For a fixed teacher, each rule uses its own Adam step length at each update. Its angle follows from its own 4× proposal. Rank uses a multiplier of 1 + 3w on each selected component with w from 8/8 through 1/8. No other trajectory is needed. The two rules can now differ in angle and step length.

| Noise | Trust − pooled Adam | Rank − pooled Adam | Trust − rank | Mean angle, trust / rank |
| --- | ---: | ---: | ---: | ---: |
| Independent 4× | +1.63 | +1.88 | −0.26 | 20.7° / 27.6° |
| Shared 4× | +1.88 | +2.44 | −0.56 | 20.4° / 27.7° |
| Sparse successes | +0.44 | −0.26 | +0.70 | 16.1° / 25.3° |

The sparse-feedback result is fragile. Trust beat rank by 0.70 points while choosing a smaller turn. Under replay with the same angles its gap was −0.11. Trust also finished 0.39 points below pooled Adam on sparse feedback. These three reused seeds and one fixed rate support a mechanism check only. No configuration here establishes a speedup or a result on language models.

## Reproduce

From the repository root with Python 3.10+ and PyTorch (recorded CPU build 2.16.0). The 180 main trajectories cover 12 conditions × 5 arms × 3 seeds. This includes the 36 exact repeats. The online sensitivity check adds 18 trajectories.

```sh
python cpu/check_controls.py
python cpu/analyze_controls.py
for seed in 610 611 612; do
  python cpu/controls.py --seed "$seed"
  python cpu/controls.py --seed "$seed" --online
done > rerun-controls.jsonl
python cpu/analyze_controls.py rerun-controls.jsonl
```

[Related work and limits of the novelty claim](../RELATED_WORK.md) · [Code for the original noise experiments](study.py)
