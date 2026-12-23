# CPU experiments with three paired seeds

[Raw results](results.jsonl) · [Standalone HTML report](https://raw.githubusercontent.com/aplesner/directional-rl/main/directional-rl-report.html) · [Earlier rolling study](../rolling/) · [Follow-up: noise, pooling and boost size](NOISE.md)

**Update.** The [paired CPU controls](CONTROLS.md) now repeat the linear noise comparison with pooled Adam at the original rate on seeds 610–612. The [larger noise grids](NOISE.md) also tune rates. This page describes the original 144 runs.

## What we measured

We ran 48 configurations with the same three seeds (610–612). The first two comparisons share the same Adam runs. The neural experiment has 2 widths × 9 methods × 3 seeds = 54 runs. The noise experiment has 2 teacher schedules × 3 noise levels × 5 methods × 3 seeds = 90 runs.

Each policy samples an action and earns one for matching the teacher, zero otherwise. We train with 384 REINFORCE updates. Every 32 updates we measure the policy's probability of selecting the correct action averaged over 4,096 fixed held-out contexts. **Mean reward** weights the 12 checkpoints equally. **Final reward** uses only step 384. We subtract methods within each seed before averaging the differences in percentage points.

The three seeds are exploratory. Conditions reuse random numbers and checkpoints within a run are correlated. Training time includes evaluation and diagnostics, with several workers running concurrently. These experiments cannot establish a wall-clock benefit for language-model training.

## Neural policy results

**The best use of a second batch was to train on it.** At 512 samples per update, pooling the two batches in Adam beat using the second one to score directions on all three seeds at both widths. The paired mean gains were 6.47 and 6.14 points. The table gives mean checkpoint reward, with final reward in parentheses.

| Method | Samples per update | 524,288 weights | 1,048,576 weights |
| --- | ---: | ---: | ---: |
| Adam | 256 | 31.32% (41.07%) | 32.53% (40.53%) |
| Pooled Adam | 512 | **37.08% (46.25%)** | **38.13% (45.86%)** |
| Shared history | 256 | 30.78% (39.22%) | 31.93% (39.45%) |
| Independent | 512 | 30.61% (38.92%) | 31.98% (39.84%) |
| Length only | 512 | 31.65% (40.96%) | 32.34% (40.35%) |
| Adaptive | 256 | 32.02% (41.00%) | 32.80% (40.53%) |
| Cosine | 256 | 32.10% (40.77%) | 32.77% (40.96%) |
| Replay | 256 | 31.36% (39.73%) | 32.55% (39.75%) |
| Constant | 256 | 31.43% (39.30%) | 32.31% (39.63%) |

**Independent scoring** changed mean reward by −0.17 and +0.06 points compared with using the main gradient history. It lost 1.04 and 0.36 points to matching just the length of its proposed step. On the larger policy one seed drove that mean loss (−1.20, +0.02 and +0.11 points).

**Equal action budget.** As a separate check, compare 192 updates at 512 actions with 384 updates at 256 actions. After 98,304 actions, pooled Adam differed from ordinary Adam by −0.66 and +0.95 points of reward at that checkpoint. Independent scoring trailed ordinary Adam by 6.53 and 5.24 points. Pooling beats scoring at equal cost in samples, but its advantage over ordinary Adam depends on how many updates each gets.

**Learning rates without an SVD.** Adaptive gained 0.70 and 0.27 points over Adam on mean reward, but final reward changed by −0.08 and less than 0.01 points, respectively. The simpler cosine schedule gained 0.78 and 0.23 points on mean reward. Adaptive minus cosine was −0.08 and +0.03 points, with mixed signs across seeds at both widths. There is little evidence here for paying to compute the alignment statistic.

The replay schedule gained just 0.04 and 0.02 points over Adam and finished 1.34 and 0.78 points behind. At equal average multipliers, replay changed mean reward by −0.07 and +0.24 points relative to the constant rate. These fresh seeds gave little support to the [earlier replay result](../rolling/#cpu-only-schedule-replay).

## Noise and persistence results

**Changing direction helped most when gradients were noisy and the target stayed fixed.** At the highest noise level, independent scoring beat its own length control by 0.30, 0.45 and 0.68 points on the three seeds. With a changing teacher the corresponding gaps were +0.05, −0.01 and +0.06. These comparisons use the same number of samples and change whether the update preserves Adam's direction.

| Teacher | Added noise | Adam reward | Shared − Adam | Independent − Adam | Adaptive − Adam | Independent − length only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 0× | 69.76% | +0.69 | +0.76 | +0.88 | +0.14 |
| Fixed | 1× | 62.59% | +0.72 | +0.80 | +0.72 | +0.28 |
| Fixed | 4× | 31.05% | +0.31 | +0.43 | −0.02 | +0.47 |
| New every 64 steps | 0× | 16.41% | +0.00 | −0.08 | +0.13 | +0.03 |
| New every 64 steps | 1× | 14.19% | −0.07 | −0.02 | +0.19 | +0.02 |
| New every 64 steps | 4× | 9.32% | +0.05 | −0.01 | −0.03 | +0.03 |

Differences are in percentage points, computed before rounding. Independent scoring beat length matching on each seed at each noise level under the fixed teacher. Its mean advantage over **shared history** was smaller, at +0.06, +0.08 and +0.13 points. This limits how much of the gain we can attribute to using a second batch to score the directions.

As a check, we dropped the first two checkpoints because the fixed and changing tasks are identical through step 64. On the ten remaining checkpoints, independent scoring minus length matching averaged +0.12, +0.27 and +0.55 points with the fixed teacher, and −0.02, −0.03 and +0.01 with the changing teacher. Changing the teacher also made the task much harder. This test alone cannot distinguish stale history from the other effects of relearning the task.

## How the methods differ

### Independent trust estimation

The 64-action tasks use centered ReLU policies with 64 inputs and hidden widths 4,096 and 8,192. They have 524,288 and 1,048,576 trainable weights. Both widths see the same nonlinear teacher, contexts and action-sampling randomness per seed. Weight initialization uses a separate random stream. The Adam rate is 0.01, selected on earlier seeds. We keep it fixed across these comparisons.

- **Adam** uses 256 sampled actions per update. **Pooled Adam** averages two independently drawn batches of 256 from the start. This is the equal-sample comparison for the methods that collect a second batch.
- **Shared history** (`rolling`) uses the [rolling rule](../rolling/rolling.py). Starting on step 33, take the top eight singular modes of each matrix's previous Adam first moment. Project up to 128 past training gradients into the current basis. For each mode, divide the positive part of the mean projection by its root mean square. This score scales the corresponding component of the Adam step by up to 1.25×.
- **Independent** (`shadow`) uses the main batches for the momentum, basis and update. It scores those directions with the history of a second stream of 256 examples per update. Both streams sample from the same evolving policy. Past scores affect later weights, so the second stream is independent in its draws only. Neither trust rule sees the current batch when scoring.
- **Length only** (`shadow_length`) estimates the same proposed change on its own trajectory but preserves the direction of each Adam matrix update. Matching the proposed norm this way tests what the change in direction contributes. Both independent methods consume 196,608 actions per run, the same as pooled Adam. The other neural methods consume 98,304 each.

### Learning rates without an SVD

These four methods share the first 32 Adam updates and adjust the rate from step 33 onward.

- **Adaptive** averages the cosines between each gradient and its layer's previous first moment. It tracks that average with an exponential moving average starting at zero, with weight 0.10 on the newest observation. The next update uses a multiplier of `1 + clip(2 × average, 0, 0.30)`.
- **Cosine** decays from 1.30× to 0.70× with a post-warmup mean of 1×.
- **Replay** uses the [previously recorded](../rolling/replay.py) 2× length control's mean norm ratios across both layers and GPU seeds 500–507. Each width gets a fixed multiplier for each 32-step block.
- **Constant** (`flat`) uses the mean of the 11 post-warmup replay multipliers for that width. Its comparison with replay isolates timing at the same average multiplier. Adaptive and cosine can differ in both timing and mean.

### Changing gradient noise and signal persistence

The 16-action linear policy has 96 inputs, a rank-eight teacher and an Adam rate of 0.03. The teacher either stays fixed or is redrawn every 64 steps after evaluation. We retain all weights, Adam moments and trust history across changes. Each checkpoint measures reward on the teacher just trained on.

We add isotropic Gaussian noise to each sampled gradient before any optimizer computation. Conditional on the gradient, the expected squared norm of the added noise equals the squared gradient norm times the squared noise level (0, 1 or 4). Level zero still has ordinary minibatch and action-sampling noise. The second stream receives an independent noise draw. The [follow-up](NOISE.md) adds pooled Adam and tuned learning rates to this grid.

## Reproduce

Run from the repository root with Python 3.10 or later. Analysis and its data checks use the Python standard library. Training and the optimizer checks require PyTorch. The recorded CPU jobs used PyTorch 2.14.1+cu130 with CUDA disabled. Generating the report requires NumPy and the recorded files in this checkout.

```sh
python cpu/analyze.py
python cpu/check_analysis.py
python cpu/checks.py
python build_report.py
```

To repeat the runs on CPU without overwriting the original data, use the following loop. The recorded jobs ran the two halves of each width in parallel via `--parts 2 --part 0` and `--parts 2 --part 1`. Record order does not affect the analysis. CPU libraries and hardware can affect individual sampled trajectories.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 610 611 612; do
  for width in 0 4096 8192; do
    python cpu/study.py --seed "$seed" --width "$width"
  done
done > rerun-cpu.jsonl
python cpu/analyze.py rerun-cpu.jsonl
```
