# Directional updates for noisy policy gradients

Does amplifying persistent directions help beyond taking a longer Adam step? In both contextual bandit sweeps, **matching the step length beat the directional update on all four held-out seeds** for average reward across training. The two methods finished nearly tied in the small sweep. In the larger sweep, plain Adam also beat the directional update on every held-out seed.

This is an independent implementation inspired by [@ar0cket1’s proposal](https://x.com/ar0cket1/status/2133476296772792375) and [technical sketch](https://x.com/ar0cket1/status/2133468489310429216). The trust rule and experimental setup are my own approximations. The results cover a synthetic task only. They do not establish whether the method speeds up language-model RL.

**[Follow-up experiments on 12 fresh seeds](followup/)** · The 128-action task showed a 1.33-point lead after 32 boosted updates. Even after switching back to Adam, the lead became a 1.53-point deficit 32 updates later. See the early stopping, persistent trust and gradient diagnostics across 312 runs.

[Download the standalone HTML report](https://raw.githubusercontent.com/aplesner/directional-rl/main/directional-rl-report.html) and open it locally. To regenerate the charts from the recorded follow-up data, run `python build_report.py` with NumPy installed.

**[Rolling trust and neural scaling](rolling/)** · A lagged window, per-step SVD, smaller boosts and two trainable neural policy sizes. Includes the comparison plan and independent CPU checks.

## CPU results

| Update | Mean reward across checkpoints | Final reward |
| --- | ---: | ---: |
| Adam | 69.51% | 79.42% |
| Trust-weighted boost | 71.08% | 80.65% |
| Norm-matched Adam | 71.52% | 80.59% |
| Fixed 4× boost | 67.45% | 76.38% |

Each method used seeds 0–3 to select its learning rate from six values between 0.001 and 0.3. All selected 0.03. The table averages seeds 4–7. Every 32 updates we evaluate the probability assigned to the correct action on 4,096 held-out contexts. The first column weights all 12 checkpoints equally. Timing includes evaluation and synchronization, so these reward differences alone cannot establish a wall-clock speedup.

## GPU results

The [128-action sweep](results/gpu.jsonl) used the same six learning rates and seed split as the CPU sweep. All methods selected 0.01. We averaged 32 checkpoints per run. Feature dimension, batch size and training length also changed, so the two experiments cannot isolate the effect of action count.

| Update | Mean reward | Final reward | Seconds per run |
| --- | ---: | ---: | ---: |
| Adam | 51.47% | 62.13% | 0.213 |
| Trust-weighted boost | 47.64% | 58.64% | 0.483 |
| Norm-matched Adam | 51.83% | 62.13% | 0.534 |
| Fixed 4× boost | 41.79% | 51.83% | 0.487 |

Trust weighting improved on the fixed boost across all four evaluation seeds. It trailed norm matching by 4.10, 4.50, 3.76 and 4.37 percentage points respectively, and also trailed plain Adam on every seed. The trust implementation spent about 104 ms per run refreshing the basis. These short runs include evaluation and synchronization. The norm control pays for the directional computation to match its length.

## Reproduce

Summarize the [CPU runs](results/cpu.jsonl) and GPU runs (192 each) using only the Python standard library.

```sh
python summarize.py results/cpu.jsonl
python summarize.py results/gpu.jsonl
```

To rerun the experiment, install PyTorch in a Python environment. The recorded CPU sweep used Python 3.12.15 and PyTorch 2.15.0.

```sh
python -m pip install torch
python pilot.py cpu > rerun.jsonl
python summarize.py rerun.jsonl
```

For the larger experiment use a CUDA-enabled PyTorch build and run `python pilot.py cuda > gpu.jsonl`. This changes the task size as well as the device.

| Configuration | Features | Actions | Batch | Updates |
| --- | ---: | ---: | ---: | ---: |
| CPU | 96 | 16 | 256 | 384 |
| CUDA | 1,024 | 128 | 4,096 | 1,024 |

## How the control works

A fixed rank-eight teacher picks the winning action for each Gaussian context. A linear softmax policy samples one action and receives a binary reward. REINFORCE uses a chance-level baseline. The low-rank teacher deliberately favors persistent structure.

After 32 warmup steps, we take the top eight singular vector pairs of Adam’s first moment every 32 steps. For each pair, project fresh gradients onto its rank-one matrix. Track the positive part of the moving mean divided by the root mean square, with smoothing coefficient 0.15. Reset both statistics when the basis changes.

The trust variant multiplies each corresponding component of the Adam step by `1 + 3 × trust`. The fixed variant always uses 4×. The norm control computes the hypothetical boosted step on its own trajectory, then takes a step of that length in the original Adam direction. This isolates what changing the direction adds beyond adaptive step length.
