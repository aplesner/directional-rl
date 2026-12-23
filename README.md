# Directional updates for noisy policy gradients

**Should a second batch train the policy or score gradient directions?** On a 16-action linear policy, pooled Adam won on all three seeds in every original noise condition. At 4× added Gaussian noise with a fixed target, the gap was **11.47 percentage points** of mean reward. Sharing the noise draw between batches reduced it to **0.92 points**. Averaging independent perturbations accounts for much of the apparent advantage in this synthetic setting.

**Does the trust score add anything?** With the same pooled data and step lengths, the history-based direction gained 1.71 points over Adam at 4× independent noise. A simple weighting by singular-value order gained 1.88 points at the same turning angles. The ordering changed at 1× noise. The [paired controls](cpu/CONTROLS.md) distinguish this diagnostic from running each method on its own.

**What about larger models?** On three-digit addition, a 1.25× boost trailed Adam by 1.08 points at the selected rate for 50M weights. One nearby rate gave a gap of only −0.08. Model size, task, pretraining and the source of noise all change across these experiments. The results cannot isolate the effect of scale.

This is an independent implementation inspired by [@ar0cket1’s proposal](https://x.com/ar0cket1/status/2133476296772792375) and [technical sketch](https://x.com/ar0cket1/status/2133468489310429216). The trust rule and experimental setup are my own approximations. The tasks are synthetic contextual bandits and three-digit addition. They do not establish whether the method speeds up language-model RL.

[Download the standalone HTML report](https://raw.githubusercontent.com/aplesner/directional-rl/main/directional-rl-report.html) and open it locally to explore learning curves and paired differences by seed. Run `python build_report.py` with NumPy installed to regenerate it from the recorded data.

## Studies

- **[Paired CPU controls](cpu/CONTROLS.md)** · 198 trajectories with three reused seeds, including 36 exact repeats. Compares independent and shared gradient noise, sparse feedback and fixed versus learned weights on the leading modes.
- **[Related work](RELATED_WORK.md)** · Spectral filtering, temporal gating and low-rank updates in RL have close precedents. The contribution here is the controlled comparison.

- **[Scaling to transformers](transformer/)** · 3.2M to 50M weights, multi-token addition, 1,478 GPU runs. At the selected rates, 4× boosts trailed length matching on mean reward in the four smaller-model comparisons. A 1.70-point gain for the 1.25× rule on three seeds became a 0.79-point deficit on eight new ones. At 50M weights the outcome depended on the learning rate and training horizon.
- **[Noise, pooling and boost size](cpu/NOISE.md)** · 4,980 CPU runs with rates tuned per method. Training on a second batch beat using it to score directions. Under heavy noise a 4× boost beat tuned Adam by 3.76 points on the linear policy, but lost by 2.48 on a 524K-weight neural policy.
- **[Independent scoring, adaptive rates and controlled noise](cpu/)** · 144 CPU runs, three paired seeds per configuration. The noise study varied both the amount of gradient noise and how long the target stayed fixed.
- **[Rolling trust and neural scaling](rolling/)** · 408 GPU runs plus CPU checks. Reducing the maximum boost and using recent history improved on the original rule in all three GPU configurations. Adam still had higher average reward in each.
- **[Early boosts, persistent trust and gradient diagnostics](followup/)** · 312 runs, 12 paired seeds. On the 128-action task, a 1.33-point lead after 32 boosted updates became a 1.53-point deficit 32 updates later, even after switching back to Adam.

## Original pilots

In the two initial sweeps, matching the step length beat the directional update on all four held-out seeds for average reward across training. The two methods finished nearly tied in the small sweep. In the larger sweep, plain Adam also beat the directional update on every held-out seed.

### CPU results

| Update | Mean reward across checkpoints | Final reward |
| --- | ---: | ---: |
| Adam | 69.51% | 79.42% |
| Trust-weighted boost | 71.08% | 80.65% |
| Norm-matched Adam | 71.52% | 80.59% |
| Fixed 4× boost | 67.45% | 76.38% |

Each method used seeds 0–3 to select its learning rate from six values between 0.001 and 0.3. All selected 0.03. The table averages seeds 4–7. Every 32 updates we evaluate the probability assigned to the correct action on 4,096 held-out contexts. The first column weights all 12 checkpoints equally. Timing includes evaluation and synchronization, so these reward differences alone cannot establish a wall-clock speedup.

### GPU results

The [128-action sweep](results/gpu.jsonl) used the same six learning rates and seed split as the CPU sweep. All methods selected 0.01. We averaged 32 checkpoints per run. Feature dimension, batch size and training length also changed, so the two experiments cannot isolate the effect of action count.

| Update | Mean reward | Final reward | Seconds per run |
| --- | ---: | ---: | ---: |
| Adam | 51.47% | 62.13% | 0.213 |
| Trust-weighted boost | 47.64% | 58.64% | 0.483 |
| Norm-matched Adam | 51.83% | 62.13% | 0.534 |
| Fixed 4× boost | 41.79% | 51.83% | 0.487 |

Trust weighting improved on the fixed boost across all four evaluation seeds. It trailed norm matching by 4.10, 4.50, 3.76 and 4.37 percentage points respectively, and also trailed plain Adam on every seed. The trust implementation spent about 104 ms per run refreshing the basis. These short runs include evaluation and synchronization. The norm control pays for the directional computation to match its length.

### Reproduce the pilots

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

### How the original control works

A fixed rank-eight teacher picks the winning action for each Gaussian context. A linear softmax policy samples one action and receives a binary reward. REINFORCE uses a chance-level baseline. The low-rank teacher deliberately favors persistent structure.

After 32 warmup steps, we take the top eight singular vector pairs of Adam’s first moment every 32 steps. For each pair, project fresh gradients onto its rank-one matrix. Track the positive part of the moving mean divided by the root mean square, with smoothing coefficient 0.15. Reset both statistics when the basis changes.

The trust variant multiplies each corresponding component of the Adam step by `1 + 3 × trust`. The fixed variant always uses 4×. The norm control computes the hypothetical boosted step on its own trajectory, then takes a step of that length in the original Adam direction. This isolates what changing the direction adds beyond adaptive step length.
