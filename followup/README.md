# Does an early directional advantage last?

**The 128-action task reproduced the initial gain on all 12 new seeds. It disappeared even when boosting stopped at the peak.** After a 32-step Adam warmup, boost steps 33–64, then continue with Adam. Compare against keeping Adam's direction and matching the proposed step length over the same window.

| Step | Directional minus length control, reward points | Paired 95% interval | Seeds ahead |
| ---: | ---: | ---: | ---: |
| 64 | +1.33 | +1.00 to +1.65 | 12/12 |
| 96 | −1.53 | −2.06 to −1.00 | 1/12 |
| 128 | −3.21 | −3.74 to −2.68 | 0/12 |
| 160 | −3.90 | −4.41 to −3.39 | 0/12 |
| 1,024 | −1.01 | −1.45 to −0.57 | 0/12 |

Both policies retain their weights and optimizer moments when they switch back to Adam. Continuing the boost past step 64 is therefore unnecessary for the reversal. This experiment cannot distinguish changes in the parameters, Adam state or sampled actions as the cause.

## Average reward over training

Each cell averages the checkpoint rewards across all 12 seeds. Plain Adam scored **68.91%** on the small task and **52.81%** on the large task. Each direction column has its own length control.

| Variant | 16 actions, direction | 16 actions, length | 128 actions, direction | 128 actions, length |
| --- | ---: | ---: | ---: | ---: |
| Original trust | 70.04% | 70.97% | 48.80% | 53.29% |
| First 32 boosted steps | 69.78% | 70.45% | 51.21% | 52.94% |
| First 64 | 70.12% | 70.88% | 50.20% | 53.11% |
| First 128 | 70.19% | 71.06% | 49.28% | 53.25% |
| Carry trust across refreshes | 69.99% | 70.97% | 48.63% | 53.30% |
| Carry plus saturation gate | 70.01% | 70.43% | 50.45% | 53.21% |

Every directional variant trailed its length control on every seed in both configurations. On the larger task, carrying trust alone lost 0.17 percentage points against resetting it. The saturation gate recovered 1.82 points versus carry alone, yet remained 2.36 points below Adam. The old basis represented only 0.87% of the new modes' squared norm on average (2.04% on the smaller task). That limits how much history this particular transport can preserve. It says little about stability of the full left and right singular subspaces.

## What the gradients predicted

These probes use the 128-action **Adam trajectory**. The last column compares two alternative single steps taken from exactly the same state. One basis point (bp) is 0.01 percentage points of reward.

| Block ending at | Positive projections | Top-eight gradient energy | One-step boost minus length control |
| ---: | ---: | ---: | ---: |
| 64 | 100% | 18.94% | +18.39 bp |
| 96 | 94.79% | 17.69% | +14.97 bp |
| 128 | 98.96% | 10.82% | +7.36 bp |
| 160 | 100% | 4.76% | +1.66 bp |
| 192 | 98.96% | 1.49% | −0.09 bp |
| 224 | 63.54% | 0.36% | −0.05 bp |
| 320 | 0% | 1.33% | 0.00 bp |

At step 64, modes 9–16 captured only 0.29% of future gradient energy. The leading directions clearly predicted short-run movement. At step 96 a single boost from Adam still helped, even as the earlier boosted trajectory had fallen behind. From step 320 onward all recorded block sums projected against the prior top modes. The sign reversal came much later than the training deficit. On the smaller task the step-64 probe already favored matching length by 3.46 bp.

A useful next control would replay a fixed step-length schedule on new seeds without computing an SVD. The current length controls still pay for that computation. The results here concern reward per update, not wall-clock acceleration.

## Protocol

These are independent replications on seeds 100–111. The learning rates were frozen from the original tuning split (0.03 for 16 actions and 0.01 for 128). Each of the 12 seeds fixes the teacher, evaluation set, training contexts and action-sampling noise across all 13 methods. Policies can still choose different actions. We use 384 or 1,024 updates respectively, with an evaluation every 32 steps. The first 32 steps are always Adam.

- **Early-only** applies the original boost for 32, 64 or 128 updates starting at step 33. At steps 65, 97 or 161 it reverts to Adam with the accumulated moments intact.
- **Carry** transports trust statistics between SVD refreshes. The signed overlap of two rank-one modes is the product of their left and right singular-vector dot products. The mean is projected with that matrix and the second moment with its elementwise square, a diagonal approximation that ignores covariance. Unmatched information is discarded. This tracks rotations continuously without assigning a fixed identity to a singular-value index.
- **Gated** also reduces trust when the recent projected mean drops below half its starting momentum projection. Reversals receive zero boost. This threshold is a heuristic.
- **Length controls** compute the corresponding hypothetical boosted step on their own trajectory, then rescale the original Adam update to its Frobenius norm. Each comparison tests the effect of changing direction under the same length rule. The realized lengths can differ after the policies diverge.

## Gradient and reward diagnostics

On the Adam trajectory, freeze eight rank-one modes from momentum at the beginning of each 32-step block after warmup. Sum the next 32 stochastic gradients. Measure the fraction of mode projections with positive sign and the fraction of squared norm captured by the eight projections. Use modes 9–16 for comparison. These are individual rank-one directions, not the full subspace spanned by all left/right combinations. Negative projections count toward energy too.

At each block's last step, evaluate plain Adam, the original trust boost and its length control from **identical weights** with the same gradient and evaluation contexts. Continue training with Adam only. Each probe reports the expected probability of choosing the winning action. The projection statistics look forward from the block boundary. The last-step probe uses the same block, so the two measurements are related. A one-step difference need not match the difference between training trajectories.

## Reproduction

Run from this directory using Python with PyTorch and NumPy. The recorded files can be analyzed with NumPy alone.

```sh
python analyze_followup.py cpu.jsonl
python analyze_followup.py gpu.jsonl
python followup.py cpu > rerun-small.jsonl
python followup.py cuda > rerun-large.jsonl
```

Each JSON line records a seed and method, the checkpoint rewards in order, and elapsed seconds including diagnostics. Adam includes extra SVD and counterfactual work, so these times cannot measure speedup. The eight probe entries are sign agreement, top-eight energy share, next-eight share, pre-update reward, Adam reward, boosted reward, length-control reward and mean trust. Overlap records the mean fraction of squared mode norm represented by the previous basis at each refresh.

The analysis checks completeness, shared warmup, identical prefixes before each switch and agreement between the Adam probe and actual update. Paired intervals use the 12 seed-level differences and a two-sided 95% Student t interval with 11 degrees of freedom. These exploratory intervals are unadjusted for multiple comparisons. Timing, task size and device change between configurations. The experiments do not establish effects on language-model training.
