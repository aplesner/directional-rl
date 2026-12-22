# Does trust predict a fresh gradient?

The biggest problem with including the current batch is how it changes the **measurement of predictiveness**. The resulting score can look useful even when it has little ability to rank directions on a new minibatch. This diagnostic does not measure a gain in training reward.

## Hold the training path fixed

Replay the original Adam runs with the same seeds, labels, contexts, action noise and updates. All 12 reward checkpoints per run matched the recorded Adam values to within 0.000001 absolute error. At steps 129, 137, …, 377, compute the top eight rank-one modes of the prior Adam momentum. Score the same modes three ways.

1. **Inclusive** replaces the oldest observation with the incoming gradient.
2. **Lagged** uses only previous training gradients.
3. **Independent history** uses a second stream of minibatches drawn at the same historical weights. These draws never enter training, the SVD or the evaluation stream.

Test each ranking against the incoming training gradient and against a third, independently sampled gradient from the same pre-update policy. Neither extra stream affects training. For each matrix and time point, compare the fraction of positive projections among the four highest scores to the corresponding fraction among the four lowest. Split ties crossing the boundary proportionally. Positive differences indicate that high scores more often predict a positive projection.

## Same-batch inflation

All entries are percentage points. The first two metrics use the **same inclusive ranking**. The last column subtracts the corresponding incoming-minus-fresh gap with the lagged ranking. This paired contrast controls for differences in the draws. Intervals use seed-level paired 95% Student t intervals. No multiplicity adjustment was applied.

| Parameters | Window | Incoming | Fresh | Extra gap from inclusion (95% interval) |
| ---: | ---: | ---: | ---: | ---: |
| 1,536 | 12 | 36.65 | 3.19 | 33.98 [28.46, 39.51] |
| 1,536 | 48 | 12.04 | 3.19 | 9.24 [5.93, 12.56] |
| 1,536 | 128 | 9.57 | 8.01 | 5.34 [3.04, 7.64] |
| 524,288 | 12 | 30.76 | 2.34 | 24.22 [15.55, 32.89] |
| 524,288 | 48 | 7.71 | −2.73 | 6.45 [−0.24, 13.13] |
| 524,288 | 128 | 4.98 | 0.20 | 3.71 [−0.40, 7.82] |
| 1,048,576 | 12 | 27.44 | 2.05 | 23.83 [11.42, 36.24] |
| 1,048,576 | 48 | 8.30 | −0.68 | 5.27 [−1.18, 11.72] |
| 1,048,576 | 128 | 4.98 | 2.44 | 2.73 [0.35, 5.11] |

Including the current batch had a large effect on the 12-step diagnostic at every size. Increasing the window diluted that effect. Excluding the current batch makes the timing causal, but history still overlaps with the gradients used to select the modes.

## Separating selection from scoring

With 12 observations on the million-parameter policy, mean trust was 0.789 when the history fed the momentum basis and 0.267 on independently sampled history at the same weights. The corresponding fresh-batch ranking gaps were +0.88 and +5.45 points. The paired difference of +4.57 points has a wide interval of −2.08 to +11.22. The score magnitudes depend heavily on the data used to construct the basis. Whether separate scoring consistently improves prediction remains uncertain.

Each neural size has four seeds and the small linear task has twelve. The neural sizes share the same four seeds. These probes are conditional on Adam trajectories after step 128. They do not address early behavior, the usefulness of changing direction, or performance at language-model scale.

## Reproduce

Run from the rolling study folder. Each JSONL row holds one seed, scoring method and window averaged over 32 probes and all trainable matrices. The stored incoming and heldout gaps are fractions.

```sh
for w in 0 4096 8192; do
  python probe.py "$w" > "probe-$w.jsonl"
done
python probe_summary.py
```
