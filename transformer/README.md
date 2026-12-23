# Does it hold on a transformer?

[Sweep data](results.jsonl) · [Confirmation data](confirm.jsonl) · [50M data](large.jsonl) · [Training code](train.py) · [Analysis](analyze.py)

**No update rule reliably beat Adam here, and large directional boosts hurt.** One setting suggested a 1.70-point gain for the 1.25× rule on three seeds. It disappeared on eight new ones. At 50M weights, the tuned 1.25× rule lost to tuned Adam on all eight evaluation seeds.

## Task

A character-level transformer sees `abc+def=` and samples four answer digits. It earns one if all four are right and zero otherwise. We first train it on correct answers until it solves at least 20% of held-out problems, then run 512 updates of policy-gradient RL. Each prompt gets eight sampled answers, and the other seven provide the baseline. Batch size sets how noisy the gradients are.

Every 32 updates we compute the exact probability of sampling the correct answer on 4,096 problems never used in training. **Mean reward** averages the 16 checkpoints. The trust rule acts on the attention and MLP matrices, using the [same optimizer code](../rolling/rolling.py) as before. Embeddings, normalization and the output layer always use Adam.

The models have width 256, 512 and 1,024 with four layers each: 3.2M, 12.6M and 50.4M weights, or 3, 12 and 48 times the largest earlier policy. The sweep covers the first two.

## Sweep: 1,248 runs

Twelve update rules, four learning rates (3e-6 to 6e-5), two batch sizes and six seeds. Seeds 0–2 select each method's rate. The tables use seeds 10–12, with paired differences per seed in brackets, in percentage points of mean reward.

| Contrast | 3.2M, 64 samples | 3.2M, 512 samples | 12.6M, 64 samples | 12.6M, 512 samples |
| --- | ---: | ---: | ---: | ---: |
| Adam reward | 36.37% | 55.78% | 41.90% | 63.26% |
| 1.25× − Adam | −0.15 [−0.51, +0.08, −0.04] | −0.97 [−0.09, −2.32, −0.51] | −0.38 [+0.51, −0.79, −0.86] | +1.70 [+0.36, +1.89, +2.87] |
| 1.25× − its length control | +0.04 [−0.04, +0.21, −0.06] | −0.29 [−0.20, −0.64, −0.02] | +0.12 [+0.77, −0.20, −0.23] | +1.06 [−0.29, +1.69, +1.79] |
| 2× − its length control | −0.37 [−0.65, −0.37, −0.08] | −0.64 [+0.02, −0.66, −1.28] | −0.45 [+0.70, −0.86, −1.20] | −1.11 [−0.33, −1.92, −1.09] |
| 4× − its length control | −0.37 [−0.50, −0.40, −0.21] | −1.34 [−0.95, +0.15, −3.22] | −1.54 [−1.29, −1.55, −1.80] | −4.77 [−7.65, −1.73, −4.92] |
| Original rule − Adam | −0.13 [−0.09, −0.05, −0.25] | −0.23 [−0.93, −0.48, +0.71] | +0.25 [+1.25, −0.44, −0.06] | +0.82 [+0.99, +0.92, +0.55] |
| Length control of 1.25× − Adam | −0.19 [−0.47, −0.13, +0.02] | −0.69 [+0.11, −1.68, −0.49] | −0.50 [−0.27, −0.59, −0.63] | +0.64 [+0.65, +0.20, +1.08] |
| SVD every 32 steps − Adam | +0.18 [+0.28, +0.06, +0.19] | −0.26 [−1.92, +2.82, −1.70] | −0.12 [+0.71, −0.45, −0.61] | +1.86 [+2.07, +2.58, +0.94] |
| Window 128 − 12 | −0.01 [−0.40, +0.17, +0.21] | +0.39 [+0.61, −0.14, +0.69] | +0.07 [+0.16, −0.08, +0.13] | +3.87 [+1.04, +3.34, +7.23] |
| Window 256 − 128 | +0.13 [+0.28, +0.17, −0.06] | +0.56 [+0.06, +1.19, +0.42] | −0.01 [−0.28, +0.13, +0.13] | −0.72 [+0.05, −0.95, −1.28] |
| Exclude − include current batch | +0.25 [−0.03, +0.24, +0.54] | −1.09 [−1.00, −1.34, −0.92] | −0.20 [−0.07, −0.06, −0.47] | +1.52 [+0.64, +1.00, +2.93] |
| SVD every step − every 32 | −0.33 [−0.79, +0.02, −0.22] | −0.71 [+1.83, −5.15, +1.19] | −0.26 [−0.20, −0.34, −0.24] | −0.16 [−1.71, −0.69, +1.93] |

More samples helped far more than any rule. Adam, at its selected rate:

| Samples per update | 3.2M | 12.6M |
| ---: | ---: | ---: |
| 64 | 36.37% | 41.90% |
| 128 | 40.18% | 47.54% |
| 512 | 55.78% | 63.26% |
| 1,024 | 66.86% | 68.78% |

- **Larger boosts did worse.** The 4× boost trailed its length control on average in all four settings, by up to 4.77 points.
- **The +1.70 result is not specific to the 1.25× rule.** On the same three seeds, refreshing the SVD every 32 steps beat Adam by about as much, and so did the length controls of the 2× and 4× boosts. That pointed to unusually low Adam scores on those seeds.
- **Window and current batch** had no consistent effect across settings. **Refreshing the SVD every step** averaged 0.16 to 0.71 points below refreshing every 32 steps in all four settings, with mixed signs across seeds.

## Confirmation: eight new seeds

We fixed this test before running it: 12.6M weights, 512 samples, learning rate 3e-5, seeds 20–27, with the 1.25× rule against Adam and against its length control as the two primary comparisons. The 3.2M model is secondary. Intervals are paired 95% Student t intervals without multiplicity adjustment.

| Contrast, mean reward | 12.6M | 3.2M |
| --- | ---: | ---: |
| 1.25× − Adam | −0.79 [−1.75, +0.17] | −0.17 [−0.85, +0.51] |
| 1.25× − its length control | −0.59 [−1.50, +0.33] | +0.03 [−0.81, +0.87] |
| Length control − Adam | −0.20 [−1.46, +1.05] | −0.20 [−0.75, +0.35] |
| SVD every 32 steps − Adam | −0.60 [−1.42, +0.23] | −0.51 [−1.37, +0.35] |

The confirmation did not include the 2× and 4× length controls or the original rule.

## 50M weights: 166 runs

The width-1,024 model used 512 samples per update. We ran it in three rounds, writing down the comparisons for the second and third before starting them.

1. **Three seeds, rates 1e-5 and 3e-5.** At 3e-5 the 1.25× rule beat its length control by 1.81 points on seeds 10–12. The 4× boost lost to its length control on every seed at both rates, by 1.30 and 4.41 on average.
2. **Eight new seeds, same rates.** The 1.81-point lead became −0.20 [−1.49, +1.09]. At 1e-5 the rule beat Adam by 0.45 [+0.16, +0.73], but not clearly its length control (+0.25 [−0.20, +0.70]). Adam with the 4× boost's step length, about 32% longer steps, beat Adam by 1.71 [+1.11, +2.32]. That suggested 1e-5 was too low for Adam.
3. **Two finer rates.** We added 1.5e-5 and 2e-5, then selected each method's rate on seeds 10–12 and compared on seeds 20–27.

Mean reward on seeds 20–27, with the selected rate in bold:

| Learning rate | Adam | 1.25× | Its length control |
| ---: | ---: | ---: | ---: |
| 1e-5 | 66.25% | 66.70% | 66.45% |
| 1.5e-5 | 67.65% | 67.57% | **67.84%** |
| 2e-5 | **67.93%** | **66.85%** | 67.51% |
| 3e-5 | 63.98% | 63.77% | 63.97% |

| Contrast at the selected rates | Difference | Seeds ahead |
| --- | ---: | ---: |
| 1.25× − Adam (primary) | −1.08 [−1.51, −0.66] | 0 of 8 |
| 1.25× − its length control | −0.99 [−1.59, −0.39] | 1 of 8 |
| 4× length control at 1e-5 − Adam | +0.04 [−1.16, +1.24] | 5 of 8 |

**The gains over Adam at 1e-5 came from a learning rate that was too low.** The size of the final deficit depends on the selected rate: at 1.5e-5 the rule and Adam are level (−0.08 [−0.76, +0.60]). At no rate did the rule beat Adam's best score.

Seeds 20–27 had already been seen at 1e-5 and 3e-5 when we planned the third round, so it is not a fully fresh test. Intervals are paired 95% Student t intervals without multiplicity adjustment.

## Limits

- The sweep's rates are two to three times apart. The 50M runs show that such gaps can create apparent gains of one to two points, so small sweep differences may reflect tuning.

- The task is synthetic addition with a short horizon. The models are small and pretrained only on this task.
- Sweep results rest on three evaluation seeds. At 1,024 samples, Adam selected the highest rate tried at both sizes, so its reward there may be understated. The same holds for the 32-step SVD arm on the smaller model at 512 samples.
- Trust arms took several times as long as Adam, but jobs shared GPUs, so we do not report a slowdown factor.
- Some policies collapse at the highest rate with small batches. Their momentum decays to nearly zero and the eigensolver can fail. The code then retries in float64 after rescaling. Four affected workers were resumed from their last completed run.

## Reproduce

Python with PyTorch and a CUDA GPU. Analysis and its data checks need only the standard library.

```sh
python transformer/check_train.py
python transformer/analyze.py
python transformer/train.py --d 256 --seeds 0 1 2 10 11 12 --rates 1 --pretrain-only
python transformer/train.py --d 256 --seeds 0 1 2 10 11 12 --rates 3e-6 1e-5 3e-5 6e-5 --output rerun.jsonl
python transformer/train.py --d 256 --seeds 0 1 2 10 11 12 --rates 3e-6 1e-5 3e-5 6e-5 \
  --arms adam --prompts 16 128 --output rerun.jsonl
```

Use `--d 512` or `--d 1024` for the larger models. `--part` and `--parts` split a grid across workers. GPU sampling is not bitwise reproducible.
