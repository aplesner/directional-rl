# What is already known about spectral updates?

**The broad idea has substantial precedent.** The [original proposal](https://x.com/ar0cket1/status/2133468489310429216) motivated this independent implementation. The public sketch does not specify the full algorithm. This repository tests a particular rule and its controls.

## Closest comparisons

| Prior work | Overlap | What differs here |
| --- | --- | --- |
| [Balles & Hennig, *Dissecting Adam* (ICML 2018)](https://proceedings.mlr.press/v80/balles18a.html) | Separates stochastic gradient direction and magnitude, interpreting Adam through relative variance. | Here the mean-to-RMS score acts on projections onto moving rank-one modes, in addition to the ordinary Adam update. |
| [Qi et al., *Delving into Muon and Beyond* (ICML 2026)](https://proceedings.mlr.press/v306/qi26c.html) | Compares spectral transformations of momentum and RMS-normalized updates. | We choose a basis from lagged momentum and modify selected components of the Adam step. Our rank control uses a fixed taper in singular-value order. |
| [Li et al., *Denoise First, Orthogonalize Later* (2026 preprint)](https://arxiv.org/abs/2606.03899) | Studies how momentum filters perturbations before orthogonalization. | The leading modes themselves may already carry useful structure. The paired controls ask what a separate history score adds. |
| [Mastromichalakis, *EchoMuon* (2026 preprint)](https://www.preprints.org/manuscript/202608.2150) | The closest gating precedent. It scores singular directions using slower momentum, damps components of a Muon update, and checks learning rates, shuffled gates and scalar shrinkage. | Our score uses up to 128 projected gradients and boosts parts of Adam. In the offline comparison, control trajectories replay the step length and the angle to their own Adam steps while changing the direction of that turn. |
| [Fan et al., *Rethinking Muon Beyond Pretraining* (2026 preprint)](https://arxiv.org/abs/2605.19282) | Pion favors leading singular directions over noisy tails, including for RL with verifiable rewards. | A fixed rank taper is a simple control for that general intuition. It does not implement Pion's polynomial filter. |
| [Chen et al., *Spectral-Driven Adaptive-Rank Optimizer* (2026 preprint)](https://arxiv.org/abs/2610.16533) | Ares adapts the effective gradient subspace in RL with verifiable rewards. | Our top-eight basis has fixed size. The update retains the residual outside those modes. |

## What this experiment contributes

The [CPU comparison](cpu/CONTROLS.md) separates three choices on the same small policy. Where does a second batch go? Does pooling help because independent artificial perturbations cancel? At a given step length and angle to Adam, does the history score decide which way to turn better than a fixed ranking?

The strongest positive result for direction comes from high isotropic Gaussian noise. A simple rank taper matches or beats the history score in that setting. The evidence changes under sparse feedback, especially when the compared rules choose their own angles. These results support the value of the controls and a hypothesis about noise structure. They do not establish priority for a new optimizer or superiority to any published method. None of the cited methods was run head to head here.

This targeted review covered work available through 23 December 2026. Qi et al. was checked in Zotero, including the paper text. The other papers came from the linked proceedings and preprints after a library search. A targeted search cannot rule out other matching experiments.
