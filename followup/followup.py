"""Fixed-rate replication and mechanism tests on independent paired seeds."""
import json
import sys
import time

import torch

torch.set_num_threads(1)
device = sys.argv[1]
assert device in ("cpu", "cuda")
dim, actions, batch, steps, lr = ((1024, 128, 4096, 1024, .01) if device == "cuda"
                                  else (96, 16, 256, 384, .03))
variants = ("trust", "early32", "early64", "early128", "carry", "gated")
methods = ["adam"] + [v + s for v in variants for s in ("", "_norm")]


def project(matrix, u, vh):
    return ((matrix @ vh.T) * u).sum(0)


def run(seed, method):
    torch.manual_seed(seed)
    teacher = torch.randn(dim, 8, device=device) @ torch.randn(8, actions, device=device)
    valid = torch.randn(4096, dim, device=device)
    labels = (valid @ teacher).argmax(1, keepdim=True)

    def reward(weights):
        return (valid @ weights).softmax(1).gather(1, labels).mean()

    variant = method.removesuffix("_norm")
    stop = 32 + int(variant[5:]) if variant.startswith("early") else steps
    w = torch.zeros_like(teacher)
    m, v = torch.zeros_like(w), torch.zeros_like(w)
    history, probes, overlaps = [], [], []
    reward(w).item()
    start = time.perf_counter()
    for t in range(1, steps + 1):
        active = 32 < t <= stop
        if active and (t - 1) % 32 == 0:
            left, singular, right = torch.linalg.svd(m, full_matrices=False)
            new_u, new_v = left[:, :8].contiguous(), right[:8].contiguous()
            if variant in ("carry", "gated") and t > 33:
                # Signed Frobenius overlaps of rank-one modes transport the mean.
                # Approximate second moments by dropping cross-mode covariance.
                overlap = (new_u.T @ u) * (new_v @ vh.T)
                weights = overlap.square()
                overlaps.append(weights.sum(1).mean())
                evidence = overlap @ evidence
                scale = weights @ scale
            else:
                evidence = torch.zeros(8, device=device)
                scale = evidence.clone()
            u, vh = new_u, new_v
            if method == "adam":
                future = torch.zeros_like(w)

        x = torch.randn(batch, dim, device=device)
        p = (x @ w).softmax(1)
        a = (p / torch.empty_like(p).exponential_()).argmax(1, keepdim=True)
        r = (a == (x @ teacher).argmax(1, keepdim=True)).float()
        score = (-p).scatter_add_(1, a, torch.ones_like(r))
        g = x.T @ (score * (r - 1 / actions)) / batch
        m.lerp_(g, 0.05)
        v.lerp_(g.square(), 0.001)
        step = (m / (1 - 0.95**t)) / ((v / (1 - 0.999**t)).sqrt() + 1e-8)
        if active:
            signed = project(g, u, vh)
            evidence.lerp_(signed, .15)
            scale.lerp_(signed.square(), .15)
            trust = (evidence.relu() / (scale.sqrt() + 1e-12)).clamp_max(1)
            if variant == "gated":
                # Suppress modes whose recent mean falls below half the
                # momentum projection at the start of this block.
                trust *= (2 * evidence.relu() / (singular[:8] + 1e-12)).clamp_max(1)
            boosted = step + (u * (3 * trust * project(step, u, vh))) @ vh
            matched = step * (boosted.norm() / step.norm().clamp_min(1e-12))
            if method == "adam":
                future.add_(g)
                if t % 32 == 0:
                    # Same pre-update policy, minibatch and validation contexts.
                    # Never feed these counterfactuals back into the optimizer.
                    top = project(future, u, vh)
                    other = project(future, left[:, 8:16], right[8:16])
                    denom = future.square().sum().clamp_min(1e-20)
                    probes.append(torch.stack([
                        (top > 0).float().mean(), top.square().sum() / denom,
                        other.square().sum() / denom, reward(w),
                        reward(w + lr * step), reward(w + lr * boosted),
                        reward(w + lr * matched), trust.mean(),
                    ]))
            else:
                step = matched if method.endswith("_norm") else boosted
        w.add_(step, alpha=lr)
        if t % 32 == 0:
            history.append(reward(w).item())
    elapsed = time.perf_counter() - start
    return dict(seed=seed, method=method, lr=lr, device=device, history=history,
                seconds=elapsed, probes=torch.stack(probes).tolist() if probes else [],
                overlap=torch.stack(overlaps).tolist() if overlaps else [])


if __name__ == "__main__":
    for seed in range(100, 112):
        for method in methods:
            print(json.dumps(run(seed, method), allow_nan=False), flush=True)
