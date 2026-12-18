"""One-step REINFORCE on synthetic contexts with binary action feedback."""
import json
import sys
import time

import torch

torch.set_num_threads(1)
device = sys.argv[1]
gpu = device == "cuda"
dim, actions, batch, steps = (1024, 128, 4096, 1024) if gpu else (96, 16, 256, 384)


def sync():
    if gpu:
        torch.cuda.synchronize()


def run(seed, mode, lr):
    torch.manual_seed(seed)
    teacher = torch.randn(dim, 8, device=device) @ torch.randn(8, actions, device=device)
    valid = torch.randn(4096, dim, device=device)
    labels = (valid @ teacher).argmax(1, keepdim=True)
    w = torch.zeros_like(teacher)
    m, v = torch.zeros_like(w), torch.zeros_like(w)
    history = []
    svd_time = 0
    sync()
    start = time.perf_counter()
    for t in range(1, steps + 1):
        # Freeze the basis for 32 fresh minibatches. Reset evidence on rotation.
        if mode != "adam" and t > 32 and (t - 1) % 32 == 0:
            sync()
            before = time.perf_counter()
            u, _, vh = torch.linalg.svd(m, full_matrices=False)
            u, vh = u[:, :8].contiguous(), vh[:8].contiguous()
            evidence = torch.zeros(8, device=device)
            scale = evidence.clone()
            sync()
            svd_time += time.perf_counter() - before
        x = torch.randn(batch, dim, device=device)
        p = (x @ w).softmax(1)
        a = (p / torch.empty_like(p).exponential_()).argmax(1, keepdim=True)
        reward = (a == (x @ teacher).argmax(1, keepdim=True)).float()
        # Score-function ascent with a fixed chance baseline.
        score = (-p).scatter_add_(1, a, torch.ones_like(reward))
        g = x.T @ (score * (reward - 1 / actions)) / batch
        m.lerp_(g, 0.05)
        v.lerp_(g.square(), 0.001)
        step = (m / (1 - 0.95**t)) / ((v / (1 - 0.999**t)).sqrt() + 1e-8)
        if mode != "adam" and t > 32:
            signed = ((g @ vh.T) * u).sum(0)
            evidence.lerp_(signed, 0.15)
            scale.lerp_(signed.square(), 0.15)
            trust = evidence.relu() / (scale.sqrt() + 1e-12)
            if mode == "fixed":
                trust = torch.ones_like(trust)
            coeff = ((step @ vh.T) * u).sum(0)
            boosted = step + (u * (3 * trust * coeff)) @ vh
            if mode == "norm":
                step = step * (boosted.norm() / step.norm().clamp_min(1e-12))
            else:
                step = boosted
        w.add_(step, alpha=lr)
        if t % 32 == 0:
            expected = (valid @ w).softmax(1).gather(1, labels).mean().item()
            history.append([t, expected, time.perf_counter() - start])
    print(json.dumps(dict(seed=seed, mode=mode, lr=lr, history=history,
                          svd_seconds=svd_time)), flush=True)


for seed in range(8):
    for rate in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
        for method in ("adam", "trust", "norm", "fixed"):
            run(seed, method, rate)
