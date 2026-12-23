"""REINFORCE with causal rolling trust. No external data or services."""
import argparse
from dataclasses import dataclass, asdict, replace
import json
import time
import torch

from policy import Policy

torch.set_num_threads(1)


@dataclass(frozen=True)
class Config:
    window: int = 128
    cap: float = 1.25
    refresh: int = 1
    current: bool = False
    reset: bool = False
    control: bool = False
    ema: bool = False


base = Config()
methods = {
    "adam": None,
    "rolling": base,
    "length": replace(base, control=True),
    "short": replace(base, window=12),
    "medium": replace(base, window=48),
    "current": replace(base, current=True),
    "current12": replace(base, current=True, window=12),
    "cap110": replace(base, cap=1.1),
    "cap150": replace(base, cap=1.5),
    "cap200": replace(base, cap=2.),
    "cap400": replace(base, cap=4.),
    "length200": replace(base, cap=2., control=True),
    "length400": replace(base, cap=4., control=True),
    "stale": replace(base, refresh=32),
    "reset": replace(base, refresh=32, reset=True),
    "legacy": Config(cap=4., refresh=32, reset=True, current=True, ema=True),
    "legacy_lag": Config(cap=4., refresh=32, reset=True, ema=True),
}


def modes(m):
    # For long rectangular layers diagonalize the smaller Gram matrix.
    # This computes the leading SVD factors without a randomized sketch.
    if max(m.shape) < 256:
        u, _, vh = torch.linalg.svd(m, full_matrices=False)
        return u[:, :8].contiguous(), vh[:8].T.contiguous()
    tall = m if m.size(0) >= m.size(1) else m.T
    try:
        _, vec = torch.linalg.eigh(tall.T @ tall)
    except torch.linalg.LinAlgError:
        # A collapsed policy earns no reward, so its momentum decays towards zero and the
        # solver can fail. Modes do not depend on scale, so retry rescaled in float64.
        assert m.isfinite().all()
        t = tall.double().cpu()
        t = t / t.abs().max().clamp_min(1e-300)
        vec = torch.linalg.eigh(t.T @ t)[1].to(m)
    v = vec[:, -8:].flip(1)
    u = torch.nn.functional.normalize(tall @ v, dim=0)
    return (u, v) if m.size(0) >= m.size(1) else (v, u)


def project(g, u, v):
    if g.shape[-1] >= g.shape[-2]:
        return ((g @ v) * u).sum(-2)
    return ((g.transpose(-2, -1) @ u) * v).sum(-2)


class Layer:
    def __init__(self, w, config):
        self.c = config
        self.m = torch.zeros_like(w)
        self.v = torch.zeros_like(w)
        if config:
            self.hist = w.new_empty(config.window, *w.shape)
            self.filled = self.pos = 0

    def remember(self, g):
        self.hist[self.pos].copy_(g)
        self.pos = (self.pos + 1) % self.c.window
        self.filled = min(self.filled + 1, self.c.window)

    def estimate(self, t, g):
        c = self.c
        if (t-33) % c.refresh == 0:
            self.u, self.vh_t = modes(self.m)
            if c.reset:
                self.filled = self.pos = 0
            if c.ema:
                self.avg, self.sq = g.new_zeros(8), g.new_zeros(8)
        # Reproject the raw window into the new basis, even after rotations.
        signed = project(g, self.u, self.vh_t)
        if c.ema:
            if c.current:
                self.avg.lerp_(signed, .15)
                self.sq.lerp_(signed.square(), .15)
            trust = self.avg.relu() / (self.sq.sqrt() + 1e-12)
            if not c.current:
                self.avg.lerp_(signed, .15)
                self.sq.lerp_(signed.square(), .15)
        else:
            if c.current:
                self.remember(g)
            # Until full, use the same count in the two rolling arms, replacing
            # the oldest observation with the current one in the positive control.
            count = min(t-1, c.window) if not c.reset else self.filled
            if count:
                start = self.filled - count
                z = project(self.hist[start:self.filled], self.u, self.vh_t)
                trust = z.mean(0).relu() / (z.square().mean(0).sqrt() + 1e-12)
            else:
                trust = torch.zeros_like(signed)
            if not c.current:
                self.remember(g)
        return trust.clamp_max(1), signed

    def update(self, t, g):
        c = self.c
        if c and t > 32:
            trust, signed = self.estimate(t, g)
        elif c and not c.ema:
            self.remember(g)
        self.m.lerp_(g, .05)
        self.v.lerp_(g.square(), .001)
        step = (self.m / (1 - .95**t)) / ((self.v / (1 - .999**t)).sqrt() + 1e-8)
        if not c or t <= 32:
            return step, None
        coeff = project(step, self.u, self.vh_t)
        boosted = step + (self.u * ((c.cap - 1) * trust * coeff)) @ self.vh_t.T
        ratio = boosted.norm() / step.norm().clamp_min(1e-12)
        # Relative ranking of trust versus sign of the incoming projection.
        signs = (signed > 0).float().gather(0, trust.argsort())
        stats = torch.stack([trust.mean(), ratio, signs[:4].mean(), signs[4:].mean()])
        return (step * ratio if c.control else boosted), stats


@torch.no_grad()
def run(width, seed, method, lr, steps, device):
    c = methods[method]
    policy = Policy(seed, width, device)
    layers = [Layer(w, c) for w in policy.weights]
    history, stats, block = [], [], []
    policy.reward().item()
    start = time.perf_counter()
    for t in range(1, steps + 1):
        grads = policy.gradients()
        for w, layer, grad in zip(policy.weights, layers, grads, strict=True):
            step, metrics = layer.update(t, grad)
            w.add_(step, alpha=lr)
            if metrics is not None:
                block.append(metrics)
        if t % 32 == 0:
            history.append(policy.reward().item())
            if block:
                stats.append(torch.stack(block).mean(0).tolist())
                block.clear()
    return dict(width=width, params=sum(w.numel() for w in policy.weights),
                seed=seed, method=method, config=asdict(c) if c else None,
                lr=lr, steps=steps, device=device, torch=str(torch.__version__),
                history=history, stats=stats, seconds=time.perf_counter()-start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--start", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--methods", nargs="+", choices=list(methods), default=list(methods))
    parser.add_argument("--rates", nargs="+", type=float, default=[.03])
    parser.add_argument("--steps", type=int, default=384)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    assert args.steps % 32 == 0 and args.steps >= 64
    for seed in range(args.start, args.start + args.seeds):
        # Rotate order across seeds to reduce systematic timing effects.
        n = seed % len(args.methods)
        for lr in args.rates:
            for method in args.methods[n:] + args.methods[:n]:
                r = run(args.width, seed, method, lr, args.steps, args.device)
                print(json.dumps(r, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
