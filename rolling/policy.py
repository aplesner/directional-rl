"""One-step bandits with analytic REINFORCE ascent gradients."""
import math

import torch


class Policy:
    def __init__(self, seed, width, device):
        self.device = device
        self.rng = torch.Generator(device=device).manual_seed(seed)
        # -1 denotes the larger linear reference from the first study.
        self.dim, self.actions, self.batch = {
            0: (96, 16, 256), -1: (1024, 128, 4096)
        }.get(width, (64, 64, 256))
        self.width = width
        if width > 0:
            # A fixed nonlinear teacher. Keep all task randomness independent
            # of the student width, including action-sampling noise.
            self.teacher_in = self._normal(64, 16) / 8
            self.teacher_out = self._normal(16, 64) / 4
            init = torch.Generator(device=device).manual_seed(seed + 1_000_000)
            self.weights = [
                torch.randn(64, width, device=device, generator=init) / 8,
                torch.randn(width, 64, device=device, generator=init) * 0.2,
            ]
            self.scale = 1 / math.sqrt(width)
        else:
            # Preserve the exact RNG order and logits of the original pilot.
            self.teacher = self._normal(self.dim, 8) @ self._normal(8, self.actions)
            self.weights = [torch.zeros_like(self.teacher)]
        self.valid = self._normal(4096, self.dim)
        self.labels = self._labels(self.valid)

    def _normal(self, n, d):
        return torch.randn(n, d, device=self.device, generator=self.rng)

    @staticmethod
    def _features(pre):
        # Center a unit Gaussian's ReLU to reduce the common action bias.
        return pre.relu() - 1 / math.sqrt(2 * math.pi)

    def _labels(self, x):
        if self.width > 0:
            scores = self._features(x @ self.teacher_in) @ self.teacher_out
        else:
            scores = x @ self.teacher
        return scores.argmax(1, keepdim=True)

    def _forward(self, x):
        if self.width <= 0:
            return (x @ self.weights[0]).softmax(1), None, None
        pre = x @ self.weights[0]
        h = self._features(pre)
        logits = (h @ self.weights[1]) * self.scale
        return logits.softmax(1), pre, h

    @torch.no_grad()
    def gradients(self):
        x = self._normal(self.batch, self.dim)
        p, pre, h = self._forward(x)
        noise = torch.empty_like(p).exponential_(generator=self.rng)
        a = (p / noise).argmax(1, keepdim=True)
        r = (a == self._labels(x)).float()
        score = (-p).scatter_add_(1, a, torch.ones_like(r))
        delta = score * (r - 1 / self.actions)
        if self.width <= 0:
            return [x.T @ delta / self.batch]
        delta.mul_(self.scale / self.batch)
        back = (delta @ self.weights[1].T) * (pre > 0)
        return [x.T @ back, h.T @ delta]

    @torch.no_grad()
    def reward(self):
        p, _, _ = self._forward(self.valid)
        return p.gather(1, self.labels).mean()
