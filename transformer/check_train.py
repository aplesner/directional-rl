"""CPU checks of the addition task, the reward estimate and the policy gradient."""
from argparse import Namespace
from unittest.mock import patch

import torch

import train as T
import rolling


def number(x):
    return sum(x[:, i] * 10**(x.size(1) - 1 - i) for i in range(x.size(1)))


def check_problems():
    for heldout in (False, True):
        p, a = T.problems(20000, T.generator("cpu", 0), heldout)
        x, y = number(p[:, :3]), number(p[:, 4:7])
        assert torch.equal(x + y, number(a))
        assert (((1000*x + y) % 17 == 0) == heldout).all()


def tiny():
    """Briefly train on a handful of prompts so that sampled rewards are not all zero."""
    torch.manual_seed(0)
    model = T.GPT(64, 1)
    prompt, answer = T.problems(4, T.generator("cpu", 1))
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    while T.reward(model, (prompt, answer)) < .3:
        loss = -T.logprobs(model, prompt, answer).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return model, prompt, answer


def check_gradient(model, prompt, answer):
    n = 20000
    p, a = prompt.repeat_interleave(n, 0), answer.repeat_interleave(n, 0)
    chosen = T.sample(model, p, T.generator("cpu", 2))
    r = (chosen == a).all(1).float()
    assert abs(r.mean().item() - T.reward(model, (prompt, answer))) < .01
    r = r.view(-1, T.SAMPLES)
    advantage = (r - r.mean(1, keepdim=True)) * T.SAMPLES / (T.SAMPLES - 1)
    params = list(model.parameters())
    flat = lambda gs: torch.cat([g.flatten() for g in gs])
    estimate = flat(torch.autograd.grad((T.logprobs(model, p, chosen) * advantage.flatten()).mean(), params))
    exact = flat(torch.autograd.grad(T.logprobs(model, prompt, answer).exp().mean(), params))
    error = (estimate - exact).norm() / exact.norm()
    assert error < .1, error


def check_arms(model):
    args = Namespace(d=64, layers=1, steps=64, device="cpu")
    saved = dict(model=model.state_dict(), steps=0)
    runs = {arm: T.run(args, 0, arm, 1e-4, 64, saved) for arm in ("adam", "rolling", "length", "cap400")}
    # Enough prompts to earn some reward, otherwise every gradient is zero.
    # Checkpoint 1 closes the shared Adam warmup. Rules may differ only afterwards.
    assert len({tuple(r["history"][:2]) for r in runs.values()}) == 1
    assert len({r["history"][2] for r in runs.values()}) == 4
    assert runs["cap400"]["stats"][0][1] > runs["rolling"]["stats"][0][1] > 1


def check_solver_retry():
    # Force the first call to fail. The retry must find the same subspace, also for tiny values.
    m = torch.randn(300, 80, 8, generator=T.generator("cpu", 3))[..., 0] @ torch.diag(.8 ** torch.arange(80.))
    eigh = torch.linalg.eigh
    u, v = rolling.modes(m)
    for scale in (1, 1e-25, 0):
        calls = []

        def flaky(x):
            calls.append(1)
            if len(calls) == 1:
                raise torch.linalg.LinAlgError("forced")
            return eigh(x)

        with patch.object(torch.linalg, "eigh", flaky):
            a, b = rolling.modes(m * scale)
        assert len(calls) == 2 and a.isfinite().all() and b.isfinite().all()
        if scale == 1:
            overlap = ((a * u).sum(0) * (b * v).sum(0))
            assert (overlap > .999).all(), overlap


if __name__ == "__main__":
    torch.set_num_threads(2)
    check_problems()
    check_solver_retry()
    model, *task = tiny()
    check_gradient(model, *task)
    check_arms(model)
    print("Held-out split, reward, policy gradient and shared warmup and solver retry passed.")
