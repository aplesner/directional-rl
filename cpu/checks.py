"""Small checks for causal trust, scheduled updates and paired randomness."""
from copy import copy
from unittest.mock import patch
import math
import statistics

import torch

import study
from study import Layer, Policy, disturb, multiplier, run, schedule


def check_streams():
    a = Policy(610, 0, "cpu")
    b = copy(a)
    b.rng = torch.Generator().manual_seed(2_000_610)
    assert a.weights is b.weights and a.teacher is b.teacher
    old = a.rng.get_state()
    aux = b.gradients()[0]
    assert torch.equal(old, a.rng.get_state())
    assert not torch.equal(aux, a.gradients()[0])


def check_shadow():
    # Replay the first ring wrap. Inspect which exact batches reach the score.
    b = Policy(610, 0, "cpu")
    b.rng = torch.Generator().manual_seed(2_000_610)
    history, seen = [], []
    original = Layer.update

    def audit(layer, step, g):
        if step > 32:
            expected = torch.stack(history[-128:]).roll((step-1) % 128 if step > 128 else 0, 0)
            assert torch.equal(layer.hist[:layer.filled], expected)
        b.weights = active.weights
        history.append(b.gradients()[0])
        seen.append(step)
        return original(layer, step, g)

    active = Policy(610, 0, "cpu")
    with patch.object(study, "Policy", return_value=active), patch.object(Layer, "update", audit):
        run(610, 0, "shadow")
    assert len(seen) == 384


def check_pooled_rule():
    # The boosted pooled arm must score past averages of both batches, never the current one.
    a = Policy(620, 0, "cpu")
    b = copy(a)
    b.rng = torch.Generator().manual_seed(2_000_620)
    active, seen, original = Policy(620, 0, "cpu"), [], Layer.update

    def audit(layer, step, g):
        a.weights = b.weights = active.weights
        expected = (a.gradients()[0] + b.gradients()[0]) * .5
        assert torch.equal(g, expected)
        if step == 100:
            assert torch.equal(layer.hist[:layer.filled], torch.stack(seen))
        seen.append(expected)
        return original(layer, step, g)

    with patch.object(study, "Policy", return_value=active), patch.object(Layer, "update", audit):
        boosted = run(620, 0, "pooled", config=study.methods["rolling"])
    assert len(seen) == 384
    plain = run(620, 0, "pooled")
    assert boosted["history"][0] == plain["history"][0]  # Shared 32-step warmup.
    assert boosted["history"][1] != plain["history"][1] and boosted["ratio"] > 1


def check_multipliers():
    factors = schedule(4096)
    for m in ("adaptive","cosine","flat","replay"):
        assert multiplier(m, 32, .5, factors) == 1
    assert multiplier("adaptive", 33, -.1, factors) == 1
    assert multiplier("adaptive", 33, .3, factors) == 1.3
    assert multiplier("adaptive", 33, .1, factors) == 1.2
    for m, target in [("cosine",1),("replay",statistics.mean(factors)),("flat",statistics.mean(factors))]:
        assert math.isclose(statistics.mean(multiplier(m,t,0,factors) for t in range(33,385)),target)


def check_noise():
    g = torch.ones(400, 400)
    rng = torch.Generator().manual_seed(610)
    assert torch.equal(disturb(g,0,rng),g)
    assert abs((disturb(g,4,rng)-g).norm().item()/g.norm().item()-4) < .05


if __name__ == "__main__":
    check_streams()
    check_shadow()
    check_pooled_rule()
    check_multipliers()
    check_noise()
    print("Independent streams, ring wrap, pooled trust, learning rates and noise scale passed.")
