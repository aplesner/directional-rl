"""Small mathematical and paired trajectory checks for controls.py."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import controls
import analyze_controls
import study


def check_noise():
    a, b = torch.ones(96, 16), torch.full((96, 16), 3.)
    for kind in ("shared", "independent"):
        ra, rb = (torch.Generator().manual_seed(s) for s in (610, 611))
        for _ in range(2):
            x, y = controls.noisy_pair(a, b, 4, kind, ra, rb)
            # Undo each batch's own scaling. Shared noise has identical draws.
            u, v = (x - a).flatten(), ((y - b) / 3).flatten()
            if kind == "shared":
                torch.testing.assert_close(u, v)
            else:
                assert abs(torch.cosine_similarity(u, v, dim=0)) < .1
            assert abs(u.square().mean() - 16) < 2


def check_sparse():
    model = study.Policy(610, 0, "cpu")
    state = model.rng.get_state()
    expected = model.gradients()[0]
    clean_state = model.rng.get_state()
    # Integrate the Bernoulli mask exactly, replaying identical actions.
    # Of these 16 equally spaced draws exactly one is below 1/16.
    masked = []
    for i in range(16):
        model.rng.set_state(state)
        mask = torch.full((model.batch, 1), (i + .5) / 16)
        with patch.object(torch, "rand", return_value=mask):
            masked.append(controls.gradients(model, "sparse", None))
        assert torch.equal(clean_state, model.rng.get_state())
    assert not torch.equal(masked[0], masked[-1])
    torch.testing.assert_close(torch.stack(masked).mean(0), expected, atol=1e-7, rtol=1e-5)


def check_geometry():
    base = torch.tensor([[2., 1.], [1., 0.]])
    target = torch.tensor([[2., 4.], [1., 3.]])
    axis, tangent, angle = controls.turn(base, target)
    torch.testing.assert_close(controls.rotate(axis, tangent, angle, target.norm().item()), target)
    # Check angle independently of turn() and use a different reference radius.
    step = controls.rotate(axis, tangent, .21, 3.5).double().flatten()
    assert abs(step.norm() - 3.5) < 1e-6
    cosine = torch.cosine_similarity(step, base.double().flatten(), dim=0)
    assert abs(math.acos(cosine) - .21) < 1e-6
    axis, tangent, angle = controls.turn(base, base)
    assert angle == 0.
    torch.testing.assert_close(controls.rotate(axis, tangent, angle, base.norm().item()), base)


def check_pair():
    rows = {r["method"]: r for r in controls.experiment(610, "independent", 4, 64)}
    assert set(rows) == set(controls.ARMS)
    for arm in ("pooled", "shadow"):
        old = study.run(610, 0, arm, noise=4, period=64)
        assert rows[arm]["samples"] == old["samples"]
        assert rows[arm]["history"] == old["history"]
    for arm in ("trust", "uniform", "rank"):
        assert rows[arm]["history"][0] == rows["pooled"]["history"][0]
        assert rows[arm]["max_relative_norm_error"] < 1e-6
        assert rows[arm]["mean_turn_deg"] > 0
    for arm in ("uniform", "rank"):
        assert rows[arm]["max_angle_error_rad"] < 1e-6


def check_records():
    rows = list(analyze_controls.load().values())
    with TemporaryDirectory() as folder:
        path = Path(folder) / "broken.jsonl"

        def reject(records):
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
            try:
                analyze_controls.load(path)
            except AssertionError:
                return
            raise RuntimeError("Controls validator accepted damaged data")

        reject(rows[1:])
        reject(rows + rows[:1])
        for arm, field, value in (("shadow", "samples", 98304), ("pooled", "lr", .01),
                                  ("trust", "max_relative_norm_error", .1),
                                  ("online_rank", "max_relative_norm_error", .1),
                                  ("rank", "max_angle_error_rad", .5),
                                  ("uniform", "history", [1.] * 12)):
            i = next(i for i, row in enumerate(rows) if row["method"] == arm)
            reject(rows[:i] + [{**rows[i], field: value}] + rows[i + 1:])


if __name__ == "__main__":
    check_noise()
    check_sparse()
    check_geometry()
    check_pair()
    check_records()
    print("Noise sharing, sparse feedback, geometry, paired trajectories and data checks passed.")
