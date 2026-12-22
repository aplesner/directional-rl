"""Check timing, rolling-window membership, projections and policy gradients."""
import torch
from rolling import Layer, methods, modes, project, run

torch.manual_seed(3)
series = torch.randn(163, 24, 16)
for name in ["rolling", "current", "short", "current12", "stale", "reset"]:
    c = methods[name]
    layer = Layer(series[0], c)
    for i, g in enumerate(series):
        if i < 32:
            layer.update(i+1, g)
            continue
        if (i - 32) % c.refresh == 0:
            u, v = modes(layer.m)
        actual, _ = layer.estimate(i+1, g)
        layer.m.lerp_(g, .05)
        end = i + int(c.current)
        start = end - min(i, c.window) if not c.reset else i - i % 32
        past = series[start:end]
        if len(past):
            z = torch.einsum("tij,ik,jk->tk", past, u, v)
            expected = z.mean(0).relu() / (z.square().mean(0).sqrt() + 1e-12)
        else:
            expected = torch.zeros(8)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
for name in ["rolling", "current"]:
    a,b = [Layer(series[0], methods[name]) for _ in range(2)]
    for i,g in enumerate(series[:32]):
        a.update(i+1,g)
        b.update(i+1,g)
    ta,_ = a.estimate(33, series[32])
    tb,_ = b.estimate(33, -series[32])
    assert torch.equal(ta,tb) == (name == "rolling")
for shape in [(1024,128),(64,4096),(8192,64)]:
    w = torch.randn(*shape)
    u,v = modes(w)
    reference = torch.linalg.svdvals(w)[:8]
    torch.testing.assert_close(project(w,u,v), reference, atol=1e-3, rtol=1e-4)
    torch.testing.assert_close(u.T @ u, torch.eye(8), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(v.T @ v, torch.eye(8), atol=1e-4, rtol=1e-4)
for method in ("adam","legacy","rolling","length"):
    r = run(0, 100, method, .03, 384, "cpu")
    assert len(r["history"]) == 12
print("Window, timing and SVD checks passed")
import torch
from policy import Policy
torch.set_num_threads(1)
s=101
p=Policy(s,0,'cpu')
torch.manual_seed(s)
teacher=torch.randn(96,8) @ torch.randn(8,16)
xval=torch.randn(4096,96)
assert torch.equal(p.valid,xval)
assert torch.equal(p.labels,(xval@teacher).argmax(1,keepdim=True))
for i in range(10):
 x=torch.randn(256,96)
 probs=(x@p.weights[0]).softmax(1)
 a=(probs/torch.empty_like(probs).exponential_()).argmax(1,keepdim=True)
 r=(a==(x@teacher).argmax(1,keepdim=True)).float()
 score=(-probs).scatter_add_(1,a,torch.ones_like(r))
 g=x.T@(score*(r-1/16))/256
 assert torch.equal(p.gradients()[0],g)
 p.weights[0].add_(g)
 assert torch.equal(p.reward(),(xval@p.weights[0]).softmax(1).gather(1,p.labels).mean())
a=Policy(s,128,'cpu')
b=Policy(s,256,'cpu')
assert torch.equal(a.valid,b.valid) and torch.equal(a.labels,b.labels)
for p in (a,b):
 state=p.rng.get_state()
 manual=p.gradients()
 test_rng=torch.Generator().set_state(state)
 x=torch.randn(256,64,generator=test_rng)
 p.weights=[w.requires_grad_() for w in p.weights]
 probs,_,_=p._forward(x)
 acts=(probs/torch.empty_like(probs).exponential_(generator=test_rng)).argmax(1,keepdim=True)
 r=(acts==p._labels(x)).float()
 loss=((r-1/64)*probs.gather(1,acts).log()).mean()
 auto=torch.autograd.grad(loss,p.weights)
 for m,g in zip(manual,auto):
  torch.testing.assert_close(m,g,atol=1e-8,rtol=1e-5)
assert torch.equal(a.rng.get_state(),b.rng.get_state())
print('ok')

# Compare with the previous implementation in the repository when available.
from pathlib import Path
import json

prior = Path(__file__).resolve().parents[1] / "followup" / "cpu.jsonl"
if prior.exists():
    reference = {r["method"]:r for r in map(json.loads, prior.read_text().splitlines()) if r["seed"] == 100}
    for previous, name in [("adam", "adam"), ("trust", "legacy")]:
        result = run(0, 100, name, .03, 384, "cpu")
        gap = max(abs(a-b) for a,b in zip(reference[previous]["history"], result["history"], strict=True))
        print("Maximum absolute reward difference from the previous sweep", previous, gap)


# Both linear benchmarks need a teacher matching the configured input and output.
for width, dim, actions, batch in [(0, 96, 16, 256), (-1, 1024, 128, 4096)]:
    policy = Policy(500, width, "cpu")
    assert policy.batch == batch
    assert policy.teacher.shape == policy.weights[0].shape == (dim, actions)
    assert policy.gradients()[0].shape == (dim, actions)
    torch.testing.assert_close(policy.reward(), torch.tensor(1.0 / actions))
print("Linear benchmark shapes and initial rewards passed")
