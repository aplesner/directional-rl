"""Validate the paired experiment and summarize seed-level contrasts."""
import json
import sys
import numpy as np

variants = ["trust", "early32", "early64", "early128", "carry", "gated"]
methods = ["adam"] + [v + s for v in variants for s in ("", "_norm")]
seeds = range(100, 112)
with open(sys.argv[1]) as f:
    rows = [json.loads(line) for line in f]
data = {(r["seed"], r["method"]): r for r in rows}
assert len(rows) == len(data) and set(data) == {(s, m) for s in seeds for m in methods}
device = rows[0]["device"]
blocks, lr = {"cpu": (12, .03), "cuda": (32, .01)}[device]
for r in rows:
    assert r["device"] == device and r["lr"] == lr
    assert len(r["probes"]) == (blocks - 1 if r["method"] == "adam" else 0)
    assert len(r["overlap"]) == (blocks - 2 if r["method"].startswith(("carry", "gated")) else 0)
    assert np.isfinite(r["overlap"]).all()


def array(method, key="history"):
    x = np.array([data[s, method][key] for s in seeds])
    assert np.isfinite(x).all()
    return x


h = {m: array(m) * 100 for m in methods}
for m in methods:
    assert h[m].shape == (12, blocks) and np.all((0 <= h[m]) & (h[m] <= 100))
    np.testing.assert_allclose(h[m][:, 0], h["adam"][:, 0], atol=1e-4)
for suffix in ("", "_norm"):
    for n in (32, 64, 128):
        k = 1 + n // 32
        np.testing.assert_allclose(h[f"early{n}{suffix}"][:, :k], h["trust"+suffix][:, :k], atol=1e-4)
    np.testing.assert_allclose(h["carry"+suffix][:, :2], h["trust"+suffix][:, :2], atol=1e-4)


def contrast(x):
    delta = x.mean()
    half = 2.201 * x.std(ddof=1) / np.sqrt(len(x))
    return f"{delta:+.3f} [{delta-half:+.3f}, {delta+half:+.3f}] {(x>0).sum()}/12"


print(device, "mean / final (%) and paired mean differences vs Adam (pp)")
for m in methods:
    print(f"{m:14} {h[m].mean():.3f} {h[m][:,-1].mean():.3f}", contrast((h[m]-h["adam"]).mean(1)))
print("Directional minus length control (pp), paired 95% t interval and wins")
for m in variants:
    print(m, contrast((h[m]-h[m+"_norm"]).mean(1)))
for m, ref in [("carry", "trust"), ("gated", "carry")]:
    print(m, "minus", ref, contrast((h[m]-h[ref]).mean(1)))
for i in [1, 2, 3]:
    print("trust minus norm at", (i+1)*32, contrast((h["trust"]-h["trust_norm"])[:,i]))
print("Mean squared overlap", array("carry", "overlap").mean())
p = array("adam", "probes")
assert p.shape == (12, blocks-1, 8)
np.testing.assert_allclose(p[:,:,4]*100, h["adam"][:,1:], atol=.0001)
print("sign / top / next (%), Adam, boost, matched increments and boost-minus-matched (bp)")
for stage, window in [("64", slice(0,1)), ("96–160", slice(1,4)), ("192+", slice(4,None))]:
    a = p[:,window].mean(1)
    print(stage, (a[:,:3].mean(0)*100).round(4),
          ((a[:,4:7]-a[:,3:4]).mean(0)*10000).round(3), contrast((a[:,5]-a[:,6])*10000))
print("After 32 boosted steps, direction minus length control (pp)")
for i in [1, 2, 3, 4, -1]:
    print((i+1)*32 if i>=0 else "final", contrast((h["early32"]-h["early32_norm"])[:,i]))
print("Probe by checkpoint: step, sign (%), energy (%), boost-minus-matched (bp)")
for i, a in enumerate(p.mean(0), 2):
    print(i*32, round(100*a[0],2), round(100*a[1],2), round(10000*(a[5]-a[6]),3))
