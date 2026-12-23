"""Generate the shareable, offline report from the recorded experiment files."""

import argparse
import json
import sys
from html import escape
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
from cpu import analyze, analyze_noise, analyze_controls as controls
from transformer import analyze as scale


ROOT = Path(__file__).resolve().parent
INK, TEAL, ORANGE, PURPLE, BLUE = "#475370", "#00796d", "#c94823", "#835695", "#2168ad"


def records(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf-8").splitlines()]


def learning_curve(series, steps, *, difference=False, ceiling=None):
    """series contains (label, color, array of percent rewards by seed and step)."""
    last = max(steps)
    x = lambda t: 54 + 448 * (t - min(steps)) / (last - min(steps))
    if difference:
        assert series[0][2].shape == (12, 8)  # Paired Student t interval with 11 degrees of freedom.
        middle = series[0][2].mean(axis=0)
        error = 2.201 * series[0][2].std(axis=0, ddof=1) / np.sqrt(12)
        ticks = range(-5, 3)
    else:
        peak = max(values.mean(axis=0).max() for _, _, values in series)
        top = ceiling or max(10, int(np.ceil(peak / 10)) * 10)
        assert peak <= top
        ticks = np.linspace(0, top, 5 if top % 4 == 0 else 6)
    y = lambda val: 250 - 230 * (val - ticks[0]) / (ticks[-1] - ticks[0])
    xlabel = "Training step"
    suffix = " pp" if difference else "%"
    title = "Paired reward gap" if difference else "Average reward by checkpoint"
    paths = [f'<svg viewBox="0 0 530 300" role="img" aria-label="{title}">']
    for tick in ticks:
        ypos = y(tick)
        color = "#819287" if tick == 0 else "#dce3db"
        label = f"{tick:g}" + ("" if difference else "%")
        paths.append(f'<path d="M54 {ypos:.1f}H502" stroke="{color}"/>'
                     f'<text x="44" y="{ypos+5:.1f}" text-anchor="end">{label}</text>')
    indices = range(8) if len(steps) == 8 else [0] + [len(steps) * n // 4 - 1 for n in range(1, 5)]
    for index in indices:
        paths.append(f'<text x="{x(steps[index]):.1f}" y="274" text-anchor="middle">{steps[index]}</text>')
    paths.append(f'<text x="278" y="296" text-anchor="middle">{xlabel}</text>')

    def points(values):
        return [f"{x(t):.1f},{y(value):.1f}" for t, value in zip(steps, values, strict=True)]

    if difference:
        bounds = points(middle + error) + points(middle - error)[::-1]
        paths.append(f'<polygon fill="#fbe1d6" points="{" ".join(bounds)}"/>')
    for label, color, values in series:
        means = values.mean(axis=0)
        dash = 'stroke-dasharray="6 4"' if color == INK else ""
        paths.append(f'<polyline points="{" ".join(points(means))}" fill="none" stroke="{color}" '
                     f'stroke-width="3" stroke-linejoin="round" {dash}/>')
        for t, value in zip(steps, means, strict=True):
            paths.append(f'<circle cx="{x(t):.1f}" cy="{y(value):.1f}" r="2.7" fill="{color}">'
                         f'<title>{escape(label)} · step {t} · {value:.2f}{suffix}</title></circle>')
    if difference:
        for i in [1, 2, 4]:
            ypos = y(middle[i]) + (-12 if i == 1 else 28)
            paths.append(f'<text x="{x(steps[i]):.1f}" y="{ypos:.1f}" text-anchor="middle" '
                         f'style="fill:#ac391c;font-weight:700">{middle[i]:+.2f}</text>')
    return "".join(paths) + "</svg>"


def paired_bound(rows):
    extent = max(abs(delta).max() for _, _, delta in rows)
    return max(.1, round(float(f"{extent * 1.15:.2g}"), 4))


def paired_chart(rows, *, bound=None, left=160, seeds=analyze.SEEDS):
    """Plot paired differences. Related charts can share an axis limit."""
    bound = paired_bound(rows) if bound is None else bound
    center = (left + 444) / 2
    height = max(235, 52 * len(rows))  # Room for the seeds and the mean in each row.
    x = lambda val: center + (center - left) * val / bound
    summary = ", ".join(f"{name} {delta.mean():+.2f}" for name, _, delta in rows)
    paths = [f'<svg class="paired" viewBox="0 0 530 {height+71}" role="img" '
             f'aria-label="Paired mean gaps in percentage points. {escape(summary)}">']
    for tick in [-bound, 0, bound]:
        line = "#78948c" if tick == 0 else "#dce3db"
        paths.append(f'<path d="M{x(tick)} 15V{height+15}" stroke="{line}"/>'
                     f'<text x="{x(tick)}" y="{height+39}" text-anchor="middle">{tick:g}</text>')
    for i, (name, color, delta) in enumerate(rows):
        ypos = 15 + (i + .5) * height / len(rows)
        lo, hi = x(delta.min()), x(delta.max())
        if i:
            paths.append(f'<path d="M5 {15+i*height/len(rows):.1f}H525" stroke="#e9eee9"/>')
        paths.append(f'<text x="5" y="{ypos+5:.1f}">{escape(name)}</text>'
                     f'<line x1="{lo:.1f}" y1="{ypos+18:.1f}" x2="{hi:.1f}" y2="{ypos+18:.1f}" '
                     f'stroke="{color}" stroke-width="1.5" opacity=".6"/>')
        for i_seed, (seed, val) in enumerate(zip(seeds, delta, strict=True)):
            # Place the seed markers on separate lines above the mean.
            shift = i_seed * 24 / (len(delta) - 1) - 18
            paths.append(f'<circle cx="{x(val):.1f}" cy="{ypos+shift:.1f}" r="4" '
                         f'stroke="{color}" fill="white" stroke-width="1.8">'
                         f'<title>{escape(name)} · seed {seed} · {val:+.2f} pp</title></circle>')
        midpoint = x(delta.mean())
        paths.append(f'<path d="M{midpoint:.1f} {ypos+12:.1f}l6 6 -6 6 -6 -6Z" fill="{color}"/>'
                     f'<text x="525" y="{ypos+5:.1f}" text-anchor="end" '
                     f'style="fill:{color};font-weight:600">{delta.mean():+.2f}</text>')
    return "".join(paths) + f'<text x="{center}" y="{height+61}" text-anchor="middle">Percentage points</text></svg>'


def legend(series):
    return '<div class="legend">' + "".join(
        f'<span style="color:{color}">{escape(name)}</span>' for name, color, _ in series
    ) + "</div>"


def card(title, caption, chart):
    return f'<article class="card"><h3>{title}</h3><small>{caption}</small>{chart}</article>'


def rolling_table():
    out = '<div class="scroll"><table><thead><tr><th>Policy</th><th>Adam</th><th>Original</th><th>Rolling</th><th>Length only</th></tr></thead><tbody>'
    for width, label in [(-1, "131k linear"), (4096, "524k MLP"), (8192, "1.05M MLP")]:
        rows = records(f"rolling/cuda-{width}.jsonl")
        assert len(rows) == 136
        out += f"<tr><th>{label}</th>"
        for method in ["adam", "legacy", "rolling", "length"]:
            matched = [r for r in rows if r["method"] == method]
            assert sorted(r["seed"] for r in matched) == list(range(500, 508))
            out += f'<td>{np.mean([r["history"] for r in matched]):.2%}</td>'
        out += "</tr>"
    return out + "</tbody></table></div>"


def cpu_runs():
    runs = analyze.load(ROOT / "cpu/results.jsonl")
    groups = {}
    for key in analyze.SETTINGS:
        methods = analyze.NEURAL if key[0] else analyze.NOISE
        curves, times = {}, {}
        for method in methods:
            rows = [runs[key + (method, seed)] for seed in analyze.SEEDS]
            curves[method] = np.array([r["history"] for r in rows]) * 100
            times[method] = np.mean([r["seconds"] for r in rows])
        groups[key] = (curves, times)
    return groups


def point_text(value):
    return f"{value:+.2f}".replace("-", "−")


def neural_panel(group, study):
    curves, times = group
    if study == "trust":
        methods = [
            ("adam", "Adam", INK), ("rolling", "Shared history", ORANGE),
            ("pooled", "Pooled Adam", PURPLE), ("shadow", "Independent", TEAL),
            ("shadow_length", "Length only", BLUE),
        ]
        focus = "shadow"
        title = "Each alternative minus independent"
    else:
        methods = [
            ("adam", "Adam", INK), ("cosine", "Cosine", ORANGE),
            ("replay", "Replay", PURPLE), ("flat", "Constant", BLUE),
            ("adaptive", "Adaptive", TEAL),
        ]
        focus = "adaptive"
        title = "Adaptive minus each alternative"
    series = [(name, color, curves[method]) for method, name, color in methods]
    sign = -1 if study == "trust" else 1
    comparisons = [(name, color, sign * (curves[focus] - curves[method]).mean(axis=1))
                   for method, name, color in methods if method != focus]
    out = legend(series) + '<div class="grid">'
    out += card("Learning curves", "Expected reward on held-out contexts",
                learning_curve(series, list(range(32, 385, 32))))
    out += card(title, "Mean across checkpoints · ○ per seed · ◆ average",
                paired_chart(comparisons))
    out += """</div><div class="scroll"><table><thead><tr><th>Method</th><th>Mean</th><th>Final</th>
<th>Seconds</th><th>Beats Adam</th></tr></thead><tbody>"""
    for method, name, _ in methods:
        curve = curves[method]
        wins = (curve.mean(1) > curves["adam"].mean(1)).sum()
        wins_text = f"{wins}/3" if method != "adam" else "—"
        out += (f'<tr><th>{name}</th><td>{curve.mean():.2f}%</td><td>{curve[:, -1].mean():.2f}%</td>'
                f'<td>{times[method]:.2f}</td><td>{wins_text}</td></tr>')
    return out + "</tbody></table></div>"


def width_switch(groups, study):
    """Native radio inputs keep every view usable offline without scripts."""
    out = (f'<div class="selector"><input type="radio" name="{study}" id="{study}-a" checked>'
           f'<input type="radio" name="{study}" id="{study}-b">'
           f'<div class="row"><div class="switch"><label for="{study}-a">524k weights</label>'
           f'<label for="{study}-b">1.05M weights</label></div>'
           '<small>64 actions · 384 updates</small></div>')
    for tag, width in [("a", 4096), ("b", 8192)]:
        out += (f'<div class="panel panel-{tag}"><div class="print-only">{width * 128:,} weights</div>'
                f'{neural_panel(groups[width, 0, 0], study)}</div>')
    return out + "</div>"


def noise_charts(groups):
    panels = []
    for period, title in [(0, "Fixed teacher"), (64, "New teacher every 64 steps")]:
        rows = []
        for level in (0, 1, 4):
            curves, _ = groups[0, level, period]
            delta = (curves["shadow"] - curves["shadow_length"]).mean(axis=1)
            rows.append((f"{level}×", TEAL if delta.mean() > 0 else ORANGE, delta))
        panels.append((title, rows))
    bound = max(paired_bound(rows) for _, rows in panels)
    return '<div class="grid">' + "".join(
        card(title, "Independent minus length only · by noise level",
             paired_chart(rows, bound=bound, left=58))
        for title, rows in panels
    ) + "</div>"


def noise_table(groups):
    alternatives = [("rolling", "Shared"), ("shadow", "Independent"),
                    ("shadow_length", "Length only"), ("adaptive", "Adaptive")]
    out = '<table class="noise"><thead><tr><th>Teacher</th><th>Noise</th><th>Adam</th>'
    out += "".join(f"<th>{label}</th>" for _, label in alternatives) + "</tr></thead><tbody>"
    for period, label in [(0, "Fixed"), (64, "Changing")]:
        for level in (0, 1, 4):
            curves, _ = groups[0, level, period]
            out += (f'<tr><th>{label}</th><td data-label="Noise">{level}×</td>'
                    f'<td data-label="Adam">{curves["adam"].mean():.2f}%</td>')
            for method, name in alternatives:
                delta = (curves[method] - curves["adam"]).mean(axis=1)
                wins = (delta > 0).sum()
                opacity = min(.30, abs(delta.mean()) * .08)
                rgb = "0,121,109" if delta.mean() > 0 else "206,72,37"
                out += (f'<td data-label="{name}" style="background:rgba({rgb},{opacity:.2f})" '
                        f'title="{wins} of 3 seeds ahead of Adam">{point_text(delta.mean())}</td>')
            out += "</tr>"
    return out + "</tbody></table>"


def controls_section():
    data = controls.load()

    def gap(c, m="pooled", ref="shadow"):
        return np.array(controls.deltas(data, c, m, ref))

    def panel(period):
        out = []
        for kind, title in [("independent", "Independent noise draws"), ("shared", "One shared noise draw")]:
            c = kind, 4, period
            series = [(name, color, np.array(controls.curves(data, c, m)))
                      for m, name, color in [("shadow", "Split scoring", INK), ("pooled", "Pooled Adam", TEAL)]]
            out.append(card(title, f"Pooled minus split · {point_text(gap(c).mean())} points",
                            learning_curve(series, list(range(32, 385, 32)), ceiling=60 if not period else 25)))
        table = []
        for (kind, n), label in zip(controls.CASES, ("None added", "1× independent", "4× independent",
                                                      "1× shared", "4× shared", "Sparse successes"), strict=True):
            c = kind, n, period
            pooled, split = (np.mean(controls.curves(data, c, m)) for m in ("pooled", "shadow"))
            delta = gap(c)
            final = np.mean(controls.deltas(data, c, "pooled", "shadow", slice(-1, None)))
            table.append(f'<tr><th>{label}</th><td data-label="Pooled">{pooled:.2f}%</td>'
                         f'<td data-label="Split">{split:.2f}%</td>'
                         f'<td data-label="Mean gap"><strong>{point_text(delta.mean())}</strong></td>'
                         f'<td data-label="Final gap">{point_text(final)}</td>'
                         f'<td data-label="Wins">{sum(delta > 0)}/3</td></tr>')
        return (legend(series) + '<div class="grid">' + "".join(out) + '</div>'
                '<div class="scroll"><table><thead><tr><th>Noise or feedback</th><th>Pooled</th>'
                '<th>Split</th><th>Mean gap</th><th>Final gap</th><th>Pool wins</th></tr></thead><tbody>'
                + "".join(table) + '</tbody></table></div>')

    matched, online = [], []
    for c, name in zip(controls.STRESS, ("4× independent", "4× shared", "Sparse rewards"), strict=True):
        matched.append((name, TEAL, gap(c, "trust", "rank")))
        online.append((name, BLUE, gap(c, "online_trust", "online_rank")))
    limit = max(paired_bound(matched), paired_bound(online))
    fixed, shared, sparse = controls.STRESS
    return f"""
<header><span>Directional RL &nbsp; / &nbsp; CPU comparison</span><span>23 Dec 2026 · 3 paired seeds</span></header>
<h1>What made pooling work?</h1>
<p class="intro">Using both batches to train Adam beat using the second to score directions.
At high noise with a fixed target, the lead fell from <strong>{gap(fixed).mean():.2f} to {gap(shared).mean():.2f} percentage points</strong>
when the two batches shared a noise draw.</p>
<nav><a href="#pool">Learning curves</a><a href="#turns">Direction controls</a>
<a href="#literature">Prior work</a><a href="#scale">Transformer audit</a><a href="#feedback">Earlier studies ↓</a></nav>

<section id="pool"><div class="unit">Paired CPU runs &nbsp; / &nbsp; 16 actions</div>
<h2>Two batches, two ways to spend them</h2>
<p>Each step samples two batches of 256 actions. <strong>Pooled Adam</strong> trains on their average gradient.
<strong>Split scoring</strong> trains on the first batch and uses the second batch’s history to amplify selected components by up to 25%.
Both use a learning rate of 0.03. The curves show expected reward at 4× added gradient noise.</p>
<div class="selector"><input type="radio" name="target" id="target-a" checked>
<input type="radio" name="target" id="target-b">
<div class="row"><div class="switch"><label for="target-a">Fixed target</label><label for="target-b">New target every 64 steps</label></div>
<small>512 actions per step · 384 steps</small></div>
<div class="panel panel-a"><div class="print-only">Fixed target</div>{panel(0)}</div>
<div class="panel panel-b"><div class="print-only">Changing target</div>{panel(64)}</div>
</div>
<p class="note">Gaps are pooled minus split in percentage points before rounding. Means give equal weight to all 12 checkpoints.
Final uses step 384. Each evaluation averages the chance of a correct action on 4,096 validation contexts.
We reused seeds 610–612. The 36 original runs matched their archived curves exactly.</p>
<p class="highlight"><strong>Why the difference?</strong> Pooling averages independent perturbations as well as action samples.
Sharing a Gaussian draw keeps each batch’s noise scale but removes much of that cancellation.
The batches still sample actions separately. In the split rule, sharing also correlates training and scoring noise.</p>
<p class="note">The noise level multiplies each raw gradient’s norm to set the RMS size of its Gaussian perturbation.
Sparse feedback instead keeps one in 16 successes on average, weighted by 16 to preserve expected reward. Evaluation always uses the true answer.</p>
</section>
<section id="turns"><div class="unit">Direction controls &nbsp; / &nbsp; Fixed target</div>
<h2>Does the history score earn its keep?</h2>
<p>Now all methods train on both batches. <strong>Trust</strong> scores the top eight directions of past momentum using up to 128 previous gradients.
<strong>Rank</strong> simply gives the largest singular mode the largest weight, tapering from 1 to ⅛. Trust can amplify a component by up to 4× before rescaling.</p>
<p>First we replayed pooled Adam’s step lengths. For the rank control we also replayed the trust rule’s angle away from its own Adam step.
This tests which way to turn. In the follow-up, each method chose its own angle and kept its own Adam step length.</p>
<div class="grid">{card("Matched lengths and angles", "Trust minus rank · offline diagnostic",
                       paired_chart(matched, bound=limit, left=160))}
{card("Each method runs on its own", "Trust minus rank · exploratory follow-up",
      paired_chart(online, bound=limit, left=160))}</div>
<p class="note">Circles show individual seeds. Diamonds show their mean. Positive values favor trust. All 198 CPU trajectories use the same three seeds.</p>
<p class="highlight">With independent 4× noise and matched lengths, trust gained <strong>{point_text(gap(fixed,"trust","pooled").mean())} points</strong>
over pooled Adam. Simple rank weights gained <strong>{point_text(gap(fixed,"rank","pooled").mean())}</strong>.
At 1× noise, trust beat rank by {gap(("independent",1,0),"trust","rank").mean():.2f} points.</p>
<p>With sparse rewards, trust beat rank by {gap(sparse,"online_trust","online_rank").mean():.2f} points when each chose its own angle.
That lead disappeared when the angles were matched. The follow-up also changes the length schedule.
These exploratory comparisons leave the better rule unsettled.</p>
<a href="https://github.com/aplesner/directional-rl/blob/main/cpu/CONTROLS.md">Paired results, controls and reproduction instructions ↗</a></section>
<section id="literature"><div class="unit">Related work</div>
<h2>What has already been tested?</h2>
<p><a href="https://www.preprints.org/manuscript/202608.2150">EchoMuon</a> already scores singular directions with slower momentum and checks the effect of step size.
<a href="https://proceedings.mlr.press/v306/qi26c.html">Qi et al.</a> compare spectral transforms of momentum and Adam-like updates.
For RL with verifiable rewards, <a href="https://arxiv.org/abs/2605.19282">Pion</a> suppresses weak modes and
<a href="https://arxiv.org/abs/2610.16533">Ares</a> adapts the update rank.</p>
<p class="note">Our contribution is a controlled comparison of noise sharing, step length and turn angle on a synthetic policy.
We have no head-to-head evidence against these methods or evidence of a language-model speedup.
<a href="https://github.com/aplesner/directional-rl/blob/main/RELATED_WORK.md">Literature review ↗</a></p></section>
"""


def scaling_section():
    index = scale.load(ROOT / "transformer/results.jsonl")
    fresh = scale.load_confirmation(ROOT / "transformer/confirm.jsonl")

    def tuned(d, batch, arm):
        return np.array(scale.score(index, d, batch, arm, scale.pick(index, d, batch, arm), scale.EVAL))

    settings = [(256, 64, "3.2M · 64"), (256, 512, "3.2M · 512"), (512, 64, "12.6M · 64"), (512, 512, "12.6M · 512")]
    large = [(name, ORANGE, tuned(d, b, "cap400") - tuned(d, b, "length400")) for d, b, name in settings]
    mean = lambda d, arm: np.array([100 * np.mean(fresh[d, arm, s][1:]) for s in scale.FRESH])
    checks = [(f"{size} · {name}", color, mean(d, "rolling") - mean(d, ref))
              for d, size in ((512, "12.6M"), (256, "3.2M"))
              for ref, name, color in (("adam", "vs Adam", INK), ("length", "vs length", BLUE))]
    big = scale.load_large(ROOT / "transformer/large.jsonl")
    best = {arm: scale.large_pick(big, arm) for arm in ("adam", "rolling", "length")}
    top = {arm: np.array(scale.large_score(big, arm, best[arm])) for arm in best}
    checks = [("50M · vs Adam", INK, top["rolling"] - top["adam"]),
              ("50M · vs length", BLUE, top["rolling"] - top["length"])] + checks
    rate_rows = ""
    for lr in scale.LARGE_RATES:
        cells = "".join(f"<td>{'<strong>' * (lr == best[arm])}{np.mean(scale.large_score(big, arm, lr)):.2f}%{'</strong>' * (lr == best[arm])}</td>"
                        for arm in best)
        rate_rows += f"<tr><th>{lr * 1e5:g} × 10⁻⁵</th>{cells}</tr>"
    longer = scale.interval(scale.large_score(big, "length400", 1e-5), scale.large_score(big, "adam", 1e-5))[0]
    rows = ""
    for d, b, name in settings:
        base = tuned(d, b, "adam")
        rows += f'<tr><th>{name}</th><td>{base.mean():.2f}%</td>' + "".join(
            f"<td>{point_text((tuned(d, b, arm) - base).mean())}</td>"
            for arm in ("rolling", "length", "stale", "legacy", "cap400")) + "</tr>"
    first = (tuned(512, 512, "rolling") - tuned(512, 512, "adam")).mean()
    return f"""
<section id="scale"><div class="unit">02 &nbsp; / &nbsp; Scaling up</div>
<h2>Transformer results depend on rate and horizon</h2>
<p>Three small transformers learn three-digit addition. We pretrain each to at least 20% expected reward on validation problems, then run 512 RL updates in which
it samples a four-digit answer and earns one only if every digit is right. Each prompt gets eight sampled answers.</p>
<p class="highlight">At 12.6M weights and 512 samples, the 1.25× boost first beat Adam by <strong>{point_text(first)} points</strong> on three seeds.
On eight new seeds, in a test fixed in advance, it scored <strong>{point_text(checks[2][2].mean())}</strong> against Adam and
<strong>{point_text(checks[3][2].mean())}</strong> against matching its step length.
At 50M weights and the selected learning rate it trailed Adam by <strong>{-checks[0][2].mean():.2f} points</strong> and lost on all eight seeds.</p>
<div class="grid">{card("Eight-seed comparisons · 1.25× boost", "Seeds 20–27, 512 samples · ○ per seed · ◆ average", paired_chart(checks, left=175, seeds=scale.FRESH))}
{card("4× boost minus its length control", "By model and samples per update · three seeds", paired_chart(large, left=140, seeds=scale.EVAL))}</div>
<div class="scroll"><table><thead><tr><th>Model · samples</th><th>Adam</th><th>1.25×</th><th>1.25× length only</th><th>SVD every 32</th><th>Original</th><th>4×</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<p class="note">Differences from Adam in percentage points, from the first sweep with three seeds and a tuned rate per method.
Mean reward averages 16 checkpoints. The same 4,096 validation draws informed pretraining stopping, rate selection and evaluation.
The 4× boost lost to its length control in all four tuned means. With 512 samples it led on final reward by 1.26 and 0.49 points.</p>
<h3>At 50M weights, the gap opened late</h3>
<p>At the lowest rate the 1.25× boost beat Adam by {point_text(np.mean(scale.large_score(big, "rolling", 1e-5)) - np.mean(scale.large_score(big, "adam", 1e-5)))} points,
but longer steps in Adam’s own direction gained {point_text(longer)}. So we tried two rates in between. Adam improved more than the boost did, and both gains disappeared.</p>
<div class="scroll"><table><thead><tr><th>Learning rate</th><th>Adam</th><th>1.25×</th><th>1.25× length only</th></tr></thead>
<tbody>{rate_rows}</tbody></table></div>
<p class="note">Mean reward on seeds 20–27. Bold marks the rate each method selected on seeds 10–12. At 1.5 × 10⁻⁵ the gap was −0.08 points.
At 2 × 10⁻⁵ the boost tied Adam to two decimals over the first eight checkpoints and trailed by 2.17 over the last eight.
We had already seen seeds 20–27 at the lowest and highest rates before adding the middle two.</p></section>
"""


def boost_section():
    index = analyze_noise.load(ROOT / "cpu/noise.jsonl")

    def tuned(noise, arm, study="boost"):
        c = study, noise, 0
        return np.array(analyze_noise.score(index, c, arm, analyze_noise.pick(index, c, arm), analyze_noise.EVAL))

    cap = [(f"{n}× noise", TEAL if n else ORANGE, tuned(n, "cap400") - tuned(n, "length400")) for n in (0, 1, 4)]
    cap.append(("524k network", ORANGE, tuned(10, "cap400", "boost4096") - tuned(10, "length400", "boost4096")))
    ranks = analyze_noise.load_ranks(ROOT / "cpu/rank.jsonl")
    rank_rows = [(f"Rank {k}", TEAL, np.array(ranks[k]["cap400"]) - np.array(ranks[k]["adam"])) for k in ranks]
    rows = ""
    for noise in (0, 1, 4):
        rows += f"<tr><th>{noise}×</th>"
        for prefix, base in (("", "adam"), ("pooled_", "pooled")):
            ref = tuned(noise, base)
            rows += f"<td>{ref.mean():.2f}%</td>" + "".join(
                f"<td>{point_text((tuned(noise, prefix + arm) - ref).mean())}</td>" for arm in ("rolling", "cap200", "cap400"))
        rows += "</tr>"
    gain, control = (tuned(4, "cap400") - tuned(4, "adam")).mean(), cap[2][2].mean()
    return f"""
<section id="boost"><div class="unit">03 &nbsp; / &nbsp; Boost size and noise</div>
<h2>A large boost helped on one noisy linear task</h2>
<p>We tuned the learning rate separately for every method and noise level on a 16-action linear policy with a fixed target.
The network row uses a 524k-weight policy at 10× noise.</p>
<p class="highlight">At 4× noise, the 4× boost beat Adam by <strong>{point_text(gain)} points</strong> and its length control by
<strong>{point_text(control)}</strong>. On the network it lost to both.</p>
<div class="grid">{card("4× boost minus its length control", "By noise level · ○ per seed · ◆ average", paired_chart(cap, left=140))}
{card("4× boost minus Adam at 4× noise", "By rank of the linear teacher · 16 is full rank", paired_chart(rank_rows, left=100))}</div>
<div class="scroll"><table><thead><tr><th>Noise</th><th>Adam</th><th>1.25×</th><th>2×</th><th>4×</th><th>Pooled Adam</th><th>1.25×</th><th>2×</th><th>4×</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<p class="note">The left half uses 256 samples per update. The right half trains on both batches and compares with pooled Adam.
Boost columns give differences in percentage points. With tuned rates and a fixed target, training on the second batch
beat using it to score directions by 7 to 11 points on the finer rate grid. The original comparison above holds the rate fixed.
Length controls here match a proposal on their own path. Varying teacher rank changes the task and can also change the frequencies of winning actions.</p></section>
"""


FEEDBACK = """
<section id="feedback"><div class="unit">01 &nbsp; / &nbsp; The feedback</div>
<h2>What each suggestion changed</h2>
<div class="scroll"><table class="feedback"><thead><tr><th>Suggestion</th><th>What we found</th></tr></thead><tbody>
<tr><th>The boost is too big</th><td><strong>The metric matters.</strong> At the selected rates, 4× boosts trailed length controls on mean reward in the neural comparisons. Under heavy noise a 4× boost helped on the linear policy.</td></tr>
<tr><th>The trust window is too short</th><td><strong>Little effect.</strong> 128 steps beat 12 slightly on the linear tasks. Going to 256 or 384 changed reward by under 0.1 points on the linear policy and had mixed effects on transformers.</td></tr>
<tr><th>Trust includes the current batch</th><td><strong>Right about the metric.</strong> It inflated apparent predictiveness by 24 to 34 points with a 12-step window. Removing it had no consistent effect on reward.</td></tr>
<tr><th>Keep a rolling window</th><td><strong>No clear effect alone.</strong> Keeping history instead of clearing it at each 32-step refresh changed reward by at most 0.2 points.</td></tr>
<tr><th>Refresh the SVD every step</th><td><strong>Depends on the task.</strong> It gained 0.1 to 0.3 points on the small linear policy with mixed results on neural policies and higher cost.</td></tr>
<tr><th>The scale is too small</th><td><strong>We went from 1,536 to 50M weights.</strong> The task, pretraining and noise source changed too. The experiments cannot isolate the effect of size.</td></tr>
</tbody></table></div></section>
"""


def new_report(groups):
    neural = [groups[w, 0, 0][0] for w in (4096, 8192)]

    def paired(first, second):
        return " and ".join(point_text((d[first] - d[second]).mean()) for d in neural)

    def direction(level, period):
        curves, _ = groups[0, level, period]
        return point_text((curves["shadow"] - curves["shadow_length"]).mean())

    equal_actions = " and ".join(point_text((d["pooled"][:, 5] - d["adam"][:, -1]).mean())
                                 for d in neural)
    return f"""
{controls_section()}
<nav><a href="#feedback">01 &nbsp; Feedback</a><a href="#scale">02 &nbsp; Scaling up</a><a href="#boost">03 &nbsp; Boost size</a>
<a href="#trust">04 &nbsp; Independent trust</a><a href="#rates">05 &nbsp; Step size</a>
<a href="#noise">06 &nbsp; Noise</a><a href="#prior">Earlier results ↓</a></nav>
{FEEDBACK}{scaling_section()}{boost_section()}
<section id="trust"><div class="unit">04 &nbsp; / &nbsp; Independent trust</div>
<h2>Training on both batches worked better</h2>
<p>After 32 steps, we extract eight directions from Adam’s previous momentum matrix in each layer. We increase the step along those directions by up to 25%.
Trust measures consistency over up to 128 previous batches. The shared rule estimates trust from the training batches.
The independent rule scores its directions using a second stream of samples drawn from the same evolving policy.</p>
<p class="highlight">At 512 samples per step, <strong>pooled Adam minus independent scoring</strong> averaged
<strong>{paired("pooled","shadow")} points</strong> on the smaller and larger policies, respectively.
Pooling won on every seed at both sizes. Independent scoring changed mean reward by
{paired("shadow","rolling")} points against shared history, which used only 256 samples per step.</p>
{width_switch(groups, "trust")}
<p class="note">Pooled Adam trains on all 512 samples. Independent scoring uses 256 for training and 256 for scoring. The length control uses the same split and
matches each proposed matrix update’s length on its own trajectory while keeping Adam’s direction.
Seconds include evaluation and can vary by worker. Wins compare mean reward within each seed.</p>
<p class="note"><strong>Does pooling beat ordinary Adam at equal sample count?</strong>
After 98,304 actions, pooled Adam had taken 192 steps and ordinary Adam had taken 384.
The reward gaps at that checkpoint were {equal_actions} points, with no consistent winner.</p></section>

<section id="rates"><div class="unit">05 &nbsp; / &nbsp; Step size</div>
<h2>Cosine decay kept pace with adaptive step sizes</h2>
<p>All four alternatives use plain Adam for 32 steps and then change the learning rate without computing singular vectors.
Adaptive increases the rate by up to 30% based on a running average of past cosine similarities between each gradient and prior momentum.
Cosine decays from 1.30× to 0.70×. Replay uses a fixed schedule from the earlier GPU length control with a 2× cap.
Constant uses the mean of that schedule.</p>
<p class="highlight">Adaptive minus cosine averaged <strong>{paired("adaptive","cosine")} points</strong>
on the smaller and larger policies. Adaptive gained {paired("adaptive","adam")} points over Adam on mean reward,
with no clear gain at the final checkpoint.</p>
{width_switch(groups, "rates")}
<p class="note">All methods here use 256 samples per step and share the first comparison’s Adam baseline.
At the same average multiplier, replay minus constant yielded {paired("replay","flat")} points.</p></section>

<section id="noise"><div class="unit">06 &nbsp; / &nbsp; Controlled noise</div>
<h2>Direction helped more when the target stayed fixed</h2>
<p>A 16-action linear policy learns from one teacher throughout or switches teachers after every 64th step, immediately after evaluation.
Noise levels give the root mean square magnitude of added Gaussian noise relative to the raw gradient norm.
At 0×, ordinary sampling noise remains. The second stream receives an independent noise draw.</p>
<p class="highlight">Against length matching, the directional boost gained
<strong>{direction(0,0)}, {direction(1,0)} and {direction(4,0)} points</strong> at 0×, 1× and 4× noise with a fixed teacher.
With a changing teacher, each difference was below 0.04 points, including
<strong>{direction(4,64)} points</strong> at 4× noise.</p>
<p class="note">Both methods below draw 512 samples per step. Positive gaps favor the directional boost.
Each circle marks a seed and each diamond marks the three-seed mean.</p>
{noise_charts(groups)}
<h3>How the alternatives compare with Adam</h3>
<p class="note">Adam shows mean reward. Each colored cell gives the difference from Adam in percentage points.
Positive values favor the alternative. Hover over a cell for the number of paired wins.</p>
{noise_table(groups)}
<p class="note">The 128-step history can include gradients from previous teachers. All six conditions reuse seeds.
See the <a href="#pool">fixed-rate pooling comparison</a> and the <a href="#boost">separate tuning study</a>.</p></section>

<section id="prior"><div class="unit">Earlier results &nbsp; / &nbsp; 408 GPU runs</div>
<h2>Why we tested smaller steps</h2>
<p>The original boost capped each selected component at 4×. The revision reduced the cap to 1.25×, kept a rolling history,
excluded the current batch and refreshed directions every step. Across 17 variants, we highlight four. The revision beat the original on every seed at all three sizes.
Plain Adam still earned a higher mean reward on all three tasks.</p>
{rolling_table()}
<p class="note">Eight paired seeds per configuration. Reward is averaged across checkpoints.
The neural policies (MLPs) share the same task. The linear model has a different teacher, action count and training budget.
The revised implementation took 7.6–10.5 times as long as Adam, including evaluation and diagnostics.</p></section>
"""


def followup_data(task):
    rows = records(f"followup/{task}.jsonl")
    assert len(rows) == 156
    keyed = {(r["method"], r["seed"]): r["history"] for r in rows}
    return {m: np.array([keyed[m, s] for s in range(100, 112)]) * 100
            for m in {r["method"] for r in rows}}


def followup_table(curves):
    out = """<table><thead><tr><th>Boost rule</th><th>Boost</th><th>Length only</th><th>Gap (pp)</th>
</tr></thead><tbody>"""
    for mode, name in [("trust", "Continuous"), ("early32", "32 updates"), ("early64", "64 updates"),
                       ("early128", "128 updates"), ("carry", "Carry trust"), ("gated", "Carry + gate")]:
        boost, control = curves[mode], curves[mode + "_norm"]
        assert ((boost - control).mean(1) < 0).all()
        out += (f'<tr><th>{name}</th><td>{boost.mean():.2f}%</td><td>{control.mean():.2f}%</td>'
                f'<td>{point_text((boost - control).mean())}</td></tr>')
    return out + f'</tbody></table><small>Plain Adam averaged {curves["adam"].mean():.2f}%.</small>'


def followup_report():
    gpu = followup_data("gpu")
    steps = list(range(32, 257, 32))
    early = [("Adam", INK, gpu["adam"][:, :8]), ("Length control", TEAL, gpu["early32_norm"][:, :8]),
             ("Directional boost", ORANGE, gpu["early32"][:, :8])]
    gap = [("Gap", ORANGE, early[2][2] - early[1][2])]
    first = card("Learning curves · 128 actions", "Expected reward on held-out contexts",
                 learning_curve(early, steps))
    second = card("Boost minus length control", "Percentage points · shaded paired 95% interval",
                  learning_curve(gap, steps, difference=True))
    out = f"""
<details class="earlier">
<summary>The early lead fades · 312 earlier runs · 12 paired seeds</summary>
<section><h2>What happens when the boost stops?</h2>
<p>Boosting persistent gradient directions helped on all 12 seeds at step 64 in a 128-action bandit.
Even after we switched back to Adam, the lead became a deficit by step 96.</p>
<p>All policies start with 32 Adam updates. For steps 33–64, one policy amplifies parts of its update along
eight directions identified from past gradients. A control keeps Adam’s direction and matches the proposed
step length on its own trajectory. Both resume ordinary Adam at step 65.</p>
{legend(early)}<div class="grid">{first}{second}</div>
<p class="highlight">The gap went from <strong>+1.33 points</strong> at step 64 to <strong>−1.53 points</strong>
at step 96. By step 1,024, the boosted policy still trailed on every seed.
Both policies kept their weights and optimizer state after the switch.</p></section>
<section class="selector"><input type="radio" name="task" id="large" checked>
<input type="radio" name="task" id="small">
<div class="row"><h2>Does carrying trust help?</h2>
<div class="switch"><label for="large">128 actions</label><label for="small">16 actions</label></div></div>
<p>We carried trust scores across changes in the leading directions and tested a gate that reduces
the boost as the gradient weakens. <strong>Every directional variant trailed its own length control</strong>
on average reward over training, on all 12 seeds in both tasks.</p>
{legend(early)}"""
    for curves, panel, actions in [(gpu, "a", 128), (followup_data("cpu"), "b", 16)]:
        series = [("Adam", INK, curves["adam"]), ("Length control", TEAL, curves["trust_norm"]),
                  ("Directional boost", ORANGE, curves["trust"])]
        steps = list(range(32, series[0][2].shape[1] * 32 + 1, 32))
        out += f'<div class="grid panel-{panel}">'
        out += card(f"Continuous boost · {actions} actions", "Mean expected reward across seeds",
                    learning_curve(series, steps))
        out += card("Mean reward across checkpoints", "Each row uses its own length control.",
                    followup_table(curves))
        out += "</div>"
    return out + """
<p class="note">On the 128-action task, the gate recovered 1.82 points over carrying trust alone.
Its average reward still fell 2.36 points below Adam’s.</p></section>
<section><h2>A good next step can still lead to a worse run</h2>
<p>On the 128-action Adam trajectory, the eight leading directions from step 32 captured
<strong>18.94%</strong> of the squared norm of the sum of the next 32 gradients, compared with 0.29%
for directions 9–16. At step 96, a single boost from Adam’s weights still beat its length control by
0.15 points. The policy boosted earlier had already fallen behind.</p>
<p>The experiment leaves open whether the longer-term cost comes from the changed weights, Adam’s
accumulated moments or the actions sampled along the way.</p>
<p class="note">Rates were fixed from a separate sweep. Intervals use paired differences across seeds
100–111 and a Student t distribution, without correction for multiple comparisons. The two tasks
also differ in feature count, batch size and duration.</p></section>
</details>"""


HEADER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Directional RL · What made pooling work?</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f8f8f3;color:#172e2c;font:16px/1.53 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1130px;margin:auto;padding:30px 4% 36px}
header,footer,.row{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}

header{border-top:4px solid;padding:14px 0 0}
header,.unit{font:600 12px/1.5 ui-monospace,monospace;letter-spacing:1.1px;text-transform:uppercase;color:#38645b}
a{color:#006e62;text-underline-offset:3px}
h1,h2{font:normal clamp(40px,5.6vw,69px)/1.07 Georgia,serif;letter-spacing:-.043em;margin:28px 0 14px}
h2{font-size:clamp(28px,3vw,39px);letter-spacing:-.03em;margin:0}
p{margin:9px 0 16px;max-width:865px}
.intro{font-size:clamp(17px,2vw,21px);line-height:1.45;max-width:920px}
strong{font-weight:650}
section{border-top:1px solid #bdcbc3;padding-top:22px;margin-top:30px}
h3{font-size:18px;margin:0 0 3px;letter-spacing:-.02em}
article{min-width:0}
small,footer,.note{font-size:14px;color:#51655f}
small{display:block}
svg{display:block;width:100%;margin:6px 0 10px}
svg text{font:14px -apple-system,BlinkMacSystemFont,sans-serif;fill:#53655f;font-variant-numeric:tabular-nums}
circle:hover{r:6px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:24px}
.card{border:1px solid #d5ded7;background:#fff;border-radius:12px;padding:18px}
.legend{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:14px;margin:18px 0 12px}
.legend span:before{display:inline-block;content:"";width:20px;margin:0 6px 4px 0;border-top:3px solid currentColor}
.legend span:first-child:before{border-top-style:dashed}
table{width:100%;border-collapse:collapse;font-size:15px;margin:12px 0;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #e0e6df;padding:7px 2px}
th{text-align:left;font-weight:500}
thead th{text-align:right;font-size:13px;color:#506460}
thead th:first-child{text-align:left}
.feedback td{text-align:left;padding-left:14px}
.feedback th{vertical-align:top}
.feedback th:first-child{width:27%}
.feedback thead th:last-child{text-align:left;padding-left:14px}
.earlier td:last-child{color:#b64020;font-weight:600}
.switch{display:flex;flex-wrap:wrap;gap:3px;background:#e6ece6;padding:4px;border-radius:8px}
label{cursor:pointer;padding:5px 13px;border-radius:5px;font-size:14px}
input{position:absolute;opacity:0;width:1px;height:1px}

nav{display:flex;flex-wrap:wrap;gap:8px 26px;margin-top:22px;font-size:14px;font-weight:600}
.selector{position:relative}
.selector>input:first-of-type:checked~.row label:first-child,
.selector>input:nth-of-type(2):checked~.row label:nth-child(2){background:#19423b;color:white}
.selector>input:first-of-type:focus-visible~.row label:first-child,
.selector>input:nth-of-type(2):focus-visible~.row label:nth-child(2){outline:3px solid #cc562a}
.highlight{border-left:3px solid #ce4825;padding:2px 0 2px 15px;margin:17px 0 20px}
footer,.earlier{border-top:1px solid #bdcbc3;margin-top:24px;padding-top:18px}
summary{cursor:pointer;color:#006e62;font-size:18px;font-weight:600}
.unit{margin-bottom:5px}
.scroll{overflow-x:auto}
#noise .grid{margin-bottom:20px}
#turns .grid{margin:18px 0}
#pool .row{margin-top:20px}
#pool table{min-width:500px}
#noise .paired text{font-size:17px}
.noise td,.noise thead th{padding:9px}
.noise thead th:first-child{padding-left:2px}
.noise tr:nth-child(4){border-top:2px solid #bdcbc3}
.print-only{display:none}
@media screen{
.selector>input:first-of-type:checked~.panel-b,
.selector>input:nth-of-type(2):checked~.panel-a{display:none}
}
@media(max-width:780px){
.grid{grid-template-columns:1fr;gap:13px}
.card{padding:13px}
main{padding:18px 4%}
table{font-size:13px}
thead th{font-size:12px}
header{font-size:10px}
h1{margin-top:20px}
svg text{font-size:16px}
.noise,.noise tbody{display:block}
.noise thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
.noise tr{display:grid;grid-template-columns:repeat(4,1fr);margin:8px 0}
.noise th{grid-column:span 2}
.noise td[data-label]:before{display:block;content:attr(data-label);font-size:11px;color:#465c56}
.noise td,.noise th{text-align:center;padding:5px 1px}
.noise th{text-align:left;align-self:end;font-weight:650}
}
@media screen and (max-width:570px){
#pool table,#pool tbody{display:block;min-width:0}
#pool thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
#pool tr{display:grid;grid-template-columns:repeat(4,1fr) .7fr;margin:12px 0}
#pool th{grid-column:1/-1;font-weight:650;border:0;padding:0}
#pool td{padding:3px 1px 6px;text-align:left}
#pool td[data-label]:before{display:block;content:attr(data-label);font-size:11px;color:#465c56}
}
@media(max-width:500px){
.paired text{font-size:18px}
#pool label{padding:5px 7px;font-size:13px}
#noise .paired text{font-size:20px}
}
@media print{
body{background:white;font-size:13px}
main{padding:0}
.grid{grid-template-columns:1fr 1fr;gap:15px;break-inside:avoid}
.switch,nav{display:none}
.print-only{display:block;font-weight:700}
.card{padding:10px}
h1{font-size:42px}
h2{font-size:25px}
table{font-size:12px;break-inside:avoid}
section{margin-top:15px;padding-top:10px}
.panel-b{margin-top:12px}
.panel{break-inside:avoid}
}
</style></head><body><main>
"""


FOOTER = """
<footer><span>Independent work inspired by <a href="https://x.com/ar0cket1/status/2133468489310429216">@ar0cket1</a></span>
<span>Code and data &nbsp;
<a href="https://github.com/aplesner/directional-rl/tree/main/transformer">Transformers ↗</a> &nbsp;
<a href="https://github.com/aplesner/directional-rl/tree/main/cpu">CPU study ↗</a> &nbsp;
<a href="https://github.com/aplesner/directional-rl/tree/main/rolling">Rolling trust ↗</a> &nbsp;
<a href="https://github.com/aplesner/directional-rl/tree/main/followup">Early boost ↗</a></span>
</footer></main></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "directional-rl-report.html")
    args = parser.parse_args()
    page = HEADER + new_report(cpu_runs()) + followup_report() + FOOTER
    args.output.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
