from pathlib import Path
import numpy as np, json
root=Path(__file__).resolve().parent/'followup'
def data(task):
 rows=[json.loads(line) for line in (root/(task+'.jsonl')).read_text().splitlines()]
 assert len(rows)==156
 return {m:np.array([next(r['history'] for r in rows if r['method']==m and r['seed']==s) for s in range(100,112)])*100 for m in {r['method'] for r in rows}}
g,c=data('gpu'),data('cpu')
colors=['#475370','#00796d','#ce4825']
def plot(d,mode,limit,gap=False):
 a,b,z=[d[k][:,:limit] for k in ('adam',mode+'_norm',mode)]
 n=a.shape[1]
 x=lambda i:48+i*456/(n-1)
 ticks=[-5,-4,-3,-2,-1,0,1,2] if gap else ([0,10,20,30,40,50] if n==8 else ([0,20,40,60,80,100] if n==12 else [0,20,40,60,80]))
 y=lambda v:257-227*(v-ticks[0])/(ticks[-1]-ticks[0])
 out='<svg viewBox="0 0 530 304" role="img" aria-label="'+('Paired reward difference with confidence interval' if gap else 'Mean reward by training step')+'">'
 for v in ticks:
  out+=f'<path d="M48 {y(v)}H504" stroke="{("#819287" if v==0 else "#dce3db")}"/><text x="38" y="{y(v)+5}" text-anchor="end">{v}{"" if gap else "%"}</text>'
 for i in ({8:[0,1,2,3,4,5,6,7],12:[0,2,5,8,11],32:[0,7,15,23,31]}[n]):
  out+=f'<text x="{x(i)}" y="280" text-anchor="middle">{(i+1)*32}</text>'
 out+='<text x="276" y="301" text-anchor="middle">Training step</text>'
 def points(vals):return ' '.join(f'{x(i):.1f},{y(v):.1f}' for i,v in enumerate(vals))
 if gap:
  delta=z-b
  mid=delta.mean(0)
  err=2.201*delta.std(0,ddof=1)/np.sqrt(12)
  out+=f'<polygon fill="#fbe1d6" points="{points(mid+err)} {" ".join(points(mid-err).split()[::-1])}"/>'
  series=[(mid,colors[2],'Difference')]
 else:series=list(zip([k.mean(0) for k in (a,b,z)],colors,['Adam','Length control','Boost']))
 for vals,col,name in series:
  dash='stroke-dasharray="6 4"' if name=='Adam' else ''
  out+=f'<polyline points="{points(vals)}" fill="none" stroke="{col}" stroke-width="3" stroke-linejoin="round" {dash}/>'
  for i,v in enumerate(vals):
   out+=f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="{4 if n==8 else 2.3}" fill="{col}"><title>{name} · step {(i+1)*32} · {v:.2f} {"pp" if gap else "%"}</title></circle>'
 if gap:
  for i in (1,2,4):
   out+=f'<text x="{x(i)}" y="{y(mid[i])+(-12 if i==1 else 28)}" style="fill:#ac391c;font-weight:700" text-anchor="middle">{mid[i]:+.2f}</text>'
 return out+'</svg>'
def table(d):
 out='<table><thead><tr><th>Boost rule</th><th>Boost</th><th>Length only</th><th>Gap (pp)</th></tr></thead><tbody>'
 for k,label in [('trust','Continuous'),('early32','32 updates'),('early64','64 updates'),('early128','128 updates'),('carry','Carry trust'),('gated','Carry + gate')]:
  u,v=d[k],d[k+'_norm']
  assert ((u-v).mean(1)<0).all()
  out+=f'<tr><th>{label}</th><td>{u.mean():.2f}%</td><td>{v.mean():.2f}%</td><td>{(u-v).mean():+.2f}</td></tr>'
 return out+f'</tbody></table><small>Plain Adam averaged {d["adam"].mean():.2f}%.</small>'
html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Directional updates · The early lead fades</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f8f8f3;color:#172e2c;font:16px/1.53 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1130px;margin:auto;padding:30px 4% 36px}header,footer,.row{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
header{border-top:4px solid;padding:14px 0 0}header,b,.unit{font:600 12px/1.5 ui-monospace,monospace;letter-spacing:1.1px;text-transform:uppercase;color:#38645b}a{color:#006e62;text-underline-offset:3px}h1,h2{font:normal clamp(40px,5.6vw,69px)/1.07 Georgia,serif;letter-spacing:-.043em;margin:28px 0 14px}h2{font-size:clamp(28px,3vw,39px);letter-spacing:-.03em;margin:0}p{margin:9px 0 16px;max-width:865px}.intro{font-size:clamp(17px,2vw,21px);line-height:1.45;max-width:920px}strong{font-weight:650}section{border-top:1px solid #bdcbc3;padding-top:22px;margin-top:30px}h3{font-size:18px;margin:0 0 3px;letter-spacing:-.02em}article{min-width:0}small,footer,.note{font-size:14px;color:#51655f}small{display:block}svg{display:block;width:100%;margin:6px 0 10px}svg text{font:14px -apple-system,BlinkMacSystemFont,sans-serif;fill:#53655f;font-variant-numeric:tabular-nums}circle:hover{r:6px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:24px}.card{border:1px solid #d5ded7;background:#fff;border-radius:12px;padding:18px}.legend{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:14px;margin:18px 0 12px}.legend span:before{display:inline-block;content:"";width:20px;margin:0 6px 4px 0;border-top:3px solid currentColor}.legend span:first-child:before{border-top-style:dashed}.orange{color:#b64020}.green{color:#00796d}.grey{color:#475370}
table{width:100%;border-collapse:collapse;font-size:15px;margin:12px 0;font-variant-numeric:tabular-nums}td,th{text-align:right;border-bottom:1px solid #e0e6df;padding:7px 2px}th{text-align:left;font-weight:500}thead th{text-align:right;font-size:13px;color:#506460}thead th:first-child{text-align:left}td:last-child{color:#b64020;font-weight:600}.switch{display:flex;gap:3px;background:#e6ece6;padding:4px;border-radius:8px}label{cursor:pointer;padding:5px 13px;border-radius:5px;font-size:14px}input{position:absolute;opacity:0;width:1px;height:1px}#large:checked~.row [for=large],#small:checked~.row [for=small]{background:#19423b;color:white}#large:focus-visible~.row [for=large],#small:focus-visible~.row [for=small]{outline:3px solid #cc562a}#large:checked~.small,#small:checked~.large{display:none}.highlight{border-left:3px solid #ce4825;padding:2px 0 2px 15px;margin:20px 0 8px}footer{border-top:1px solid #bdcbc3;margin-top:24px;padding-top:14px}.unit{margin-bottom:5px}
@media(max-width:780px){.grid{grid-template-columns:1fr;gap:13px}.card{padding:13px}main{padding:18px 4%}table{font-size:13px}thead th{font-size:12px}header{font-size:10px}h1{margin-top:20px}svg text{font-size:16px}}
@media print{body{background:white;font-size:13px}main{padding:0}.grid{grid-template-columns:1fr 1fr;gap:15px;break-inside:avoid}.switch{display:none}#large:checked~.small,#small:checked~.large{display:grid}.card{padding:10px}h1{font-size:42px}h2{font-size:25px}table{font-size:12px}section{margin-top:15px;padding-top:10px}.small{margin-top:12px}section:nth-of-type(2){break-before:page}}
</style><main><header><span>Directional RL &nbsp; / &nbsp; Experiment notes</span><span>20 Dec 2026 · 312 runs · 12 paired seeds</span></header>
<h1>The early lead fades</h1>
<p class="intro">Boosting persistent gradient directions helped on all 12 seeds at step 64 in a 128-action bandit. Even after we switched back to Adam, the lead became a deficit by step 96.</p>
<section><div class="unit">01 &nbsp; / &nbsp; Early training</div><h2>What happens when the boost stops?</h2>
<p>All policies start with 32 Adam updates. For steps 33–64, one policy amplifies parts of its update along eight directions identified from past gradients. A control keeps Adam’s direction and matches the proposed step length on its own trajectory. Both resume ordinary Adam at step 65.</p>
<div class="legend"><span class="grey">Adam</span><span class="green">Length control</span><span class="orange">Directional boost</span></div>
<div class="grid"><article class="card"><h3>Learning curves · 128 actions</h3><small>Expected reward on held-out contexts</small>"""+plot(g,'early32',8)+"""</article><article class="card"><h3>Boost minus length control</h3><small>Percentage points · shaded paired 95% interval</small>"""+plot(g,'early32',8,True)+"""</article></div>
<p class="highlight">The gap went from <strong>+1.33 points</strong> at step 64 to <strong>−1.53 points</strong> at step 96. By step 1,024, the boosted policy still trailed on every seed. Both policies kept their weights and optimizer state after the switch.</p></section>
<section><input type="radio" name="task" id="large" checked><input type="radio" name="task" id="small"><div class="unit">02 &nbsp; / &nbsp; Full training</div><div class="row"><h2>Does carrying trust help?</h2><div class="switch"><label for="large">128 actions</label><label for="small">16 actions</label></div></div>
<p>Trust measures how consistently new gradients point along each selected direction. We carried these scores across changes in the leading directions and tested a gate that reduces the boost as the gradient weakens. <strong>Every directional variant trailed its own length control</strong> on average reward over training, on all 12 seeds in both tasks.</p>
<div class="legend"><span class="grey">Adam</span><span class="green">Length control</span><span class="orange">Directional boost</span></div>"""
for d,name,count in [(g,'large',128),(c,'small',16)]:
 html+=f'<div class="grid {name}"><article class="card"><h3>Continuous boost · {count} actions</h3><small>Mean expected reward across seeds</small>'+plot(d,'trust',32)+'</article><article class="card"><h3>Mean reward across checkpoints</h3><small>Each row uses its own length control.</small>'+table(d)+'</article></div>'
html+="""<p class="note">On the 128-action task, the gate recovered 1.82 points over carrying trust alone. Its average reward still fell 2.36 points below Adam’s.</p></section>
<section><div class="unit">03 &nbsp; / &nbsp; Mechanism</div><h2>A good next step can still lead to a worse run</h2>
<p>On the 128-action Adam trajectory, the eight leading directions from step 32 captured <strong>18.94%</strong> of the squared norm of the sum of the next 32 gradients, compared with 0.29% for directions 9–16. At step 96, a single boost from Adam’s weights still beat its length control by 0.15 points. The policy boosted earlier had already fallen behind.</p>
<p>The experiment leaves open whether the longer-term cost comes from the changed weights, Adam’s accumulated moments or the actions sampled along the way.</p>
<p class="note"><strong>How to read the results.</strong> A linear policy receives binary feedback for guessing a synthetic teacher’s winning action. Reward is the mean probability of that action on 4,096 held-out contexts every 32 steps. Rates were fixed from a separate sweep. Intervals use paired differences across seeds 100–111 and a Student t distribution, without correction for multiple comparisons. The two tasks also differ in feature count, batch size and duration. These tests measure reward per update in a synthetic bandit. They cannot establish a speedup for language-model RL.</p>
<footer><span>Independent experiment inspired by <a href="https://x.com/ar0cket1/status/2133468489310429216">@ar0cket1</a></span><a href="https://github.com/aplesner/directional-rl/tree/59fbf68/followup">Code, protocol and raw data ↗</a></footer></main></html>"""
(root.parent/'directional-rl-report.html').write_text(html)
