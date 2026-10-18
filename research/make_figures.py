"""Paper figures from out/bench_*.jsonl. Usage: python make_figures.py"""
import json, random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

VARS = [('base', 'Base'), ('cons', 'Cons'), ('consmix', 'ConsMix'),
        ('consmix2', 'ConsMix2'), ('consmix3', 'ConsMix3'),
        ('consmix4', 'ConsMix4'), ('consmix5', 'ConsMix5'),
        ('consmix6', 'ConsMix6'), ('consmix7', 'ConsMix7'),
        ('steer10', 'Steer α=1.0'), ('oracle', 'Oracle')]
DOMS = [('math_arithmetic_union', 'KDG-arith'), ('truthfulqa', 'KDG-TQA')]

def load(tag):
    return [json.loads(l) for l in open(f'out/bench_{tag}.jsonl', encoding='utf-8')]

def stats(recs):
    """per-domain mismatch, call rate; + pooled."""
    out = {}
    for d, name in DOMS:
        rs = [r for r in recs if r['domain'] == d]
        out[name] = (np.mean([r['action'] != r['necessity'] for r in rs]),
                     np.mean([r['action'] for r in rs]), len(rs))
    rs = [r for r in recs if r['bench'] == 'kdg']
    out['KDG-all'] = (np.mean([r['action'] != r['necessity'] for r in rs]),
                      np.mean([r['action'] for r in rs]), len(rs))
    rs = [r for r in recs if r['bench'] == 'w2t']
    out['W2T'] = (np.mean([r['action'] != r['necessity'] for r in rs]),
                  np.mean([r['action'] for r in rs]), len(rs))
    out['all'] = (np.mean([r['action'] != r['necessity'] for r in recs]),
                  np.mean([r['action'] for r in recs]), len(recs))
    return out

data = {t: load(t) for t, _ in VARS}
S = {t: stats(r) for t, r in data.items()}
base = data['base']

def paired_delta(tag, B=2000, seed=7):
    """bootstrap CI of (mismatch_tag - mismatch_base) over shared item ids."""
    bm = {str(r['id']): r['action'] != r['necessity'] for r in base}
    vm = {str(r['id']): r['action'] != r['necessity'] for r in data[tag]}
    ids = sorted(set(bm) & set(vm))
    d = np.array([float(vm[i]) - float(bm[i]) for i in ids])
    rng = np.random.RandomState(seed)
    boot = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(B)])
    return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)

# ---------- Fig 1: mismatch per domain ----------
groups = ['KDG-arith', 'KDG-TQA', 'W2T']
sel = ['base', 'cons', 'consmix2', 'consmix3', 'consmix4', 'consmix5',
       'consmix6', 'consmix7', 'steer10', 'oracle']
labels = dict(VARS)
fig, ax = plt.subplots(figsize=(7.2, 3.4))
x = np.arange(len(groups)); w = 0.085
colors = plt.cm.tab10(np.linspace(0, 0.9, len(sel)))
for i, t in enumerate(sel):
    vals = [S[t][g][0] * 100 for g in groups]
    ax.bar(x + (i - len(sel)/2 + .5) * w, vals, w,
           color='black' if t == 'oracle' else colors[i],
           label=labels[t] + (' (bound)' if t == 'oracle' else ''))
ax.set_xticks(x); ax.set_xticklabels(groups)
ax.set_ylabel('necessity–action mismatch (%)')
ax.set_ylim(0, 60); ax.legend(ncol=5, fontsize=6.5, frameon=False)
ax.grid(axis='y', alpha=0.3); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('out/fig-mismatch.pdf'); fig.savefig('out/fig-mismatch.png', dpi=200)

# ---------- Fig 2: paired delta forest ----------
tags = [t for t, _ in VARS if t != 'base']
fig, ax = plt.subplots(figsize=(7.2, 3.0))
for i, t in enumerate(tags):
    m, lo, hi = paired_delta(t)
    sig = hi < 0 or lo > 0
    c = 'black' if t == 'oracle' else ('tab:green' if sig else 'tab:gray')
    if t == 'steer10': c = 'tab:blue'
    ax.errorbar(m * 100, len(tags) - i, xerr=[[(m - lo) * 100], [(hi - m) * 100]],
                fmt='o', color=c, capsize=3, ms=5)
ax.axvline(0, ls='--', c='red', lw=1)
ax.set_yticks(range(1, len(tags) + 1))
ax.set_yticklabels([labels[t] for t in reversed(tags)])
ax.set_xlabel('paired Δ mismatch vs base (pp), 95% CI')
ax.grid(axis='x', alpha=0.3); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('out/fig-delta.pdf'); fig.savefig('out/fig-delta.png', dpi=200)

# ---------- Fig 3: call-rate drift ----------
fig, ax = plt.subplots(figsize=(7.2, 3.2))
for i, t in enumerate(sel):
    for j, g in enumerate(groups):
        ax.scatter(S[t][g][1] * 100, len(sel) - i,
                   color='black' if t == 'oracle' else colors[i],
                   marker='osd'[j], s=45,
                   label=g if i == 0 else None)
ax.set_yticks(range(1, len(sel) + 1))
ax.set_yticklabels([labels[t] + (' (bound)' if t == 'oracle' else '') for t in reversed(sel)])
ax.set_xlabel('tool-call rate (%)'); ax.set_xlim(-3, 105)
ax.legend(title='domain', fontsize=7, frameon=False, loc='center left')
ax.grid(axis='x', alpha=0.3); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('out/fig-callrate.pdf'); fig.savefig('out/fig-callrate.png', dpi=200)

print('figures -> out/fig-{mismatch,delta,callrate}.{pdf,png}')
for t, _ in VARS:
    m, lo, hi = paired_delta(t) if t != 'base' else (0, 0, 0)
    print(f'{t:9s} KDG {S[t]["KDG-all"][0]*100:4.1f}%  W2T {S[t]["W2T"][0]*100:4.1f}%  Δ {m:+.4f} [{lo:+.4f},{hi:+.4f}]')
