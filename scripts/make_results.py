"""v7 (2026-12-20): alpha table and figures read the per-epoch means/SDs in curves_mean_sd.txt (per-run histories
were not copied from Kaggle). Otherwise identical to make_results_v4.py.

Builds every results table and figure of the FA-Adam manuscript from the per-run JSON files.

usage: python make_results_v4.py <fa_adam_out> <output dir>

Reads <fa_adam_out>/tune/*.json and <fa_adam_out>/main/*.json (written by run_all.py) and writes
  results_tables.md   Tables 2-6 in pandoc markdown, plus the ablation contrasts of Section 6.4
  fig2_curves.png     validation Top-1 per epoch (mean +/- SD), one panel per dataset
  fig3_alpha.png      epoch-mean order alpha_t of FA-Adam and the corresponding gain S_3(alpha_t)
Statistics follow Section 5.4: paired t-test against Adam over seeds, t-based 95% CI, Holm over seven
comparisons per dataset. A cell whose runs are incomplete is written as [PENDING], never estimated.
"""
import glob, json, os, sys
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
OPTS = ['FA-Adam', 'FA-Adam-unsigned', 'FA-Adam-fixed', 'AdaGL', 'AdaGL-0.9', 'Adam', 'AdamW', 'SGD-M']
DATA = ['MNIST', 'CIFAR10', 'CIFAR100']
NAME = {'MNIST': 'MNIST', 'CIFAR10': 'CIFAR-10', 'CIFAR100': 'CIFAR-100'}
SEEDS = range(5)
P = '[PENDING]'


def load(tag):
    return [json.load(open(f)) for f in glob.glob(os.path.join(SRC, tag, '*.json'))]


main = {(r['dataset'], r['optimizer'], r['seed']): r for r in load('main')}
tune = {(r['optimizer'], r['lr']): r for r in load('tune')}


def vals(d, o, key='te_acc1'):
    """Per-seed values, or None unless all five seeds are present (diverged runs keep their best epoch)."""
    v = [main[(d, o, s)]['best'].get(key) for s in SEEDS if (d, o, s) in main]
    return np.array(v, float) if len(v) == 5 and all(x is not None for x in v) else None


def holm(p):
    p = np.asarray(p, float); adj = np.empty(len(p)); run = 0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, min(1, (len(p) - rank) * p[i])); adj[i] = run
    return adj


def paired(x, y):
    d = x - y; h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    p = stats.ttest_rel(x, y).pvalue if d.std(ddof=1) > 0 else 1.0
    return d.mean(), d.mean() - h, d.mean() + h, p


num = lambda x, n=2: f'{x:.{n}f}'.replace('-', '−')
pstr = lambda p: '<0.001' if p < .001 else f'{p:.3f}'
ms = lambda v: f'{v.mean():.2f} ± {v.std(ddof=1):.2f}'
L = []

# Table 2 -------------------------------------------------------------------
L += ['## Table 2 (tuning, validation Top-1, CIFAR-10, seed 0, 15 epochs)', '',
      '| Optimizer | Low | Middle | High | Selected |', '|:--|--:|--:|--:|--:|']
for o in OPTS:
    lrs = [.01, .03, .1] if o == 'SGD-M' else [3e-4, 1e-3, 3e-3]
    got = [tune.get((o, lr)) for lr in lrs]
    score = [(-1 if r['diverged'] else r['best']['va_acc1']) if r else None for r in got]
    cells = [P if s is None else ('diverged' if s < 0 else f'{s:.2f}') for s in score]
    sel = P if None in score else f'{max(zip(score, lrs))[1]:g}'
    L.append(f'| {o} | ' + ' | '.join(cells) + f' | {sel} |')
L.append('\nGrid: 0.0003, 0.001, 0.003 for the adaptive methods; 0.01, 0.03, 0.1 for SGD-M.\n')

# Tables 3-5 ----------------------------------------------------------------
for d in DATA:
    top5 = d == 'CIFAR100'
    L += [f'## {NAME[d]}', '', '| Optimizer | Learning rate | Top-1 | ' + ('Top-5 | ' if top5 else '') +
          'Difference to Adam (95% CI; Holm p) |', '|:--|--:|--:|' + ('--:|' if top5 else '') + '--:|']
    ref = vals(d, 'Adam')
    res = {o: paired(vals(d, o), ref) for o in OPTS
           if o != 'Adam' and vals(d, o) is not None and ref is not None}
    adj = dict(zip(res, holm([r[3] for r in res.values()]))) if len(res) == 7 else {}   # Holm only when complete
    for o in sorted(OPTS, key=lambda o: -(vals(d, o).mean() if vals(d, o) is not None else -1)):
        v = vals(d, o)
        lr = next((f"{r['lr']:g}" for (dd, oo, _), r in main.items() if (dd, oo) == (d, o)), P)
        if o == 'Adam': diff = '—'
        elif o in adj:
            m, lo, hi, _ = res[o]; diff = f'{num(m)} ({num(lo)} to {num(hi)}; {pstr(adj[o])})'
        else: diff = P
        t5 = (P if v is None else ms(vals(d, o, 'te_acc5'))) + ' | ' if top5 else ''
        L.append(f'| {o} | {lr} | {P if v is None else ms(v)} | {t5}{diff} |')
    n = sum(1 for k in main if k[0] == d)
    div = [f'{o} seed {s}' for (dd, o, s), r in main.items() if dd == d and r['diverged']]
    L.append(f'\nRuns available: {n}/40. Diverged: {", ".join(div) or "none"}.\n')

# Section 6.4 contrasts -----------------------------------------------------
L += ['## Ablations (FA-Adam minus variant, paired over seeds; unadjusted p)', '',
      '| Dataset | vs FA-Adam-unsigned | vs FA-Adam-fixed |', '|:--|--:|--:|']
for d in DATA:
    c = []
    for o in ['FA-Adam-unsigned', 'FA-Adam-fixed']:
        a, b = vals(d, 'FA-Adam'), vals(d, o)
        if a is None or b is None: c.append(P)
        else:
            m, lo, hi, p = paired(a, b); c.append(f'{num(m)} ({num(lo)} to {num(hi)}; {pstr(p)})')
    L.append(f'| {NAME[d]} | {c[0]} | {c[1]} |')

# Table 6 -------------------------------------------------------------------
L += ['', '## Table 6 (mean training time per epoch relative to Adam)', '',
      '| Optimizer | MNIST | CIFAR-10 | CIFAR-100 |', '|:--|--:|--:|--:|']
for o in OPTS:
    c = []
    for d in DATA:
        t = lambda q: [main[(d, q, s)]['mean_ep_time'] for s in SEEDS if (d, q, s) in main]
        c.append(f'{np.mean(t(o)) / np.mean(t("Adam")):.2f}' if len(t(o)) == 5 and len(t('Adam')) == 5 else P)
    L.append(f'| {o} | ' + ' | '.join(c) + ' |')

# Order alpha_t (from curves_mean_sd.txt: min/max over all seeds and epochs) -----------------
CUR = {}; AL = {}
for line in open(os.path.join(os.path.dirname(SRC.rstrip('/')) or '.', 'curves_mean_sd.txt')):
    f = line.strip().split('|')
    if f[0] == 'ALPHA':
        AL[f[1]] = (float(f[3].split()[1]), float(f[4].split()[1]), np.array(f[5].split(), float))
    else:
        CUR[(f[0], f[1], f[3])] = np.array(f[4].split(), float)
S3 = lambda a: np.prod([1 - np.asarray(a) / j for j in (1, 2, 3)], axis=0)
L += ['', '## Epoch-mean order of FA-Adam and gain S_3', '', '| Dataset | min α | max α | S_3 at min α | S_3 at max α |',
      '|:--|--:|--:|--:|--:|']
for d in DATA:
    lo, hi, _ = AL[d]
    L.append(f'| {NAME[d]} | {lo:.4f} | {hi:.4f} | {S3(lo):.4f} | {S3(hi):.4f} |')
open(os.path.join(OUT, 'results_tables.md'), 'w', encoding='utf8').write('\n'.join(L) + '\n')

# Figures -------------------------------------------------------------------
# colour-blind-safe (Okabe-Ito) + line style, so curves stay distinct in greyscale
STY = {'FA-Adam': ('#D55E00', '-'), 'FA-Adam-unsigned': ('#E69F00', '--'), 'FA-Adam-fixed': ('#CC79A7', '-.'),
       'AdaGL': ('#000000', ':'), 'AdaGL-0.9': ('#666666', '--'), 'Adam': ('#0072B2', '-'),
       'AdamW': ('#56B4E9', '--'), 'SGD-M': ('#009E73', '-')}
fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.1))
for x, d in zip(ax, DATA):
    for o in OPTS:
        if (d, o, 'M') not in CUR: continue
        m, sd = CUR[(d, o, 'M')], CUR[(d, o, 'S')]; e = np.arange(1, len(m) + 1)
        x.plot(e, m, STY[o][1], color=STY[o][0], lw=1.2, label=o); x.fill_between(e, m - sd, m + sd, color=STY[o][0], alpha=.15, lw=0)
    x.set_title(NAME[d], fontsize=9); x.set_xlabel('epoch', fontsize=8); x.tick_params(labelsize=7); x.grid(alpha=.3)
ax[0].set_ylabel('validation Top-1 (%)', fontsize=8)
hd = {l: h for x in ax for h, l in zip(*x.get_legend_handles_labels())}
fig.legend(hd.values(), hd.keys(), loc='lower center', ncol=4, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, .14, 1, 1)); fig.savefig(os.path.join(OUT, 'fig2_curves.png'), dpi=300)

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for d, c, ls in zip(DATA, ['#0072B2', '#D55E00', '#009E73'], ['-', '--', '-.']):
    a = AL[d][2]; e = np.arange(1, len(a) + 1)
    ax[0].plot(e, a, ls, color=c, label=NAME[d]); ax[1].plot(e, S3(a), ls, color=c, label=NAME[d])
ax[0].set_ylabel(r'epoch-mean order $\alpha_t$'); ax[1].set_ylabel(r'gain $S_3(\alpha_t)$')
for x in ax: x.set_xlabel('epoch'); x.grid(alpha=.3)
if ax[0].lines: ax[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig3_alpha.png'), dpi=300)
print(f'main runs: {len(main)}/120, tuning runs: {len(tune)}/24 ->', OUT)
