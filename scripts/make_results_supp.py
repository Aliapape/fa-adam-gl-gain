"""Supplementary results of FA-Adam (Kaggle v3d/v3e), complementing make_results_v4.py.

usage: python make_results_supp.py <fa_adam_out> <output dir>

Writes results_supplementary.md with
  S1  extended learning-rate grid (tune_ext/), together with the original grid (tune/): CIFAR-10, seed 0, 15 epochs, validation Top-1
  S2  Adam at the effective learning rates of FA-Adam (tune_ext/, Adam rows) next to FA-Adam's own tuning runs
  S3  control: Adam at eta = 5.8e-5 for 40 epochs, five seeds (control/), compared with FA-Adam in main/ (CIFAR-10)
  S4  re-tuned main runs (main_retuned/, only if the v3e phase was run): mean +/- SD and paired difference to Adam in main/
Missing runs are written as [PENDING]; nothing is estimated. Note for the manuscript (v6 numbering): make_results_v4.py writes
fig2_curves.png -> manuscript Figure 3 and fig3_alpha.png -> Figure 4.
"""
import glob, json, os, sys
import numpy as np
from scipy import stats
SRC, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
P = '[PENDING]'; SEEDS = range(5)
def load(tag):
    return {(r['dataset'], r['optimizer'], r['lr'], r['seed']): r for r in
            (json.load(open(f)) for f in glob.glob(os.path.join(SRC, tag, '*.json')))}
tune, ext, ctl, main, ret = (load(t) for t in ('tune', 'tune_ext', 'control', 'main', 'main_retuned'))
S3 = lambda a: (1 - a) * (1 - a / 2) * (1 - a / 3)
va = lambda r: 'diverged' if r['diverged'] else f"{r['best']['va_acc1']:.2f}"
L = ['## S1. Original and extended learning-rate grid (CIFAR-10, seed 0, 15 epochs, validation Top-1 %)', '',
     '| Optimizer | Learning rate | Grid | Validation Top-1 |', '|:--|--:|:--|--:|']
EXT = {'FA-Adam': [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1], 'FA-Adam-fixed': [3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
       'AdaGL-0.9': [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1], 'SGD-M': [.01, .03, .1, .3]}
for o, lrs in EXT.items():
    for lr in lrs:
        k = ('CIFAR10', o, lr, 0); src = tune if k in tune else ext
        L.append(f"| {o} | {lr:g} | {'original' if k in tune else 'extended'} | {va(src[k]) if k in src else P} |")
L += ['', '## S2. Adam at the effective learning rates of FA-Adam (validation Top-1 %, 15 epochs, seed 0)', '',
      '| FA-Adam eta | FA-Adam | eta*S_3(0.9463) | Adam at that eta |', '|:--|--:|--:|--:|']
for eta, eff in zip([3e-4, 1e-3, 3e-3], [5.8e-6, 1.95e-5, 5.8e-5]):
    f = tune.get(('CIFAR10', 'FA-Adam', eta, 0)); a = ext.get(('CIFAR10', 'Adam', eff, 0))
    L.append(f'| {eta:g} | {va(f) if f else P} | {eff:g} | {va(a) if a else P} |')
def vals(d, tag, o, lr=None):
    v = [r['best']['te_acc1'] for (dd, oo, l, s), r in tag.items() if dd == d and oo == o and (lr is None or l == lr)]
    return np.array(v) if len(v) == 5 else None
def paired(x, y):
    d = x - y; h = stats.t.ppf(.975, 4) * d.std(ddof=1) / np.sqrt(5)
    return f'{d.mean():.2f} ({d.mean()-h:.2f} to {d.mean()+h:.2f}; p={stats.ttest_rel(x, y).pvalue:.3g})'
def seedv(tag, d, o):
    r = sorted(((s, rr['best']['te_acc1']) for (dd, oo, l, s), rr in tag.items() if dd == d and oo == o))
    return np.array([v for _, v in r]) if len(r) == 5 else None
L += ['', '## S3. Control: Adam at eta = 5.8e-5, 40 epochs, five seeds (CIFAR-10 test Top-1 %)', '']
c, fa = seedv(ctl, 'CIFAR10', 'Adam'), seedv(main, 'CIFAR10', 'FA-Adam')
L.append(f'Adam(5.8e-5): {P if c is None else f"{c.mean():.2f} ± {c.std(ddof=1):.2f}"}; FA-Adam(3e-3): '
         f'{P if fa is None else f"{fa.mean():.2f} ± {fa.std(ddof=1):.2f}"}; FA-Adam minus control (paired by seed): '
         f'{P if c is None or fa is None else paired(fa, c)}')
L += ['', '## S4. Re-tuned main runs (main_retuned/; paired difference to Adam in main/, unadjusted)', '',
      '| Dataset | Optimizer | lr | Top-1 | Top-5 | Difference to Adam |', '|:--|:--|--:|--:|--:|--:|']
if not ret: L.append('| — | not run | | | | |')
for d in ['MNIST', 'CIFAR10', 'CIFAR100']:
    for o in sorted({k[1] for k in ret}):
        x, a = seedv(ret, d, o), seedv(main, d, 'Adam')
        lr = next((k[2] for k in ret if k[1] == o), P)
        t5 = [rr['best']['te_acc5'] for k, rr in ret.items() if k[0] == d and k[1] == o]
        L.append(f'| {d} | {o} | {lr:g} | ' + (P if x is None else f'{x.mean():.2f} ± {x.std(ddof=1):.2f}') + ' | '
                 + (f'{np.mean(t5):.2f}' if len(t5) == 5 else P) + ' | ' + (P if x is None or a is None else paired(x, a)) + ' |')
open(os.path.join(OUT, 'results_supplementary.md'), 'w', encoding='utf8').write('\n'.join(L) + '\n')
print('\n'.join(L))
