"""Summaries and tests for the FA-Adam runs (reads fa_adam_out/main/*.json). v3 adds paired tests against Adam."""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats

out = sys.argv[1] if len(sys.argv) > 1 else './fa_adam_out'
rows = []
for f in glob.glob(os.path.join(out, 'main', '*.json')):
    r = json.load(open(f))
    b = r['best']
    rows.append(dict(dataset=r['dataset'], optimizer=r['optimizer'], lr=r['lr'], seed=r['seed'],
                     best_epoch=b.get('epoch'), val_top1=b.get('va_acc1'),
                     test_top1=b.get('te_acc1'), test_top5=b.get('te_acc5'),
                     final_test_top1=r['final_te_acc1'], sec_per_epoch=r['mean_ep_time'],
                     diverged=r['diverged']))
df = pd.DataFrame(rows).sort_values(['dataset', 'optimizer', 'seed'])
df.to_csv(os.path.join(out, 'per_run.csv'), index=False)

# epochs to reach a target validation accuracy (first epoch)
TARGET = {'MNIST': 98.0, 'CIFAR10': 90.0, 'CIFAR100': 65.0}
def ep_to_target(r):
    h = r['hist']['va_acc1']
    t = TARGET[r['dataset']]
    return next((i + 1 for i, v in enumerate(h) if v >= t), np.nan)
ett = {}
for f in glob.glob(os.path.join(out, 'main', '*.json')):
    r = json.load(open(f)); ett.setdefault((r['dataset'], r['optimizer']), []).append(ep_to_target(r))

summ = []
for (d, o), g in df.groupby(['dataset', 'optimizer']):
    adam_t = df[(df.dataset == d) & (df.optimizer == 'Adam')].sec_per_epoch.mean()
    e = np.array(ett[(d, o)], float)
    summ.append(dict(dataset=d, optimizer=o, lr=g.lr.iloc[0], n=len(g),
                     top1_mean=g.test_top1.mean(), top1_sd=g.test_top1.std(ddof=1),
                     top5_mean=g.test_top5.mean(), top5_sd=g.test_top5.std(ddof=1),
                     epochs_to_target_median=np.nanmedian(e) if np.isfinite(e).any() else np.nan,
                     runs_reaching_target=int(np.isfinite(e).sum()),
                     sec_per_epoch=g.sec_per_epoch.mean(), time_vs_adam=g.sec_per_epoch.mean() / adam_t,
                     diverged=int(g.diverged.sum())))
S = pd.DataFrame(summ)
S.to_csv(os.path.join(out, 'summary.csv'), index=False)

# FA-Adam vs every other optimizer: Welch t-test on test top-1 over seeds, Holm within dataset
tests = []
for d in df.dataset.unique():
    fa = df[(df.dataset == d) & (df.optimizer == 'FA-Adam')].test_top1.values
    block = []
    for o in df.optimizer.unique():
        if o == 'FA-Adam':
            continue
        x = df[(df.dataset == d) & (df.optimizer == o)].test_top1.values
        if len(fa) < 2 or len(x) < 2:
            continue
        t, p = stats.ttest_ind(fa, x, equal_var=False)
        diff = fa.mean() - x.mean()
        se = np.sqrt(fa.var(ddof=1) / len(fa) + x.var(ddof=1) / len(x))
        block.append(dict(dataset=d, comparison=f'FA-Adam vs {o}', diff=diff,
                          ci95_low=diff - 1.96 * se, ci95_high=diff + 1.96 * se, p=p))
    ps = np.array([b['p'] for b in block]); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for rank, i in enumerate(order):
        run = max(run, min(1, (m - rank) * ps[i])); adj[i] = run
    for b, a in zip(block, adj):
        b['p_holm'] = a
    tests += block
pd.DataFrame(tests).to_csv(os.path.join(out, 'tests_vs_fa_adam.csv'), index=False)
pd.set_option('display.width', 200)
print(S.round(3).to_string(index=False))
print(pd.DataFrame(tests).round(4).to_string(index=False))

# v3: paired comparison of every optimizer with Adam (same seed = same initialisation and data order),
# paired t-test and t-based 95% CI on the per-seed difference, Holm within dataset (as in the manuscript, Section 5.4)
paired = []
for d in df.dataset.unique():
    ref = df[(df.dataset == d) & (df.optimizer == 'Adam')].set_index('seed').test_top1
    block = []
    for o in sorted(df.optimizer.unique()):
        if o == 'Adam':
            continue
        x = df[(df.dataset == d) & (df.optimizer == o)].set_index('seed').test_top1
        s = sorted(set(ref.index) & set(x.index))
        if len(s) < 2:
            continue
        diff = (x[s] - ref[s]).values
        t, p = stats.ttest_rel(x[s].values, ref[s].values)
        h = stats.t.ppf(0.975, len(s) - 1) * diff.std(ddof=1) / np.sqrt(len(s))
        block.append(dict(dataset=d, optimizer=o, n_pairs=len(s), diff_vs_adam=diff.mean(),
                          ci95_low=diff.mean() - h, ci95_high=diff.mean() + h, p=p if np.isfinite(p) else 1.0))
    if not block:
        continue
    ps = np.array([b['p'] for b in block]); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for rank, i in enumerate(order):
        run = max(run, min(1, (m - rank) * ps[i])); adj[i] = run
    for b, a in zip(block, adj):
        b['p_holm'] = a
    paired += block
pd.DataFrame(paired).to_csv(os.path.join(out, 'tests_paired_vs_adam.csv'), index=False)
print(pd.DataFrame(paired).round(4).to_string(index=False))
