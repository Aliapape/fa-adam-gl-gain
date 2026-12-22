"""Runs the FA-Adam v2 protocol on all visible GPUs (one worker process per GPU).

  python run_all.py --phase tune    # LR search: CIFAR-10, seed 0, 15 epochs, val accuracy
  python run_all.py --phase main    # 3 datasets x 8 optimizers x 5 seeds at the tuned LR
  python run_all.py --phase all     # tune, then main
  python run_all.py --smoke         # tiny CPU check of the whole pipeline

  python run_all.py --phase extra   # supplementary CIFAR-10 runs (v3d), only after all main runs are finished
  python run_all.py --phase retuned # v3e: OPTIONAL, only with --retuned; re-runs the optimizers whose best
                                    # learning rate moved onto the extended grid (main_retuned/), all 3 datasets x 5 seeds

Finished runs are stored as JSON and skipped on restart, and unfinished runs
resume from their last 5-epoch checkpoint, so the job can be continued across
Kaggle sessions by adding the previous version's output as input.
"""
import argparse, json, os, sys, time, glob
import torch
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fa_lib as L

SEEDS = [0, 1, 2, 3, 4]
TUNE_DATASET, TUNE_EPOCHS, TUNE_SEED = 'CIFAR10', 15, 0


def tuned_lrs(out):
    f = os.path.join(out, 'tuned_lr.json')
    if os.path.exists(f):
        saved = json.load(open(f))
        if all(o in saved for o in L.OPTIMIZERS):   # v3: recompute if an optimizer was added
            return saved
    best = {}
    for opt in L.OPTIMIZERS:
        cands = []
        for lr in L.LR_GRID[opt]:
            p = os.path.join(out, 'tune', f"{TUNE_DATASET}_{opt}_lr{lr:g}_s{TUNE_SEED}.json")
            if not os.path.exists(p):
                return None
            r = json.load(open(p))
            cands.append((r['best']['va_acc1'] if not r['diverged'] else -1, lr))
        best[opt] = max(cands)[1]
    json.dump(best, open(f, 'w'), indent=1)
    return best


# v3d supplementary runs (folders tune_ext/ and control/, never read by the main analysis):
#  - extended LR grid for the optimizers that selected the largest value of their grid
#  - Adam at the effective rates eta*S_3(0.9463) of FA-Adam's three tuning runs (test of Proposition 2)
#  - control: Adam at FA-Adam's effective rate, full 40 epochs, five seeds
EXT = {'FA-Adam': [1e-2, 3e-2, 1e-1], 'FA-Adam-fixed': [1e-2, 3e-2],
       'AdaGL-0.9': [1e-2, 3e-2, 1e-1], 'SGD-M': [0.3]}
ADAM_EFF = [5.8e-6, 1.95e-5, 5.8e-5]


def extra_jobs():
    ext = [('tune_ext', TUNE_DATASET, o, lr, TUNE_SEED, TUNE_EPOCHS) for o in EXT for lr in EXT[o]]
    ext += [('tune_ext', TUNE_DATASET, 'Adam', lr, TUNE_SEED, TUNE_EPOCHS) for lr in ADAM_EFF]
    return ext + [('control', 'CIFAR10', 'Adam', ADAM_EFF[-1], s, None) for s in SEEDS]


RETUNE_OPTS = ['FA-Adam', 'FA-Adam-fixed', 'AdaGL-0.9']   # optimizers that selected the top of the original grid


def retuned_lrs(out):
    """v3e: best validation accuracy over the original grid (tune/) and the extended grid (tune_ext/), same
    dataset, seed and epochs. Returns {opt: lr} only for optimizers whose best rate lies on the extended grid;
    None if any of the required tuning runs is missing. Written to retuned_lr.json for the record."""
    sel = {}
    for o in RETUNE_OPTS:
        c = []
        for tag, grid in (('tune', L.LR_GRID[o]), ('tune_ext', EXT[o])):
            for lr in grid:
                p = os.path.join(out, tag, f"{TUNE_DATASET}_{o}_lr{lr:g}_s{TUNE_SEED}.json")
                if not os.path.exists(p):
                    return None
                r = json.load(open(p))
                c.append((r['best']['va_acc1'] if not r['diverged'] else -1, lr, tag))
        best = max(c)
        if best[2] == 'tune_ext':
            sel[o] = best[1]
    json.dump(sel, open(os.path.join(out, 'retuned_lr.json'), 'w'), indent=1)
    return sel


def jobs_for(phase, out):
    if phase == 'retuned':
        lrs = retuned_lrs(out)
        if lrs is None:
            print('retuned phase skipped: extended grid not finished')
            return []
        print('retuned learning rates (only optimizers whose best rate moved):', lrs)
        return [('main_retuned', d, o, lrs[o], s, None)
                for d in ['MNIST', 'CIFAR10', 'CIFAR100'] for s in SEEDS for o in lrs]
    if phase == 'extra':
        n = len(glob.glob(os.path.join(out, 'main', '*.json')))
        need = 3 * len(L.OPTIMIZERS) * len(SEEDS)
        if n < need:
            print(f'extra phase skipped: main runs {n}/{need}')
            return []
        return extra_jobs()
    if phase == 'tune':
        return [('tune', TUNE_DATASET, o, lr, TUNE_SEED, TUNE_EPOCHS)
                for o in L.OPTIMIZERS for lr in L.LR_GRID[o]]
    lrs = tuned_lrs(out)
    assert lrs is not None, 'tuning not finished'
    return [('main', d, o, lrs[o], s, None)
            for d in ['MNIST', 'CIFAR10', 'CIFAR100'] for s in SEEDS for o in L.OPTIMIZERS]


def worker(rank, ngpu, jobs, out, data_root, smoke, deadline):
    dev = torch.device(f'cuda:{rank}') if ngpu > 0 else torch.device('cpu')
    if ngpu > 0:
        torch.cuda.set_device(dev)
    logf = open(os.path.join(out, f'log_worker{rank}.txt'), 'a')

    def log(m):
        line = time.strftime('%H:%M:%S ') + f'[gpu{rank}] ' + m
        print(line, flush=True); logf.write(line + '\n'); logf.flush()

    for i, (tag, d, o, lr, s, ep) in enumerate(jobs):
        if i % max(ngpu, 1) != rank:
            continue
        if time.time() > deadline:
            log('time budget reached; stopping (resume in the next session)')
            break
        t0 = time.time()
        r = L.run(d, o, lr, s, out, data_root, dev, epochs=ep, smoke=smoke, tag=tag, log=log)
        log(f"done {tag} {d} {o} lr={lr:g} s{s}: best-val epoch {r['best'].get('epoch')} "
            f"test top1={r['best'].get('te_acc1')} ({(time.time()-t0)/60:.1f} min)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', default='all', choices=['tune', 'main', 'extra', 'retuned', 'all'])
    ap.add_argument('--out', default='./fa_adam_out')
    ap.add_argument('--data', default='./data')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--retuned', action='store_true', help='v3e: after extra, also run the retuned phase')
    ap.add_argument('--hours', type=float, default=11.3, help='stop starting new runs after this')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ngpu = torch.cuda.device_count()
    deadline = time.time() + a.hours * 3600
    if a.smoke:
        L.DATASETS.update({k: (2, v[1], v[2]) for k, v in L.DATASETS.items()})
        global TUNE_EPOCHS, SEEDS
        TUNE_EPOCHS, SEEDS = 1, [0, 1]
    phases = (['tune', 'main', 'extra'] + (['retuned'] if a.retuned else [])) if a.phase == 'all' else [a.phase]
    for ph in phases:
        # download data once in the parent process
        for d in (['CIFAR10'] if ph in ('tune', 'extra') else ['MNIST', 'CIFAR10', 'CIFAR100']):
            L.get_data(d, a.data, smoke=True, workers=0)
        jobs = jobs_for(ph, a.out)
        if not jobs:
            continue
        print(f'phase {ph}: {len(jobs)} runs on {max(ngpu,1)} worker(s)', flush=True)
        if ngpu > 1:
            mp.spawn(worker, args=(ngpu, jobs, a.out, a.data, a.smoke, deadline), nprocs=ngpu, join=True)
        else:
            worker(0, ngpu, jobs, a.out, a.data, a.smoke, deadline)
        if time.time() > deadline:
            break
    if tuned_lrs(a.out):
        print('tuned LRs:', json.load(open(os.path.join(a.out, 'tuned_lr.json'))))
    n = len(glob.glob(os.path.join(a.out, 'main', '*.json')))
    print(f'main runs finished: {n} / {3 * len(L.OPTIMIZERS) * len(SEEDS)}')


if __name__ == '__main__':
    main()
