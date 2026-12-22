"""Rebuilds per-run result files (scalar fields only, no 'hist') from per_run_all.csv, which was copied from the
Kaggle output of fa-adam-kaggle-v2 Version 4 (checksum verified). Lets make_results_*.py read them unchanged."""
import csv, json, os, sys
src, out = sys.argv[1], sys.argv[2]
for r in csv.DictReader(open(src)):
    d = os.path.join(out, r['tag']); os.makedirs(d, exist_ok=True)
    lr = float(r['lr'])
    j = dict(dataset=r['dataset'], optimizer=r['optimizer'], lr=lr, seed=int(r['seed']), epochs=int(r['epochs']),
             best=dict(epoch=int(r['best_epoch']), va_acc1=float(r['va1']), va_acc5=float(r['va5']),
                       te_acc1=float(r['te1']), te_acc5=float(r['te5'])),
             final_te_acc1=float(r['final_te1']), mean_ep_time=float(r['mean_ep_time']), diverged=r['diverged'] == '1')
    json.dump(j, open(os.path.join(d, f"{r['dataset']}_{r['optimizer']}_lr{lr:g}_s{r['seed']}.json"), 'w'), indent=1)
