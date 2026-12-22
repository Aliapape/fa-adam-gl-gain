import sys, os, json, glob, torch
from torch.utils.data import TensorDataset, DataLoader
sys.path.insert(0, '.')
import fa_lib as L
def fake(name, root, batch=128, smoke=False, workers=0):
    g = torch.Generator().manual_seed(0); nc = L.DATASETS[name][1]
    shp = (1, 28, 28) if name == 'MNIST' else (3, 32, 32)
    mk = lambda n: TensorDataset(torch.randn(n, *shp, generator=g), torch.randint(0, nc, (n,), generator=g))
    return DataLoader(mk(256), 64, shuffle=True, drop_last=True), DataLoader(mk(64), 64), DataLoader(mk(64), 64)
L.get_data = fake
L.resnet18_cifar_orig = L.resnet18_cifar
import torch.nn as nn
L.model_for = lambda n: L.MLP() if n == 'MNIST' else nn.Sequential(nn.Flatten(), nn.Linear(3072, L.DATASETS[n][1]))
import run_all as R
sys.argv = ['x', '--smoke', '--phase', 'all', '--retuned', '--out', 'out', '--data', 'd']
R.main()
print('tune', len(glob.glob('out/tune/*.json')), 'main', len(glob.glob('out/main/*.json')), 'ext', len(glob.glob('out/tune_ext/*.json')),
      'control', len(glob.glob('out/control/*.json')), 'retuned', len(glob.glob('out/main_retuned/*.json')))
print(open('out/retuned_lr.json').read())
