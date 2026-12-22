"""FA-Adam v2 experiment library (corrected protocol, 2026-12).

Changes with respect to the June-2026 Colab notebook (TestData.ipynb):
  1. Grunwald-Letnikov weights now carry the (-1)^k sign, as in the manuscript's
     definition. The previous unsigned variant is kept as an ablation
     ("FA-Adam-unsigned"): it is a positively weighted sum of past gradients.
  2. "AdaGL" is a re-implementation of Algorithm 1 of Chen, Zhang & Mu (preprint
     rs-3321326/v1; Neural Process. Lett. 56:106, 2024). The former "AdaGL" entry
     (FA-Adam with alpha fixed at 0.7) is kept as an ablation ("FA-Adam-fixed").
  3. A validation split is held out from the training set; the reported test
     accuracy is that of the epoch with the best validation accuracy.
  4. Learning rates are tuned per optimizer on the validation split.
  5. CIFAR-100 reports Top-1 (and Top-5).
  6. Five seeds.
  7. (v3, 2026-12-14) "AdaGL-0.9": AdaGL with order alpha = 0.9 as an additional
     baseline. With the published order 1.5 the truncated GL weights sum to
     prod_j (1 - alpha/j) = -0.009 < 0, so the expected update is an ascent
     direction; order 0.9 (as used by Raubitzek et al., arXiv:2608.14636) keeps the
     sum positive (0.013).
"""
import json, math, os, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

# ----------------------------------------------------------------------------
# Grunwald-Letnikov coefficients
# ----------------------------------------------------------------------------
def gl_weights(alpha, W, signed=True):
    """w_k = (-1)^k C(alpha, k), k = 0..W  (signed=True, the GL definition).
    signed=False gives C(alpha, k), the variant used in the June-2026 runs."""
    c = [1.0]
    for k in range(1, W + 1):
        c.append(c[-1] * (alpha - k + 1) / k)
    if signed:
        c = [((-1) ** k) * v for k, v in enumerate(c)]
    return c


class FAAdam(optim.Optimizer):
    """FA-Adam: Adam whose first moment is driven by a truncated GL fractional
    derivative of the gradient sequence; the order alpha adapts to the change
    in the training loss:  alpha_t = a_min + (a_max - a_min) * exp(-lam*|dL|).
    The second moment uses the raw gradient (as in the manuscript)."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), alpha_min=0.5,
                 alpha_max=0.95, lambda_decay=0.1, window=3, eps=1e-8,
                 signed=True, weight_decay=0.0):
        defaults = dict(lr=lr, betas=betas, alpha_min=alpha_min,
                        alpha_max=alpha_max, lambda_decay=lambda_decay,
                        window=window, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.signed = signed
        self._prev_loss = None
        self._alpha = alpha_max
        self.alpha_history = []

    def _update_alpha(self, loss_value):
        g = self.param_groups[0]
        if self._prev_loss is None:
            a = g['alpha_max']
        else:
            a = g['alpha_min'] + (g['alpha_max'] - g['alpha_min']) * \
                math.exp(-g['lambda_decay'] * abs(loss_value - self._prev_loss))
        self._prev_loss = loss_value
        self._alpha = a
        return a

    @torch.no_grad()
    def step(self, closure=None, current_loss=None):
        if current_loss is not None:
            self._update_alpha(float(current_loss))
        alpha = self._alpha
        self.alpha_history.append(alpha)
        for group in self.param_groups:
            b1, b2 = group['betas']
            W, eps, lr, wd = group['window'], group['eps'], group['lr'], group['weight_decay']
            w = gl_weights(alpha, W, self.signed)
            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad
                if wd:
                    g = g.add(p, alpha=wd)
                st = self.state[p]
                if not st:
                    st['step'] = 0
                    st['m'] = torch.zeros_like(p)
                    st['v'] = torch.zeros_like(p)
                    st['hist'] = []
                st['step'] += 1
                t = st['step']
                fg = g * w[0]
                for k, gp in enumerate(st['hist'], 1):
                    fg.add_(gp, alpha=w[k])
                st['hist'].insert(0, g.clone())
                if len(st['hist']) > W:
                    st['hist'].pop()
                st['m'].mul_(b1).add_(fg, alpha=1 - b1)
                st['v'].mul_(b2).addcmul_(g, g, value=1 - b2)
                mh = st['m'] / (1 - b1 ** t)
                vh = st['v'] / (1 - b2 ** t)
                p.addcdiv_(mh, vh.sqrt().add_(eps), value=-lr)
        return None


class AdaGL(optim.Optimizer):
    """Re-implementation of AdaGL (Chen, Zhang & Mu, 2024), Algorithm 1 of the
    preprint: GL fractional gradient over the current and the last `window`
    raw gradients (signed GL weights, order alpha), Adam-style first and second
    moments of the fractional gradient, and a step-size coefficient
    C_t = 0.5*|dg|/(1+|dg|) + 0.6 with dg = g_{t-1} - g_t (element-wise).
    Early steps use the gradients available so far. Reference alpha = 1.5,
    window = 10 (11 terms)."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), alpha=1.5,
                 window=10, eps=1e-8, weight_decay=0.0):
        defaults = dict(lr=lr, betas=betas, alpha=alpha, window=window, eps=eps,
                        weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None, current_loss=None):
        for group in self.param_groups:
            b1, b2 = group['betas']
            W, eps, lr, wd = group['window'], group['eps'], group['lr'], group['weight_decay']
            w = gl_weights(group['alpha'], W, signed=True)
            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad
                if wd:
                    g = g.add(p, alpha=wd)
                st = self.state[p]
                if not st:
                    st['step'] = 0
                    st['m'] = torch.zeros_like(p)
                    st['v'] = torch.zeros_like(p)
                    st['hist'] = []
                st['step'] += 1
                t = st['step']
                fg = g * w[0]
                for k, gp in enumerate(st['hist'], 1):
                    fg.add_(gp, alpha=w[k])
                if st['hist']:
                    dg = (st['hist'][0] - g).abs()
                    C = 0.5 * dg / (1 + dg) + 0.6
                else:
                    C = torch.full_like(g, 0.6)
                st['hist'].insert(0, g.clone())
                if len(st['hist']) > W:
                    st['hist'].pop()
                st['m'].mul_(b1).add_(fg, alpha=1 - b1)
                st['v'].mul_(b2).addcmul_(fg, fg, value=1 - b2)
                mh = st['m'] / (1 - b1 ** t)
                vh = st['v'] / (1 - b2 ** t)
                p.addcdiv_(C * mh, vh.sqrt().add_(eps), value=-lr)
        return None


OPTIMIZERS = ['FA-Adam', 'FA-Adam-unsigned', 'FA-Adam-fixed', 'AdaGL',
              'Adam', 'AdamW', 'SGD-M', 'AdaGL-0.9']

# learning-rate grids searched on the validation split (one seed)
LR_GRID = {
    'FA-Adam': [3e-4, 1e-3, 3e-3], 'FA-Adam-unsigned': [3e-4, 1e-3, 3e-3],
    'FA-Adam-fixed': [3e-4, 1e-3, 3e-3], 'AdaGL': [3e-4, 1e-3, 3e-3],
    'Adam': [3e-4, 1e-3, 3e-3], 'AdamW': [3e-4, 1e-3, 3e-3],
    'SGD-M': [0.01, 0.03, 0.1],
    'AdaGL-0.9': [3e-4, 1e-3, 3e-3],
}


def make_optimizer(name, params, lr):
    if name == 'FA-Adam':
        return FAAdam(params, lr=lr, signed=True)
    if name == 'FA-Adam-unsigned':
        return FAAdam(params, lr=lr, signed=False)
    if name == 'FA-Adam-fixed':
        return FAAdam(params, lr=lr, alpha_min=0.7, alpha_max=0.7,
                      lambda_decay=0.0, signed=True)
    if name == 'AdaGL':
        return AdaGL(params, lr=lr)
    if name == 'AdaGL-0.9':
        return AdaGL(params, lr=lr, alpha=0.9)
    if name == 'Adam':
        return optim.Adam(params, lr=lr)
    if name == 'AdamW':
        return optim.AdamW(params, lr=lr, weight_decay=0.01)
    if name == 'SGD-M':
        return optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
    raise ValueError(name)


# ----------------------------------------------------------------------------
# Models and data
# ----------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(256, 10))

    def forward(self, x):
        return self.net(x)


def resnet18_cifar(nc):
    m = torchvision.models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(512, nc)
    return m


DATASETS = {
    # name: (epochs, n_classes, val_size)
    'MNIST': (20, 10, 5000),
    'CIFAR10': (40, 10, 5000),
    'CIFAR100': (40, 100, 5000),
}
SPLIT_SEED = 2026


def get_data(name, root, batch=128, smoke=False, workers=2):
    if name == 'MNIST':
        tf = T.Compose([T.ToTensor(), T.Normalize((0.1307,), (0.3081,))])
        tr = torchvision.datasets.MNIST(root, True, download=True, transform=tf)
        trv = torchvision.datasets.MNIST(root, True, download=True, transform=tf)
        te = torchvision.datasets.MNIST(root, False, download=True, transform=tf)
    else:
        C = torchvision.datasets.CIFAR10 if name == 'CIFAR10' else torchvision.datasets.CIFAR100
        mean, std = ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)) if name == 'CIFAR10' \
            else ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))
        tr_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                           T.ToTensor(), T.Normalize(mean, std)])
        te_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        tr = C(root, True, download=True, transform=tr_tf)
        trv = C(root, True, download=True, transform=te_tf)   # validation without augmentation
        te = C(root, False, download=True, transform=te_tf)
    n = len(tr)
    nval = DATASETS[name][2]
    perm = np.random.RandomState(SPLIT_SEED).permutation(n)
    val_idx, tr_idx = perm[:nval], perm[nval:]
    if smoke:
        tr_idx, val_idx = tr_idx[:512], val_idx[:256]
        te = Subset(te, list(range(256)))
    tr_ld = DataLoader(Subset(tr, tr_idx), batch, shuffle=True, num_workers=workers,
                       pin_memory=True, drop_last=True, persistent_workers=workers > 0)
    va_ld = DataLoader(Subset(trv, val_idx), 512, shuffle=False, num_workers=workers)
    te_ld = DataLoader(te, 512, shuffle=False, num_workers=workers)
    return tr_ld, va_ld, te_ld


def model_for(name):
    if name == 'MNIST':
        return MLP()
    return resnet18_cifar(DATASETS[name][1])


# ----------------------------------------------------------------------------
# Training / evaluation
# ----------------------------------------------------------------------------
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    n = c1 = c5 = 0
    loss = 0.0
    crit = nn.CrossEntropyLoss(reduction='sum')
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            out = model(x)
        out = out.float()
        loss += crit(out, y).item()
        top = out.topk(min(5, out.shape[1]), 1).indices
        c1 += (top[:, 0] == y).sum().item()
        c5 += (top == y[:, None]).any(1).sum().item()
        n += y.numel()
    return loss / n, 100 * c1 / n, 100 * c5 / n


def run(dataset, opt_name, lr, seed, out_dir, data_root, device, epochs=None,
        smoke=False, tag='main', log=print):
    """One training run. Result JSON in out_dir/<tag>/<dataset>_<opt>_lr<lr>_s<seed>.json.
    A checkpoint is written every 5 epochs so that a run cut off by the session
    limit resumes where it stopped."""
    key = f"{dataset}_{opt_name}_lr{lr:g}_s{seed}"
    rdir = os.path.join(out_dir, tag); os.makedirs(rdir, exist_ok=True)
    cdir = os.path.join(out_dir, 'ckpt'); os.makedirs(cdir, exist_ok=True)
    rfile = os.path.join(rdir, key + '.json')
    if os.path.exists(rfile):
        return json.load(open(rfile))
    epochs = epochs or DATASETS[dataset][0]
    set_seed(seed)
    tr_ld, va_ld, te_ld = get_data(dataset, data_root, smoke=smoke,
                                   workers=0 if smoke else 2)
    model = model_for(dataset).to(device)
    opt = make_optimizer(opt_name, model.parameters(), lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == 'cuda')
    crit = nn.CrossEntropyLoss()
    hist = dict(tr_loss=[], va_loss=[], va_acc1=[], va_acc5=[], te_acc1=[], te_acc5=[],
                ep_time=[], alpha=[])
    start = 1
    ck = os.path.join(cdir, key + ('' if tag in ('tune', 'main') else '_' + tag) + '.pt')  # v3d: no clash between phases
    best = dict(va_acc1=-1)
    if os.path.exists(ck):
        s = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(s['model']); opt.load_state_dict(s['opt'])
        sched.load_state_dict(s['sched']); scaler.load_state_dict(s['scaler'])
        hist, best, start = s['hist'], s['best'], s['epoch'] + 1
        if isinstance(opt, FAAdam):
            opt._prev_loss, opt._alpha = s.get('fa_state', (None, opt._alpha))
        torch.set_rng_state(s['rng_cpu'].cpu())  # v3c: map_location moved it to the GPU
        log(f"  resume {key} from epoch {start}")
    for ep in range(start, epochs + 1):
        model.train(); t0 = time.time(); tl = 0.0; nb = 0; diverged = False
        for x, y in tr_ld:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                loss = crit(model(x), y)
            if not torch.isfinite(loss):
                diverged = True; break
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if isinstance(opt, (FAAdam, AdaGL)):
                # skip steps whose gradients overflowed in fp16, as GradScaler.step would
                if any(p.grad is not None and not torch.isfinite(p.grad).all()
                       for p in model.parameters()):
                    scaler.update(); continue
                opt.step(current_loss=loss.item())
                scaler.update()
            else:
                scaler.step(opt); scaler.update()
            tl += loss.item(); nb += 1
        sched.step()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        ept = time.time() - t0
        if diverged:
            hist['diverged_epoch'] = ep
            log(f"  {key}: loss diverged at epoch {ep}")
            break
        vl, va1, va5 = evaluate(model, va_ld, device)
        _, te1, te5 = evaluate(model, te_ld, device)
        for k, v in zip(['tr_loss', 'va_loss', 'va_acc1', 'va_acc5', 'te_acc1', 'te_acc5', 'ep_time'],
                        [tl / max(nb, 1), vl, va1, va5, te1, te5, ept]):
            hist[k].append(v)
        if isinstance(opt, FAAdam):
            hist['alpha'].append(float(np.mean(opt.alpha_history))); opt.alpha_history.clear()
        if va1 > best['va_acc1']:
            best = dict(epoch=ep, va_acc1=va1, va_acc5=va5, te_acc1=te1, te_acc5=te5)
        if ep % max(1, epochs // 4) == 0 or ep == epochs:
            log(f"  {key} ep {ep}/{epochs} loss={tl / max(nb,1):.4f} val={va1:.2f} test={te1:.2f} t={ept:.1f}s")
        if ep % 5 == 0 and ep < epochs:
            fa_state = (opt._prev_loss, opt._alpha) if isinstance(opt, FAAdam) else None
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            scaler=scaler.state_dict(), hist=hist, best=best, epoch=ep,
                            fa_state=fa_state, rng_cpu=torch.get_rng_state()), ck)
    res = dict(dataset=dataset, optimizer=opt_name, lr=lr, seed=seed, epochs=epochs,
               best=best, final_te_acc1=hist['te_acc1'][-1] if hist['te_acc1'] else None,
               mean_ep_time=float(np.mean(hist['ep_time'])) if hist['ep_time'] else None,
               diverged=('diverged_epoch' in hist), hist=hist,
               device=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu')
    json.dump(res, open(rfile, 'w'))
    if os.path.exists(ck):
        os.remove(ck)
    return res
