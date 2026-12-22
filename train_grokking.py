# /// script
# dependencies = [
#   "nGPT-pytorch",
#   "fire",
#   "torch"
# ]
# ///

# modular arithmetic grokking: nGPT (hypersphere) vs eGPT (euclidean) vs hGPT (hyperbolic)

from statistics import mean, pstdev
from typing import NamedTuple

import fire
import torch
import torch.nn.functional as F

from nGPT_pytorch import nGPT, eGPT, hGPT

# constants

TASK_TRAIN_FRACS = dict(
    add = 0.45,
    sub = 0.55,
    mul = 0.50,
    div = 0.55
)

MODELS = dict(
    ngpt = nGPT,
    egpt = eGPT,
    hgpt = hGPT
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def cast_tuple(t):
    if isinstance(t, str):
        return tuple(s.strip() for s in t.split(',') if s.strip())
    return t if isinstance(t, (tuple, list)) else (t,)

def default_device():
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'

def fmt_steps(values, max_steps):
    ok = [v for v in values if exists(v)]
    if not ok:
        return f'>{max_steps} (0/{len(values)})'
    return f'{mean(ok):.0f}±{pstdev(ok):.0f} ({len(ok)}/{len(values)})'

def mean_if_all(values):
    return mean(values) if values and all(map(exists, values)) else None

# data

def make_modular_task(task, prime = 53, train_frac = 0.45, seed = 0):
    assert task in TASK_TRAIN_FRACS, f'unknown task {task!r}'

    vals = torch.arange(1 if task in ('mul', 'div') else 0, prime)
    a = vals.repeat_interleave(len(vals))
    b = vals.repeat(len(vals))

    if task == 'add':
        y = (a + b) % prime
    elif task == 'sub':
        y = (a - b) % prime
    elif task == 'mul':
        y = (a * b) % prime
    else:
        inv = torch.tensor([pow(v, prime - 2, prime) for v in range(prime)])
        y = (a * inv[b]) % prime

    tokens = torch.stack((a, b, torch.full_like(a, prime)), dim = -1)
    perm = torch.randperm(len(tokens), generator = torch.Generator().manual_seed(seed))
    n_train = int(train_frac * len(tokens))

    return tokens[perm[:n_train]], y[perm[:n_train]], tokens[perm[n_train:]], y[perm[n_train:]]

# training

class TrialResult(NamedTuple):
    tr99: int | None
    val50: int | None
    val95: int | None
    val99: int | None
    best_acc: float

def is_no_decay(name, param):
    return param.ndim <= 1 or any(k in name for k in ('scale', 'norm', 'curvature'))

def make_optimizer(model, lr = 2e-3, wd = 1.0):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if is_no_decay(name, p) else decay).append(p)

    return torch.optim.AdamW([
        dict(params = decay, weight_decay = wd),
        dict(params = no_decay, weight_decay = 0.)
    ], lr = lr, foreach = True)

def run_trial(task, model_name, seed, *, prime, train_frac, dim, depth, heads, lr, wd, max_steps, eval_every, stop_at_acc, device):
    dev = torch.device(device)
    x_tr, y_tr, x_val, y_val = (t.to(dev) for t in make_modular_task(task, prime, train_frac, seed = 900 + seed))

    torch.manual_seed(seed)
    model = MODELS[model_name](
        num_tokens = prime + 1,
        dim = dim,
        depth = depth,
        heads = heads,
        dim_head = dim // heads
    ).to(dev)

    opt = make_optimizer(model, lr = lr, wd = wd)

    tr99 = val50 = val95 = val99 = None
    best_acc = 0.

    for step in range(1, max_steps + 1):
        loss = F.cross_entropy(model(x_tr)[:, -1, :prime], y_tr)
        opt.zero_grad(set_to_none = True)
        loss.backward()
        opt.step()

        if step % eval_every != 0:
            continue

        model.eval()
        with torch.no_grad():
            tr_acc = (model(x_tr)[:, -1, :prime].argmax(dim = -1) == y_tr).float().mean().item()
            val_acc = (model(x_val)[:, -1, :prime].argmax(dim = -1) == y_val).float().mean().item()
        model.train()

        best_acc = max(best_acc, val_acc)
        if not exists(tr99)  and tr_acc  >= 0.99: tr99  = step
        if not exists(val50) and val_acc >= 0.50: val50 = step
        if not exists(val95) and val_acc >= 0.95: val95 = step
        if not exists(val99) and val_acc >= stop_at_acc:
            val99 = step
            break

    return TrialResult(tr99, val50, val95, val99, best_acc)

# experiment

def train(
    tasks = ('add',),
    models = ('ngpt', 'egpt', 'hgpt'),
    prime = 53,
    dim = 128,
    depth = 1,
    heads = 4,
    lr = 2e-3,
    weight_decay = 1.0,
    max_steps = 4000,
    eval_every = 100,
    seeds = 3,
    stop_at_acc = 0.99,
    device = None
):
    device = default(device, default_device())
    tasks = cast_tuple(tasks)
    models = tuple(name.lower() for name in cast_tuple(models))

    for task in tasks:
        print(f'\n=== {task} mod {prime} (train={TASK_TRAIN_FRACS[task]:.0%}, stop>={stop_at_acc:.0%}, device={device}) ===')

        grouped = {}
        for name in models:
            grouped[name] = [
                run_trial(
                    task, name, seed,
                    prime = prime, train_frac = TASK_TRAIN_FRACS[task],
                    dim = dim, depth = depth, heads = heads,
                    lr = lr, wd = weight_decay,
                    max_steps = max_steps, eval_every = eval_every,
                    stop_at_acc = stop_at_acc, device = device
                )
                for seed in range(seeds)
            ]

        base99 = mean_if_all([r.val99 for r in grouped.get('egpt', ())])

        print(f"{'model':<8} {'tr99':<16} {'val50':<16} {'val95':<16} {'val99':<16} {'best':>7} {'vs egpt':>8}")
        for name, rows in grouped.items():
            *step_cols, bests = zip(*rows)
            m99 = mean_if_all(step_cols[-1])
            speedup = f'{base99 / m99:.2f}x' if (exists(base99) and exists(m99) and name != 'egpt') else '-'
            cols = ' '.join(f'{fmt_steps(col, max_steps):<16}' for col in step_cols)
            print(f'{name:<8} {cols} {mean(bests) * 100:6.1f}% {speedup:>8}')

if __name__ == '__main__':
    fire.Fire(train)
