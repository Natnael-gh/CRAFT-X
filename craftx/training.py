"""Source-only optimization, checkpoint selection and resumable epoch boundaries."""
import random
from pathlib import Path
import torch
import numpy as np


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metrics(confusion):
    c = confusion.double()
    tp = c.diag()
    f1 = 2 * tp / (c.sum(0) + c.sum(1)).clamp_min(1)
    return {'accuracy': (tp.sum() / c.sum().clamp_min(1)).item(), 'macro_f1': f1.mean().item()}


def save_checkpoint(path, payload, optimizer, scheduler, generator):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(payload, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                   torch_rng=torch.get_rng_state(), generator_rng=generator.get_state(),
                   python_rng=random.getstate(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    temp = path.with_suffix('.tmp')
    torch.save(payload, temp)
    temp.replace(path)


def restore_training(checkpoint, optimizer, scheduler, generator):
    optimizer.load_state_dict(checkpoint['optimizer'])
    scheduler.load_state_dict(checkpoint['scheduler'])
    torch.set_rng_state(checkpoint['torch_rng'])
    generator.set_state(checkpoint['generator_rng'])
    random.setstate(checkpoint['python_rng'])
    if torch.cuda.is_available() and checkpoint.get('cuda_rng'):
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
    return checkpoint['epoch'], checkpoint['best_macro_f1']


def schedule(optimizer, epochs, warmup=0):
    if not warmup:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    if warmup >= epochs:
        raise ValueError('Warmup must be shorter than training')
    # Each group reaches its configured LR after the constant warmup.
    factors = [1e-5 / g['lr'] for g in optimizer.param_groups]
    warm = torch.optim.lr_scheduler.LambdaLR(optimizer, [lambda e, f=f: f for f in factors])
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs - warmup)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, [warm, cosine], milestones=[warmup])
