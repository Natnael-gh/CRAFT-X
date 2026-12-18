"""TQCF and explicit representation-level controls."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def fixed_bridge(input_dim=768, output_dim=512, seed=1):
    if input_dim < output_dim:
        raise ValueError('Semi-orthogonal bridge requires input_dim >= output_dim')
    g = torch.Generator(device='cpu').manual_seed(seed)
    return torch.linalg.qr(torch.randn(input_dim, output_dim, generator=g), mode='reduced')[0]


def attention_entropy(weights):
    p = weights.clamp_min(1e-8)
    return -(p * p.log()).sum(dim=-1).mean()


class TQCF(nn.Module):
    def __init__(self, dino_dim=768, fusion_dim=512, projection_seed=1):
        super().__init__()
        self.register_buffer('dino_bridge', fixed_bridge(dino_dim, fusion_dim, projection_seed))
        self.q_proj = nn.Linear(fusion_dim, fusion_dim, bias=False)
        self.k_proj = nn.Linear(fusion_dim, fusion_dim, bias=False)
        self.v_proj = nn.Linear(fusion_dim, fusion_dim, bias=False)
        self.scale = math.sqrt(fusion_dim)

    def forward(self, dino, clip, text, return_attention=False):
        d = F.normalize(dino.float() @ self.dino_bridge, dim=-1)
        c, t = F.normalize(clip.float(), dim=-1), F.normalize(text.float(), dim=-1)
        views = torch.stack((d, c), dim=1)
        alpha = torch.softmax(torch.einsum('cd,bvd->bcv', self.q_proj(t), self.k_proj(views)) / self.scale, dim=-1)
        fused = F.normalize(torch.einsum('bcv,bvd->bcd', alpha, self.v_proj(views)), dim=-1)
        scores = torch.einsum('bcd,cd->bc', fused, t)
        return (scores, alpha) if return_attention else scores


class ProjectedControl(nn.Module):
    """Learned linear heads for fixed 50/50 fusion or DINO-only scoring.

    These are fresh controls; DINO-only here is not the original adaptation head.
    """
    def __init__(self, mode='fixed', dino_dim=768, fusion_dim=512):
        super().__init__()
        if mode not in ('fixed', 'dino_only'):
            raise ValueError(mode)
        self.mode = mode
        self.dino_head = nn.Linear(dino_dim, fusion_dim)
        self.text_head = nn.Linear(fusion_dim, fusion_dim)
        self.clip_head = nn.Linear(fusion_dim, fusion_dim) if mode == 'fixed' else None

    def forward(self, dino, clip, text, return_attention=False):
        d = F.normalize(self.dino_head(F.normalize(dino.float(), dim=-1)), dim=-1)
        t = F.normalize(self.text_head(F.normalize(text.float(), dim=-1)), dim=-1)
        if self.mode == 'fixed':
            c = F.normalize(self.clip_head(F.normalize(clip.float(), dim=-1)), dim=-1)
            d = F.normalize(0.5 * d + 0.5 * c, dim=-1)
        scores = d @ t.T
        w = [0.5, 0.5] if self.mode == 'fixed' else [1., 0.]
        alpha = scores.new_tensor(w).view(1, 1, 2).expand(d.size(0), t.size(0), 2)
        return (scores, alpha) if return_attention else scores


def make_head(config):
    mode = config.get('mode', 'tqcf')
    if mode == 'tqcf':
        return TQCF(projection_seed=config.get('projection_seed', 1))
    return ProjectedControl(mode)
