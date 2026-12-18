"""Shared CoOp context and residual CLIP adapter.

Prompt assembly follows Kaiyang Zhou's CoOp (MIT, 2021).
The pretrained encoders are always frozen; gradients through text operations
are retained so the shared context can learn.
"""
import torch
from torch import nn
from torch.nn import functional as F


class Adapter(nn.Module):
    def __init__(self, dim=512, reduction=4, rho=0.2):
        super().__init__()
        self.rho = rho
        self.net = nn.Sequential(nn.Linear(dim, dim // reduction, bias=False),
                                 nn.ReLU(inplace=True), nn.Linear(dim // reduction, dim, bias=False))

    def forward(self, x):
        return x + self.rho * self.net(x)


class APCLIP(nn.Module):
    def __init__(self, clip_model, n_ctx=4, rho=0.2, prompt_learning=True, image_adapter=True):
        super().__init__()
        self.clip = clip_model.float().eval()
        self.clip.requires_grad_(False)
        if self.clip.text_projection.shape[-1] != 512:
            raise ValueError("CRAFT-X requires CLIP ViT-B/32 with 512-D embeddings")
        self.n_ctx = n_ctx
        self.prompt_learning = prompt_learning
        self.image_adapter = image_adapter
        self.ctx = nn.Parameter(torch.empty(n_ctx, self.clip.ln_final.weight.numel()))
        nn.init.normal_(self.ctx, std=0.02)
        self.adapter = Adapter(rho=rho)
        self.ctx.requires_grad_(prompt_learning)
        self.adapter.requires_grad_(image_adapter)

    def train(self, mode=True):
        super().train(mode)
        self.clip.eval()
        return self

    def encode_image(self, images):
        with torch.no_grad():
            features = F.normalize(self.clip.encode_image(images).float(), dim=-1)
        return F.normalize(self.adapter(features), dim=-1) if self.image_adapter else features

    def encode_text(self, classnames):
        from ._clip import tokenize
        if not classnames or len(set(classnames)) != len(classnames):
            raise ValueError("Provide a nonempty, unique, ordered category vocabulary")
        names = [name.replace('_', ' ') for name in classnames]
        prefix = ' '.join(['X'] * self.n_ctx) if self.prompt_learning else 'a photo of a'
        tokens = tokenize([f'{prefix} {name}.' for name in names]).to(self.ctx.device)
        with torch.no_grad():
            embedded = self.clip.token_embedding(tokens).float()
        if self.prompt_learning:
            embedded = torch.cat((embedded[:, :1], self.ctx.unsqueeze(0).expand(len(names), -1, -1),
                                  embedded[:, 1 + self.n_ctx:]), dim=1)
        x = embedded + self.clip.positional_embedding.float()
        x = self.clip.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        x = self.clip.ln_final(x).float()
        x = x[torch.arange(len(names), device=x.device), tokens.argmax(dim=-1)] @ self.clip.text_projection
        return F.normalize(x, dim=-1)

    def forward(self, images, classnames):
        return self.clip.logit_scale.exp() * self.encode_image(images) @ self.encode_text(classnames).T

    def adaptation_state(self):
        return {'ctx': self.ctx.detach().cpu(),
                'adapter': {k: v.detach().cpu() for k, v in self.adapter.state_dict().items()},
                'n_ctx': self.n_ctx, 'rho': self.adapter.rho,
                'prompt_learning': self.prompt_learning, 'image_adapter': self.image_adapter}

    def load_adaptation(self, state):
        if tuple(state['ctx'].shape) != tuple(self.ctx.shape):
            raise ValueError("Context length/width does not match the checkpoint")
        with torch.no_grad():
            self.ctx.copy_(state['ctx'])
        self.adapter.load_state_dict(state['adapter'], strict=True)
