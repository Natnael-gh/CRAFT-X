"""Frozen encoders and the single-image prediction API."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T
from .apclip import APCLIP
from .checkpoints import apclip_state, lora_export, load_head_state, load_checkpoint
from .data import sha256
from .tqcf import make_head


class QVLoRA(nn.Module):
    def __init__(self, qkv, rank, alpha, dropout):
        super().__init__()
        self.qkv = qkv
        dim = qkv.in_features
        if qkv.out_features != 3 * dim:
            raise ValueError('Expected fused Q/K/V projection')
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.q_A = nn.Linear(dim, rank, bias=False)
        self.q_B = nn.Linear(rank, dim, bias=False)
        self.v_A = nn.Linear(dim, rank, bias=False)
        self.v_B = nn.Linear(rank, dim, bias=False)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        z = self.dropout(x)
        return torch.cat((q + self.q_B(self.q_A(z)) * self.scale, k,
                          v + self.v_B(self.v_A(z)) * self.scale), dim=-1)


def install_lora(model, export):
    for block in model.blocks:
        block.attn.qkv = QVLoRA(block.attn.qkv, **export['lora_config'])
    expected = {k for k in model.state_dict() if any('.' + p + '.' in k for p in ('q_A', 'q_B', 'v_A', 'v_B'))}
    state = export['lora_state_dict']
    if set(state) != expected:
        raise ValueError('LoRA keys do not match every Q/V block in this backbone')
    current = model.state_dict()
    for key, value in state.items():
        if current[key].shape != value.shape:
            raise ValueError(f'LoRA shape mismatch: {key}')
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or set(missing) != set(model.state_dict()) - expected:
        raise ValueError('LoRA load changed or missed backbone keys')
    return model


def clip_branch(checkpoint, adaptation=None, legacy_adapter=None, trusted=False, **settings):
    from ._clip import load
    model, transform = load(str(checkpoint), device='cpu', jit=False)
    if tuple(model.visual.conv1.weight.shape[-2:]) != (32, 32):
        raise ValueError('Expected OpenAI CLIP ViT-B/32 weights')
    state = None
    if adaptation:
        state, _ = apclip_state(adaptation, legacy_adapter, trusted)
        settings = {k: state[k] for k in ('n_ctx', 'rho', 'prompt_learning', 'image_adapter')}
    branch = APCLIP(model, **settings)
    if state:
        branch.load_adaptation(state)
    return branch, transform


def dino_branch(repo, checkpoint, backbone='dinov2', adapter=None, trusted=False):
    size = 518 if backbone == 'dinov2' else 512
    if backbone == 'dinov2':
        model = torch.hub.load(str(repo), 'dinov2_vitb14_reg', source='local', pretrained=False, img_size=size)
        archive = load_checkpoint(checkpoint, trusted)
        candidates = [archive[k] for k in ('model', 'student', 'teacher', 'state_dict')
                      if isinstance(archive.get(k), dict)] + [archive]
        state = None
        for candidate in candidates:
            for prefix in ('', 'module.backbone.', 'backbone.', 'module.',
                           'student.backbone.', 'teacher.backbone.'):
                trial = ({k[len(prefix):]: v for k, v in candidate.items() if k.startswith(prefix)}
                         if prefix else candidate)
                if {'cls_token', 'pos_embed', 'patch_embed.proj.weight'} <= trial.keys():
                    state = trial
                    break
            if state is not None:
                break
        if state is None:
            raise ValueError('No DINOv2 backbone state found in checkpoint')
        target = model.state_dict()['pos_embed']
        source = state['pos_embed']
        if source.shape != target.shape:
            n0, n1 = source.shape[1] - 1, target.shape[1] - 1
            g0, g1 = int(n0 ** .5), int(n1 ** .5)
            if g0 * g0 != n0 or g1 * g1 != n1 or source.shape[-1] != target.shape[-1]:
                raise ValueError('Unsupported DINOv2 positional embedding grid')
            patches = source[:, 1:].reshape(1, g0, g0, -1).permute(0, 3, 1, 2)
            patches = F.interpolate(patches.float(), size=(g1, g1), mode='bicubic', align_corners=False)
            state = dict(state, pos_embed=torch.cat((source[:, :1].float(),
                         patches.permute(0, 2, 3, 1).reshape(1, n1, -1)), dim=1).to(target.dtype))
        model.load_state_dict(state, strict=True)
    elif backbone == 'dinov3':
        model = torch.hub.load(str(repo), 'dinov3_vitb16', source='local', weights=str(checkpoint))
    else:
        raise ValueError('Backbone must be dinov2 or dinov3')
    if getattr(model, 'embed_dim', None) != 768:
        raise ValueError('Expected a 768-dimensional ViT-B encoder')
    if adapter:
        install_lora(model, lora_export(adapter, backbone, trusted))
    transform = T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor(),
                           T.Normalize((.485, .456, .406), (.229, .224, .225))])
    return model.eval().requires_grad_(False), transform


def dino_features(model, images):
    output = model.forward_features(images)
    if isinstance(output, dict):
        output = next((output[k] for k in ('x_norm_clstoken', 'x_norm_cls_token', 'cls_token') if k in output), None)
    elif isinstance(output, (tuple, list)):
        output = output[0]
    if output is None or output.ndim != 2 or output.shape[-1] != 768:
        raise ValueError('DINO forward_features must provide a 768-D global CLS descriptor')
    return F.normalize(output.float(), dim=-1)


class Predictor:
    def __init__(self, apclip, dino, head, clip_transform, dino_transform, device):
        self.apclip, self.dino, self.head = [m.to(device).eval().requires_grad_(False) for m in (apclip, dino, head)]
        self.clip_transform, self.dino_transform, self.device = clip_transform, dino_transform, device

    @torch.inference_mode()
    def predict(self, image, classnames):
        image = image.convert('RGB')
        c = self.apclip.encode_image(self.clip_transform(image).unsqueeze(0).to(self.device))
        d = dino_features(self.dino, self.dino_transform(image).unsqueeze(0).to(self.device))
        text = self.apclip.encode_text(classnames)
        scores, attention = self.head(d, c, text, return_attention=True)
        return {'label': classnames[scores.argmax(-1).item()], 'classes': list(classnames),
                'scores': scores[0].cpu(), 'view_weights': attention[0].cpu()}


def load_model(*, clip_checkpoint, apclip_checkpoint, dino_repo, dino_checkpoint,
               fusion_checkpoint, lora_checkpoint=None, backbone='dinov2', device='cpu',
               legacy_adapter=None, trusted_legacy=False):
    metadata = load_checkpoint(fusion_checkpoint, trusted_legacy)
    config = metadata.get('config', {'mode': 'tqcf', 'projection_seed': metadata.get('projection_seed', 1)})
    if config.get('backbone', backbone) != backbone:
        raise ValueError('Fusion checkpoint and requested DINO backbone differ')
    if config.get('requires_lora', False) and not lora_checkpoint:
        raise ValueError('Fusion checkpoint requires its adapted DINO branch')
    known = metadata.get('inputs_sha256', {})
    provided = {'clip': clip_checkpoint, 'apclip': apclip_checkpoint, 'dino': dino_checkpoint,
                **({'lora': lora_checkpoint} if lora_checkpoint else {})}
    for key, expected in known.items():
        if key not in provided or sha256(provided[key]) != expected:
            raise ValueError(f'Fusion checkpoint input mismatch: {key}')
    legacy_files = metadata.get('identity', {}).get('files', {})
    if legacy_files:
        allowed = set(legacy_files.values())
        for key, path in {k: v for k, v in {'apclip': apclip_checkpoint, 'dino': dino_checkpoint,
                            'lora': lora_checkpoint, 'legacy_adapter': legacy_adapter}.items() if v}.items():
            if sha256(path) not in allowed:
                raise ValueError(f'Legacy fusion checkpoint input mismatch: {key}')
    head = make_head(config)
    load_head_state(fusion_checkpoint, head, trusted_legacy)
    ap, ct = clip_branch(clip_checkpoint, apclip_checkpoint, legacy_adapter, trusted_legacy)
    dino, dt = dino_branch(dino_repo, dino_checkpoint, backbone, lora_checkpoint, trusted_legacy)
    return Predictor(ap, dino, head, ct, dt, device)
