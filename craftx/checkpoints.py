"""Portable weights and import compatibility; no adaptation heads are imported."""
from pathlib import Path
import torch
from .data import sha256


def load_checkpoint(path, trusted_legacy=False):
    # Legacy PyTorch optimizer archives can contain Python objects. Opt-in only.
    return torch.load(path, map_location='cpu', weights_only=not trusted_legacy)


def apclip_state(path, adapter_path=None, trusted_legacy=False):
    c = load_checkpoint(path, trusted_legacy)
    if c.get('format') == 'craftx-apclip-v1':
        return c['adaptation'], c
    if not adapter_path:
        raise ValueError('Legacy CoOp import requires both prompt and adapter checkpoints')
    ctx = c['state_dict']['ctx']
    if ctx.ndim != 2 or ctx.shape[1] != 512:
        raise ValueError('Only shared 512-D CoOp contexts are supported')
    a = load_checkpoint(adapter_path, trusted_legacy)
    state = a.get('state_dict', a)
    cleaned = {}
    for key, value in state.items():
        for prefix in ('module.adapter.', 'adapter.', 'module.'):
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        cleaned[key] = value
    return {'ctx': ctx, 'adapter': cleaned, 'n_ctx': ctx.shape[0], 'rho': 0.2,
            'prompt_learning': True, 'image_adapter': True}, c


def lora_export(path, backbone='dinov2', trusted_legacy=False):
    c = load_checkpoint(path, trusted_legacy)
    formats = {'craftx-lora-v1', 'triview_dinov2_qv_lora_v1', 'triview_dinov3_qv_lora_v1'}
    if c.get('format') not in formats:
        raise ValueError(f'Unsupported LoRA checkpoint format: {c.get("format")}')
    actual = c.get('backbone', 'dinov3' if 'dinov3' in c['format'] else 'dinov2')
    if actual != backbone:
        raise ValueError(f'Backbone mismatch: {actual} adapter for {backbone}')
    expected_size = 518 if backbone == 'dinov2' else 512
    if c.get('image_size') != expected_size:
        raise ValueError(f'Expected {expected_size}-pixel preprocessing')
    if c.get('search_provenance', {}).get('smoke_batches', 0):
        raise ValueError('Smoke-training adapter is not a release checkpoint')
    state = c['lora_state_dict']
    if not state or any(not isinstance(v, torch.Tensor) or v.ndim != 2 or not torch.isfinite(v).all()
                        for v in state.values()):
        raise ValueError('Invalid LoRA tensors')
    config = {k: c['lora_config'][k] for k in ('rank', 'alpha', 'dropout')}
    if config['rank'] <= 0 or config['alpha'] <= 0 or not 0 <= config['dropout'] < 1:
        raise ValueError('Invalid LoRA configuration')
    provenance = c.get('search_provenance', {}).get('assets_sha256', {})
    assets = c.get('assets_sha256', provenance)
    return {'format': 'craftx-lora-v1', 'backbone': actual, 'image_size': expected_size,
            'descriptor_dim': 768, 'lora_config': config, 'lora_state_dict': state,
            'class_names': c.get('class_names', []), 'epoch': c.get('epoch'),
            'assets_sha256': assets, 'source_checkpoint_sha256': sha256(path),
            'preprocessing': {'resize': expected_size, 'center_crop': expected_size,
                              'normalization': 'ImageNet', 'interpolation': 'bilinear'},
            'split_sha256': c.get('split_sha256', assets.get('split_manifest'))}


def verify_assets(export, paths, manifest_classes=None):
    for key, expected in export.get('assets_sha256', {}).items():
        if key in paths and expected and sha256(paths[key]) != expected:
            raise ValueError(f'Checkpoint provenance mismatch: {key}')
    expected = export.get('split_sha256')
    if expected and 'split_manifest' in paths and sha256(paths['split_manifest']) != expected:
        raise ValueError('Adaptation and fusion must use the same source split')
    if manifest_classes is not None and export.get('class_names') and export['class_names'] != manifest_classes:
        raise ValueError('Adaptation and fusion class order differs')


def load_head_state(path, model, trusted_legacy=False):
    c = load_checkpoint(path, trusted_legacy)
    if c.get('format') == 'craftx-tqcf-v1':
        state = c['model']
    elif c.get('method') == 'random_attention':
        state = c['state_dict']
    else:
        raise ValueError('Expected a CRAFT-X head or original random_attention checkpoint')
    model.load_state_dict(state, strict=True)
    return c
