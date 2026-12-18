"""Small source-training entry points. Target datasets are never read here."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms as T
import yaml

from .checkpoints import load_checkpoint, lora_export, verify_assets
from .data import SourceImages, read_manifest, sha256
from .encoders import clip_branch, dino_branch, dino_features
from .tqcf import attention_entropy, make_head
from .training import metrics, restore_training, save_checkpoint, schedule, seed_everything


def parser(stage):
    p = argparse.ArgumentParser(description=f'CRAFT-X source-only {stage} training')
    p.add_argument('--config', required=True, help='YAML recipe')
    p.add_argument('--data-root', required=True, help='ImageFolder root with only the declared class folders')
    p.add_argument('--manifest', required=True, help='Fixed train/val manifest shared by all stages')
    p.add_argument('--clip-checkpoint', required=True, help='OpenAI CLIP ViT-B/32 .pt')
    p.add_argument('--output', required=True)
    p.add_argument('--resume', help='CRAFT-X last.pth from the same run')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--trusted-legacy', action='store_true', help='Permit pickle loading for your own legacy checkpoints')
    if stage == 'tqcf':
        p.add_argument('--apclip-checkpoint', required=True)
        p.add_argument('--legacy-adapter', help='CoOp adapter checkpoint paired with legacy prompt checkpoint')
        p.add_argument('--dino-prompt-checkpoint', help='CoOp-style prompt archive passed to external DINO adaptation')
        p.add_argument('--dino-repo', required=True, help='Local DINO source checkout')
        p.add_argument('--dino-checkpoint', required=True, help='Matching pretrained DINO weights')
        p.add_argument('--lora-checkpoint', help='External adapted DINO checkpoint; omit for no-LoRA control')
    return p


def recipe(path, stage):
    value = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(value, dict) or value.get('stage') != stage:
        raise ValueError(f'Expected a {stage} YAML recipe')
    return value


def source(args):
    manifest = read_manifest(args.manifest, args.data_root)
    return manifest, manifest['classes'], sha256(args.manifest)


def confusion_update(confusion, logits, labels):
    pred = logits.argmax(-1)
    bins = torch.bincount(labels.cpu() * confusion.size(0) + pred.cpu(),
                          minlength=confusion.numel())
    return confusion + bins.reshape_as(confusion)


def apclip_main(argv=None):
    args = parser('apclip').parse_args(argv)
    cfg = recipe(args.config, 'apclip')
    manifest, classes, split_hash = source(args)
    seed_everything(cfg['seed'])
    from .encoders import clip_branch
    branch, val_transform = clip_branch(args.clip_checkpoint,
        n_ctx=cfg['context_tokens'], rho=cfg['adapter_residual'],
        prompt_learning=cfg.get('prompt_learning', True), image_adapter=cfg.get('image_adapter', True))
    branch = branch.to(args.device)
    train_transform = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ToTensor(),
                                 T.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])
    # CLIP's official transform is reused for deterministic source validation.
    generator = torch.Generator().manual_seed(cfg['seed'])
    train = DataLoader(SourceImages(args.data_root, manifest, 'train', train_transform),
                       batch_size=cfg['batch_size'], shuffle=True, generator=generator,
                       num_workers=cfg.get('workers', 0))
    val = DataLoader(SourceImages(args.data_root, manifest, 'val', val_transform),
                     batch_size=cfg['batch_size'], num_workers=cfg.get('workers', 0))
    groups = []
    if branch.prompt_learning:
        groups.append({'params': [branch.ctx], 'lr': cfg['prompt_lr']})
    if branch.image_adapter:
        groups.append({'params': branch.adapter.parameters(), 'lr': cfg['adapter_lr']})
    if not groups:
        raise ValueError('At least one AP-CLIP component must be trainable')
    optimizer = torch.optim.SGD(groups, momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])
    scheduler = schedule(optimizer, cfg['epochs'], cfg.get('warmup_epochs', 0))
    start, best = 0, -1.
    if args.resume:
        old = load_checkpoint(args.resume, args.trusted_legacy)
        if old.get('format') != 'craftx-apclip-v1' or old['split_sha256'] != split_hash or old['config'] != cfg or old['class_names'] != classes:
            raise ValueError('Resume checkpoint and current source/configuration differ')
        branch.load_adaptation(old['adaptation'])
        start, best = restore_training(old, optimizer, scheduler, generator)
    output = Path(args.output)
    for epoch in range(start, cfg['epochs']):
        branch.train()
        loss_sum = 0.
        for images, labels in train:
            images, labels = images.to(args.device), labels.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(branch(images, classes), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
        branch.eval()
        confusion = torch.zeros(len(classes), len(classes), dtype=torch.int64)
        with torch.inference_mode():
            text = branch.encode_text(classes)
            for images, labels in val:
                logits = branch.clip.logit_scale.exp() * branch.encode_image(images.to(args.device)) @ text.T
                confusion = confusion_update(confusion, logits, labels)
        score = metrics(confusion)
        scheduler.step()
        record = {'format': 'craftx-apclip-v1', 'epoch': epoch + 1,
                  'best_macro_f1': max(best, score['macro_f1']), 'validation': score,
                  'adaptation': branch.adaptation_state(), 'class_names': classes,
                  'split_sha256': split_hash, 'clip_sha256': sha256(args.clip_checkpoint),
                  'config': cfg}
        save_checkpoint(output / 'last.pth', record, optimizer, scheduler, generator)
        if score['macro_f1'] > best:
            save_checkpoint(output / 'best.pth', record, optimizer, scheduler, generator)
            # The external DINO trainer reads this CoOp-compatible ctx archive.
            torch.save({'state_dict': {'ctx': branch.ctx.detach().cpu()},
                        'class_names': classes, 'split_sha256': split_hash},
                       output / 'best_prompt_learner.pth')
            torch.save({'state_dict': {k: v.detach().cpu() for k, v in branch.adapter.state_dict().items()},
                        'class_names': classes, 'split_sha256': split_hash},
                       output / 'best_image_adapter.pth')
            best = score['macro_f1']
        print(f'epoch {epoch+1}: loss={loss_sum / len(train.dataset):.4f} '
              f'val_acc={score["accuracy"]:.4f} val_macro_f1={score["macro_f1"]:.4f}', flush=True)


@torch.inference_mode()
def frozen_descriptors(args, cfg, manifest, apclip, dino, ct, dt):
    batches = {}
    for split in ('train', 'val'):
        loader = DataLoader(SourceImages(args.data_root, manifest, split, (ct, dt)),
                            batch_size=cfg['feature_batch_size'], num_workers=cfg.get('workers', 0))
        visual_d, visual_c, labels = [], [], []
        for image_c, image_d, y in loader:
            visual_c.append(apclip.encode_image(image_c.to(args.device)).cpu())
            visual_d.append(dino_features(dino, image_d.to(args.device)).cpu())
            labels.append(y)
        batches[split] = TensorDataset(torch.cat(visual_d), torch.cat(visual_c), torch.cat(labels))
    return batches


def tqcf_main(argv=None):
    args = parser('tqcf').parse_args(argv)
    cfg = recipe(args.config, 'tqcf')
    manifest, classes, split_hash = source(args)
    seed_everything(cfg['seed'])
    apclip, ct = clip_branch(args.clip_checkpoint, args.apclip_checkpoint,
                             args.legacy_adapter, args.trusted_legacy)
    ap_checkpoint = load_checkpoint(args.apclip_checkpoint, args.trusted_legacy)
    if ap_checkpoint.get('format') == 'craftx-apclip-v1':
        if ap_checkpoint['class_names'] != classes or ap_checkpoint['split_sha256'] != split_hash:
            raise ValueError('AP-CLIP and fusion use different source classes/splits')
    backbone = cfg.get('backbone', 'dinov2')
    if cfg.get('requires_lora', True) and not args.lora_checkpoint:
        raise ValueError('This configuration requires an adapted DINO checkpoint')
    if args.lora_checkpoint:
        adapter = lora_export(args.lora_checkpoint, backbone, args.trusted_legacy)
        verify_assets(adapter, {'dino_checkpoint': args.dino_checkpoint,
                                 'clip_checkpoint': args.clip_checkpoint,
                                 'prompt_checkpoint': args.dino_prompt_checkpoint or args.apclip_checkpoint,
                                 'split_manifest': args.manifest}, classes)
    dino, dt = dino_branch(args.dino_repo, args.dino_checkpoint, backbone,
                            args.lora_checkpoint, args.trusted_legacy)
    apclip = apclip.to(args.device).eval().requires_grad_(False)
    dino = dino.to(args.device).eval().requires_grad_(False)
    with torch.inference_mode():
        text = apclip.encode_text(classes).detach()
        data = frozen_descriptors(args, cfg, manifest, apclip, dino, ct, dt)
    del apclip, dino
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    head = make_head(cfg).to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    scheduler = schedule(optimizer, cfg['epochs'])
    generator = torch.Generator().manual_seed(cfg['seed'])
    train = DataLoader(data['train'], batch_size=cfg['batch_size'], shuffle=True, generator=generator)
    val = DataLoader(data['val'], batch_size=cfg['batch_size'])
    start, best = 0, -1.
    if args.resume:
        old = load_checkpoint(args.resume, args.trusted_legacy)
        if old.get('format') != 'craftx-tqcf-v1' or old['split_sha256'] != split_hash or old['config'] != cfg or old['class_names'] != classes:
            raise ValueError('Resume checkpoint and current source/configuration differ')
        head.load_state_dict(old['model'], strict=True)
        start, best = restore_training(old, optimizer, scheduler, generator)
    output = Path(args.output)
    for epoch in range(start, cfg['epochs']):
        head.train()
        total = 0.
        for d, c, y in train:
            d, c, y = d.to(args.device), c.to(args.device), y.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            logits, alpha = head(d, c, text, return_attention=True)
            loss = nn.functional.cross_entropy(logits, y)
            if cfg.get('mode', 'tqcf') == 'tqcf':
                loss = loss - cfg.get('entropy_weight', .02) * attention_entropy(alpha)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), cfg.get('grad_clip', 1.))
            optimizer.step()
            total += loss.item() * len(y)
        head.eval()
        confusion = torch.zeros(len(classes), len(classes), dtype=torch.int64)
        with torch.inference_mode():
            for d, c, y in val:
                logits = head(d.to(args.device), c.to(args.device), text)
                confusion = confusion_update(confusion, logits, y)
        score = metrics(confusion)
        scheduler.step()
        record = {'format': 'craftx-tqcf-v1', 'epoch': epoch + 1,
                  'best_macro_f1': max(best, score['macro_f1']), 'validation': score,
                  'model': {k: v.detach().cpu() for k, v in head.state_dict().items()},
                  'class_names': classes, 'split_sha256': split_hash, 'config': cfg,
                  'inputs_sha256': {key: sha256(path) for key, path in
                    {'clip': args.clip_checkpoint, 'apclip': args.apclip_checkpoint,
                     'dino': args.dino_checkpoint, **({'lora': args.lora_checkpoint} if args.lora_checkpoint else {})}.items()}}
        save_checkpoint(output / 'last.pth', record, optimizer, scheduler, generator)
        if score['macro_f1'] > best:
            save_checkpoint(output / 'best.pth', record, optimizer, scheduler, generator)
            best = score['macro_f1']
        print(f'epoch {epoch+1}: loss={total / len(train.dataset):.4f} '
              f'val_acc={score["accuracy"]:.4f} val_macro_f1={score["macro_f1"]:.4f}', flush=True)
