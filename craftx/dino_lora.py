"""Train DINOv2 Q/V-LoRA with source labels and patch preservation."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .checkpoints import load_checkpoint
from .cli import confusion_update, parser, recipe, source
from .data import SourceImages, sha256
from .encoders import QVLoRA, clip_branch, dino_branch
from .training import metrics, seed_everything


def train_epoch(student, teacher, image_head, text_head, text, loader, optimizer, cfg, device):
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            reference = teacher.forward_features(images)['x_norm_patchtokens']
        features = student.forward_features(images)
        logits = class_scores(features, image_head, text_head, text)
        classification = F.cross_entropy(logits / cfg['logit_temperature'], labels)
        preservation = 1 - F.cosine_similarity(
            features['x_norm_patchtokens'].float(), reference.float(), dim=-1
        ).mean()
        loss = classification + cfg['preserve_weight'] * preservation
        if not torch.isfinite(loss):
            raise ValueError('Non-finite DINO adaptation loss')
        loss.backward()
        optimizer.step()


def class_scores(features, image_head, text_head, text):
    visual = F.normalize(features['x_norm_clstoken'].float(), dim=-1)
    return F.normalize(image_head(visual), dim=-1) @ F.normalize(text_head(text), dim=-1).T


@torch.no_grad()
def validate(student, image_head, text_head, text, loader, device):
    confusion = torch.zeros(len(text), len(text), dtype=torch.int64)
    for images, labels in loader:
        features = student.forward_features(images.to(device))
        scores = class_scores(features, image_head, text_head, text)
        confusion = confusion_update(confusion, scores, labels)
    return metrics(confusion)


def main(argv=None):
    cli = parser('dino_lora')
    cli.add_argument('--apclip-checkpoint', required=True)
    cli.add_argument('--dino-repo', required=True)
    cli.add_argument('--dino-checkpoint', required=True)
    args = cli.parse_args(argv)
    if args.resume:
        cli.error('Resume is available for AP-CLIP and TQCF training')
    cfg = recipe(args.config, 'dino_lora')
    if cfg['epochs'] < 1 or cfg['rank'] < 1 or cfg['alpha'] <= 0:
        cli.error('epochs, rank, and alpha must be positive')
    output = Path(args.output)
    if output.exists():
        cli.error(f'Choose a new adapter path: {output}')

    manifest, classes, split_hash = source(args)
    seed_everything(cfg['seed'])
    ap_checkpoint = load_checkpoint(args.apclip_checkpoint, args.trusted_legacy)
    if ap_checkpoint.get('format') != 'craftx-apclip-v1':
        cli.error('Use the AP-CLIP checkpoint produced by train_apclip.py')
    if ap_checkpoint['class_names'] != classes or ap_checkpoint['split_sha256'] != split_hash:
        cli.error('Use the same source split and class order as AP-CLIP')
    clip_hash = sha256(args.clip_checkpoint)
    if ap_checkpoint['clip_sha256'] != clip_hash:
        cli.error('Use the same pretrained CLIP weights as AP-CLIP')

    apclip, _ = clip_branch(args.clip_checkpoint, args.apclip_checkpoint,
                            trusted=args.trusted_legacy)
    apclip = apclip.to(args.device).eval().requires_grad_(False)
    with torch.no_grad():
        text = apclip.encode_text(classes).float()
    del apclip, ap_checkpoint

    teacher, transform = dino_branch(args.dino_repo, args.dino_checkpoint,
                                     trusted=args.trusted_legacy)
    student, _ = dino_branch(args.dino_repo, args.dino_checkpoint,
                             trusted=args.trusted_legacy)
    lora_config = {key: cfg[key] for key in ('rank', 'alpha', 'dropout')}
    adapters = []
    for block in student.blocks:
        adapter = QVLoRA(block.attn.qkv, **lora_config)
        nn.init.zeros_(adapter.q_B.weight)
        nn.init.zeros_(adapter.v_B.weight)
        block.attn.qkv = adapter
        adapters.append(adapter)
    teacher.to(args.device)
    student.to(args.device)
    image_head = nn.Linear(768, 512).to(args.device)
    text_head = nn.Linear(512, 512).to(args.device)
    lora_params = [p for adapter in adapters for p in adapter.parameters() if p.requires_grad]
    heads = [*image_head.parameters(), *text_head.parameters()]
    optimizer = torch.optim.AdamW(
        [{'params': heads, 'lr': cfg['projection_lr']},
         {'params': lora_params, 'lr': cfg['lora_lr']}],
        weight_decay=cfg['weight_decay'],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'])
    train = DataLoader(SourceImages(args.data_root, manifest, 'train', transform),
                       batch_size=cfg['batch_size'], shuffle=True,
                       num_workers=cfg.get('workers', 0))
    val = DataLoader(SourceImages(args.data_root, manifest, 'val', transform),
                     batch_size=cfg['batch_size'], num_workers=cfg.get('workers', 0))

    assets = {'dino_checkpoint': sha256(args.dino_checkpoint), 'clip_checkpoint': clip_hash,
              'prompt_checkpoint': sha256(args.apclip_checkpoint), 'split_manifest': split_hash}
    best = -1.0
    output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, cfg['epochs'] + 1):
        for adapter in adapters:
            adapter.dropout.train()
        train_epoch(student, teacher, image_head, text_head, text, train, optimizer, cfg, args.device)
        student.eval()
        score = validate(student, image_head, text_head, text, val, args.device)
        scheduler.step()
        if score['macro_f1'] > best:
            best = score['macro_f1']
            state = {name: value.detach().cpu() for name, value in student.named_parameters()
                     if value.requires_grad}
            temp = output.with_suffix(output.suffix + '.tmp')
            torch.save({
                'format': 'craftx-lora-v1', 'backbone': 'dinov2', 'image_size': 518,
                'lora_config': lora_config, 'lora_state_dict': state, 'class_names': classes,
                'epoch': epoch, 'validation': score, 'assets_sha256': assets, 'split_sha256': split_hash,
            }, temp)
            temp.replace(output)
        print(f'epoch {epoch}: val_acc={score["accuracy"]:.4f} '
              f'val_macro_f1={score["macro_f1"]:.4f}', flush=True)
    print(f'Saved DINOv2 adapter to {output}')


if __name__ == '__main__':
    main()
