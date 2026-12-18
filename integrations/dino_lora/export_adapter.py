"""Export only the external Q/V tensors and essential provenance."""
import argparse
import json
from pathlib import Path
import torch
from craftx.checkpoints import lora_export, verify_assets


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--backbone', choices=('dinov2', 'dinov3'), default='dinov2')
    p.add_argument('--output', required=True)
    p.add_argument('--split-manifest')
    p.add_argument('--trusted-legacy', action='store_true')
    args = p.parse_args()
    export = lora_export(args.checkpoint, args.backbone, args.trusted_legacy)
    if args.split_manifest:
        classes = json.loads(Path(args.split_manifest).read_text(encoding='utf-8'))['classes']
        verify_assets(export, {'split_manifest': args.split_manifest}, classes)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(export, output)
    print(f'Exported {len(export["lora_state_dict"])} LoRA tensors to {output}')


if __name__ == '__main__':
    main()
