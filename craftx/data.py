"""Explicit ImageFolder classes and portable, duplicate-aware source splits."""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def create_manifest(root, classes, output, seed=1, val_fraction=0.2):
    root, output = Path(root).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(f'Refusing to replace split: {output}')
    if not 0 < val_fraction < 1 or len(classes) != len(set(classes)) or not classes:
        raise ValueError('Require unique classes and 0 < val_fraction < 1')
    records, owners = [], {}
    rng = random.Random(seed)
    for label, name in enumerate(classes):
        folder = root / name
        if Path(name).name != name or not folder.is_dir():
            raise ValueError(f'Missing or invalid class directory: {name}')
        files = sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        groups = defaultdict(list)
        for path in files:
            digest = sha256(path)
            if digest in owners and owners[digest] != label:
                raise ValueError(f'Identical file has conflicting class labels: {path}')
            owners[digest] = label
            groups[digest].append(path)
        if len(groups) < 2:
            raise ValueError(f'Need at least two distinct image groups in {name}')
        keys = sorted(groups)
        rng.shuffle(keys)
        target, count, validation = max(1, round(len(files) * val_fraction)), 0, set()
        for key in keys[:-1]:
            if count < target:
                validation.add(key)
                count += len(groups[key])
        for key, paths in groups.items():
            for path in paths:
                records.append({'path': path.relative_to(root).as_posix(), 'label': label,
                                'split': 'val' if key in validation else 'train',
                                'bytes': path.stat().st_size, 'sha256': key})
    records.sort(key=lambda r: (r['label'], r['path']))
    m = {'format': 'dino_lora_split_v1', 'seed': seed, 'val_fraction': val_fraction,
         'method': 'CRAFT-X grouped SHA256 split; approximately stratified, no identical bytes across splits',
         'classes': classes, 'samples': records,
         'train_count': sum(r['split'] == 'train' for r in records),
         'val_count': sum(r['split'] == 'val' for r in records)}
    m['samples_sha256'] = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(m, indent=2) + '\n', encoding='utf-8')
    return m


def read_manifest(path, root, verify_hashes=True):
    root = Path(root).resolve()
    m = json.loads(Path(path).read_text(encoding='utf-8'))
    if m.get('format') != 'dino_lora_split_v1':
        raise ValueError('Unsupported split format')
    classes, samples = m['classes'], m['samples']
    if not classes or len(classes) != len(set(classes)):
        raise ValueError('Invalid class vocabulary')
    expected = hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest()
    if m.get('samples_sha256') != expected:
        raise ValueError('Manifest checksum mismatch')
    paths, hashes = set(), {}
    counts = defaultdict(int)
    for r in samples:
        p = (root / r['path']).resolve()
        if not p.is_relative_to(root) or Path(r['path']).is_absolute() or p in paths:
            raise ValueError(f'Invalid/duplicate sample path: {r["path"]}')
        paths.add(p)
        label, split = r['label'], r['split']
        if not 0 <= label < len(classes) or split not in ('train', 'val'):
            raise ValueError('Invalid sample label/split')
        if Path(r['path']).parts[0] != classes[label]:
            raise ValueError('Manifest class order does not match sample directory')
        if not p.is_file() or p.stat().st_size != r['bytes']:
            raise ValueError(f'Missing or modified source image: {r["path"]}')
        digest = r['sha256']
        if verify_hashes and sha256(p) != digest:
            raise ValueError(f'Image content changed: {r["path"]}')
        if digest in hashes and hashes[digest] != (label, split):
            raise ValueError('Duplicate image crosses splits or has conflicting labels')
        hashes[digest] = (label, split)
        counts[(label, split)] += 1
    if any(counts[(i, s)] == 0 for i in range(len(classes)) for s in ('train', 'val')):
        raise ValueError('Every class must occur in both source splits')
    for split in ('train', 'val'):
        if m[f'{split}_count'] != sum(r['split'] == split for r in samples):
            raise ValueError('Manifest sample counts do not match')
    return m


class SourceImages:
    def __init__(self, root, manifest, split, transforms):
        self.root = Path(root)
        self.samples = [r for r in manifest['samples'] if split is None or r['split'] == split]
        self.transforms = transforms if isinstance(transforms, tuple) else (transforms,)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image
        row = self.samples[index]
        with Image.open(self.root / row['path']) as image:
            rgb = image.convert('RGB')
            views = [t(rgb) for t in self.transforms]
        return (*views, row['label'])


def main():
    parser = argparse.ArgumentParser(description='Create one fixed source split; never reads target datasets')
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--classes', required=True, help='JSON list of real class-folder names, in label order')
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    m = create_manifest(args.data_root, json.loads(Path(args.classes).read_text()), args.output, args.seed)
    print(f'{m["train_count"]} train, {m["val_count"]} validation; {len(m["classes"])} classes')


if __name__ == '__main__':
    main()
