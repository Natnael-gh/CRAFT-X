"""Focused scientific invariants; synthetic inputs only."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from craftx.checkpoints import lora_export, load_head_state
from craftx.data import create_manifest, read_manifest
from craftx.encoders import QVLoRA, install_lora
from craftx.tqcf import TQCF, attention_entropy
from craftx.training import metrics, restore_training, save_checkpoint, schedule, seed_everything


class TestTQCF(unittest.TestCase):
    def test_attention_and_independent_formula(self):
        seed_everything(1)
        model = TQCF(8, 4, projection_seed=1)
        d, c, t = torch.randn(3, 8), torch.randn(3, 4), torch.randn(5, 4)
        scores, alpha = model(d, c, t, True)
        dn = torch.nn.functional.normalize(d @ model.dino_bridge, dim=-1)
        views = torch.stack((dn, torch.nn.functional.normalize(c, dim=-1)), dim=1)
        text = torch.nn.functional.normalize(t, dim=-1)
        # Equivalent direct per-sample/per-class dot products.
        logits = (model.q_proj(text)[None, :, None, :] * model.k_proj(views)[:, None]).sum(-1) / math.sqrt(4)
        expected_alpha = logits.softmax(-1)
        expected_fused = torch.nn.functional.normalize(
            (expected_alpha[..., None] * model.v_proj(views)[:, None]).sum(-2), dim=-1)
        expected_scores = (expected_fused * text[None]).sum(-1)
        self.assertTrue(torch.allclose(alpha, expected_alpha, atol=1e-6))
        self.assertTrue(torch.allclose(scores, expected_scores, atol=1e-6))
        self.assertTrue(torch.allclose(alpha.sum(-1), torch.ones_like(scores)))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 48)
        self.assertFalse(model.dino_bridge.requires_grad)
        (scores.mean() - .02 * attention_entropy(alpha)).backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_legacy_head_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = TQCF(8, 4)
            path = Path(tmp) / 'head.pth'
            torch.save({'method': 'random_attention', 'state_dict': model.state_dict()}, path)
            loaded = TQCF(8, 4)
            load_head_state(path, loaded)
            self.assertTrue(all(torch.equal(model.state_dict()[k], loaded.state_dict()[k])
                                for k in model.state_dict()))


class TinyBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.Module() for _ in range(2)])
        for block in self.blocks:
            block.attn = torch.nn.Module()
            block.attn.qkv = torch.nn.Linear(4, 12)


class TestCheckpointAndSplit(unittest.TestCase):
    def test_both_adapter_formats_and_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'adapter.pth'
            model = TinyBackbone()
            config = {'rank': 2, 'alpha': 4, 'dropout': 0.0}
            for block in model.blocks:
                block.attn.qkv = QVLoRA(block.attn.qkv, **config)
            state = _lora_state(model)
            for format_name in ('triview_dinov2_qv_lora_v1', 'craftx-lora-v1'):
                torch.save({'format': format_name, 'image_size': 518, 'lora_config': config,
                            'lora_state_dict': state, 'class_names': ['A'],
                            'search_provenance': {'smoke_batches': 0, 'assets_sha256': {}}}, path)
                export = lora_export(path)
                self.assertEqual(set(export['lora_state_dict']), set(state))
                replica = TinyBackbone()
                install_lora(replica, export)
                self.assertTrue(all(torch.equal(_lora_state(replica)[k], state[k]) for k in state))
            with self.assertRaisesRegex(ValueError, 'Backbone mismatch'):
                lora_export(path, backbone='dinov3')
            bad = dict(state)
            bad['blocks.0.attn.qkv.q_A.weight'] = torch.zeros(1, 4)
            with self.assertRaisesRegex(ValueError, 'shape mismatch'):
                install_lora(TinyBackbone(), {'lora_config': config, 'lora_state_dict': bad})

    def test_disjoint_duplicate_aware_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'images'
            for label, name in enumerate(('Gun', 'Knife')):
                (root / name).mkdir(parents=True)
                for i in range(4):
                    Image.new('RGB', (8, 8), (label * 100 + i * 20, 0, 0)).save(root / name / f'{i}.png')
                # Exact duplicate must remain in the same split.
                (root / name / 'copy.png').write_bytes((root / name / '0.png').read_bytes())
            (root / 'attn dinov2').mkdir()
            manifest_path = Path(tmp) / 'split.json'
            manifest = create_manifest(root, ['Gun', 'Knife'], manifest_path)
            self.assertEqual(len(manifest['samples']), 10)
            self.assertEqual(read_manifest(manifest_path, root)['classes'], ['Gun', 'Knife'])
            pairs = {(r['label'], r['sha256']): r['split'] for r in manifest['samples']}
            self.assertEqual(len(pairs), 8)
            with self.assertRaises(FileExistsError):
                create_manifest(root, ['Gun', 'Knife'], manifest_path)
            altered = json.loads(manifest_path.read_text())
            altered['samples'][0]['split'] = 'val' if altered['samples'][0]['split'] == 'train' else 'train'
            manifest_path.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, 'checksum'):
                read_manifest(manifest_path, root)

    def test_epoch_resume_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed_everything(7)
            model = torch.nn.Linear(3, 2)
            opt = torch.optim.AdamW(model.parameters(), lr=.01)
            sched = schedule(opt, 4)
            generator = torch.Generator().manual_seed(7)
            loss = model(torch.ones(2, 3)).sum()
            loss.backward(); opt.step(); sched.step()
            path = Path(tmp) / 'last.pth'
            save_checkpoint(path, {'epoch': 1, 'best_macro_f1': .3,
                                   'model': model.state_dict()}, opt, sched, generator)
            expected = torch.rand(3)
            saved = torch.load(path, weights_only=True)
            model2 = torch.nn.Linear(3, 2)
            model2.load_state_dict(saved['model'])
            opt2 = torch.optim.AdamW(model2.parameters(), lr=.01)
            sched2 = schedule(opt2, 4)
            gen2 = torch.Generator().manual_seed(0)
            self.assertEqual(restore_training(saved, opt2, sched2, gen2), (1, .3))
            self.assertTrue(torch.equal(torch.rand(3), expected))
            self.assertEqual(sched2.last_epoch, sched.last_epoch)
            self.assertEqual(opt2.state_dict()['state'].keys(), opt.state_dict()['state'].keys())
            self.assertEqual(metrics(torch.tensor([[2, 1], [1, 2]]))['accuracy'], 2/3)


def _lora_state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()
            if any('.' + name + '.' in k for name in ('q_A', 'q_B', 'v_A', 'v_B'))}


if __name__ == '__main__':
    unittest.main()
