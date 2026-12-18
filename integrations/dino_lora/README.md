# DINOv2 Q/V-LoRA

Use [Step 4 of the main README](../../README.md#4-train-dinov2-qv-lora)
to train the adapter with the official DINOv2 source and pretrained
ViT-B/14 weights with registers.

[adaptation.yaml](adaptation.yaml) sets the LoRA rank, learning rates,
patch-preservation weight, batch size, and training length. The
trainer uses AP-CLIP category embeddings for source classification
and frozen DINOv2 patch features for the preservation loss. It
selects the adapter by source validation macro-F1.

## Import an existing DINO checkpoint

Run from the CRAFT-X root.

```bash
python integrations/dino_lora/export_adapter.py --checkpoint ADAPTED_DINO.pth --split-manifest runs/source_split.json --output runs/dino_adapter.pth
```

Use `runs/dino_adapter.pth` as `--lora-checkpoint` for TQCF training.
For a legacy checkpoint trained with a CoOp-style prompt archive,
also pass the matching archive as `--dino-prompt-checkpoint`.
