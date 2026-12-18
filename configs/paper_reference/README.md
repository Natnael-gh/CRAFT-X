# Manuscript checkpoint settings

[selected.yaml](selected.yaml) records the settings used for the
checkpoints reported in the paper.

| Stage | Configured epochs | Selected epoch |
| --- | ---: | ---: |
| AP-CLIP | 140 | 50 |
| DINOv2 Q/V-LoRA | 20 | 10 |
| TQCF | 20 | 14 |

The original AP-CLIP loader reused training images for validation.
[New training runs](../../README.md#2-prepare-the-source-split) use
separate training and validation sets.
