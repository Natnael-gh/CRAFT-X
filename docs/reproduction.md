# Reproduction boundary

The corrected source recipe is AP-CLIP → DINOv2 Q/V-LoRA → TQCF.
The AP-CLIP category embeddings used by the DINO classifier must come from
the same AP-CLIP state later used for fusion. Every stage must use the same
ordered source classes and source manifest. Target datasets are never used
for adaptation or source validation.

Default configuration files describe a **new, disjoint-validation run**.
The manuscript checkpoint choices are in `configs/paper_reference/selected.yaml`.
The old AP-CLIP checkpoint at epoch 50 had serialized scheduler state that
does not correspond to a simple once-per-epoch 140-step schedule; it should
be imported as weights rather than resumed under this new loop.

Train the DINOv2 adapter with
[the DINO training command](../README.md#4-train-dinov2-qv-lora).
The [DINO guide](../integrations/dino_lora/README.md) also describes importing
an existing checkpoint.

To inspect a trained model without a benchmark runner:

```python
from PIL import Image
from craftx import load_model

model = load_model(clip_checkpoint="CLIP.pt", apclip_checkpoint="runs/apclip/best.pth",
                   dino_repo="DINO_REPO", dino_checkpoint="DINO.pth",
                   lora_checkpoint="adapter.pth", fusion_checkpoint="runs/tqcf/best.pth",
                   device="cuda")
print(model.predict(Image.open("scan.png"), ["Gun", "Knife"]))
```

The output contains class scores and per-class view weights. These weights
describe the two **global** image representations, not object locations.
