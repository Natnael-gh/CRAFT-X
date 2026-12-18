# CRAFT-X

CRAFT-X combines adapted DINO and CLIP image features for X-ray threat recognition.

<p align="center">
  <a href="https://example.com/craft-x-paper">&#128196; <strong>Paper</strong></a>
  &nbsp;|&nbsp;
  <a href="#model-weights">&#128230; <strong>Model Weights</strong></a>
  &nbsp;|&nbsp;
  <a href="https://natnael-gh.github.io/CRAFT-X/">&#127760; <strong>Project Page</strong></a>
  &nbsp;|&nbsp;
  <a href="#inference-demo">&#128377;&#65039; <strong>Inference Demo</strong></a>
  &nbsp;|&nbsp;
  <a href="#citation-and-license">&#128221; <strong>Citation</strong></a>
</p>

![CRAFT-X architecture](page/assets/craftx3.webp)

## Model weights

The Drive download link is pending. The manuscript weights use this layout.

```text
CRAFT_weights/
  random_attention.pth
  triview_dinov2_qv_lora_pretrained_518_dino_only.pth
  prompt_learner/model.pth.tar-50
  adapter/model.pth.tar-50
```

## Inference demo

Download the [backbone weights and DINOv2 source](#1-install), and place the
four manuscript checkpoints in `CRAFT_weights/`. Run from the repository root.

```bash
python -m pip install -e ".[demo]"
python -m streamlit run demo/app.py --server.address 127.0.0.1 -- --trusted-legacy
```

Use `--trusted-legacy` with the original CRAFT-X checkpoint bundle from a trusted
source. Upload an X-ray image, enter candidate classes, and select **Run
inference**. The demo computes the predicted class and similarity scores on
your machine. Use `--help` after the Streamlit argument separator to see the
available model path and device options.

## 1. Install

Use Python 3.10 or later and a PyTorch build for your hardware. Run from the repository root.

```bash
python -m pip install -e .
```

Download the [CLIP ViT-B/32](https://github.com/openai/CLIP) and
[DINOv2 ViT-B/14 with registers](https://github.com/facebookresearch/dinov2#pretrained-models)
checkpoints. Clone Meta's DINOv2 repository for the backbone code.

```bash
git clone https://github.com/facebookresearch/dinov2.git DINOv2_SOURCE
```

## 2. Prepare the source split

Arrange the source images in one directory per class under `DATA_ROOT`,
using the [23 source class names](configs/source_classes.json). Create
one train/validation split and use it in every training stage.

```bash
python -m craftx.data --data-root DATA_ROOT --classes configs/source_classes.json --output runs/source_split.json --seed 1
```

See [data layout](docs/data.md) for the directory structure.

## 3. Train AP-CLIP

```bash
python train_apclip.py --config configs/apclip.yaml --data-root DATA_ROOT --manifest runs/source_split.json --clip-checkpoint CLIP_VIT_B32.pt --output runs/apclip
```

Use `runs/apclip/best.pth` for DINO adaptation and TQCF.

## 4. Train DINOv2 Q/V-LoRA

The trainer uses the same source split and learned AP-CLIP prompts.
It writes the selected adapter directly to `runs/dino_adapter.pth`.

```bash
python train_dino_lora.py --config integrations/dino_lora/adaptation.yaml --data-root DATA_ROOT --manifest runs/source_split.json --clip-checkpoint CLIP_VIT_B32.pt --apclip-checkpoint runs/apclip/best.pth --dino-repo DINOv2_SOURCE --dino-checkpoint DINOv2_REG4.pth --output runs/dino_adapter.pth
```

See the [DINO guide](integrations/dino_lora/README.md) for the settings and
the command to import a previously trained adapter.

## 5. Train TQCF

```bash
python train_tqcf.py --config configs/tqcf_dinov2.yaml --data-root DATA_ROOT --manifest runs/source_split.json --clip-checkpoint CLIP_VIT_B32.pt --apclip-checkpoint runs/apclip/best.pth --dino-repo DINOv2_SOURCE --dino-checkpoint DINOv2_REG4.pth --lora-checkpoint runs/dino_adapter.pth --output runs/tqcf
```

The selected fusion checkpoint is `runs/tqcf/best.pth`. To continue an
interrupted AP-CLIP or TQCF run, add `--resume` with that run's
`last.pth`.

## 6. Run inference and evaluate

Load the weights from the previous steps.

```python
from craftx import load_model

model = load_model(
    clip_checkpoint="CLIP_VIT_B32.pt",
    apclip_checkpoint="runs/apclip/best.pth",
    dino_repo="DINOv2_SOURCE",
    dino_checkpoint="DINOv2_REG4.pth",
    lora_checkpoint="runs/dino_adapter.pth",
    fusion_checkpoint="runs/tqcf/best.pth",
    device="cuda",
)
```

For one scan, pass a PIL image and a list of candidate classes to
`model.predict(image, class_names)`. To evaluate a labeled target set,
organize it as `TARGET_ROOT/class_name/image.png` and run the following
after loading the model above.

```python
import torch
from torchvision.datasets import ImageFolder

from craftx.training import metrics

dataset = ImageFolder("TARGET_ROOT")
class_names = dataset.classes
confusion = torch.zeros((len(class_names), len(class_names)), dtype=torch.int64)

for image, target in dataset:
    prediction = model.predict(image, class_names)["label"]
    confusion[target, dataset.class_to_idx[prediction]] += 1

for metric, value in metrics(confusion).items():
    print(f"{metric}: {100 * value:.2f}%")
```

This example reports single-label top-1 accuracy and macro-F1 for one
target folder. Reproducing the manuscript tables requires the corresponding
checkpoints, target datasets, and evaluation splits.

## Citation and license

If you use CRAFT-X in your research, please cite the paper.

```bibtex
@article{takele2026craftx,
  author  = {Takele, Natnael and Velayudhan, Divya and Mahapatra, Dwarikanath and AlMarzouqi, Hasan and Werghi, Naoufel},
  title   = {{CRAFT-X}: Cross-modal Representation Adaptation and Fusion for Threat Recognition in X-ray Imagery},
  journal = {IEEE Access},
  note    = {Accepted for publication}
}
```

The repository code is available under the [MIT License](LICENSE).
See [Third-party notices](THIRD_PARTY_NOTICES.md) for included components.

## References

- [Manuscript settings](configs/paper_reference/README.md)
- [Ablation configs](configs/ablations/) and [DINOv3 config](configs/tqcf_dinov3.yaml)
- [Checkpoint formats](docs/checkpoints.md)

To preview the project page locally, run
`python -m http.server 8765 --directory page` and open
<http://localhost:8765/>.
