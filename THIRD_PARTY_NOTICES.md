# Third-party material and licenses

- **CoOp** by Kaiyang Zhou et al.: `craftx/apclip.py` follows CoOp's
  shared-context prompt construction and the release derives from the local
  CoOp project. The root `LICENSE` retains its 2021 MIT copyright notice.
  Source: https://github.com/KaiyangZhou/CoOp .
- **OpenAI CLIP**: `craftx/_clip/` contains the CLIP Python loader, model,
  tokenizer and BPE vocabulary distributed with the CoOp project. CLIP is MIT
  licensed, copyright OpenAI. The MIT permission and warranty terms in the
  root `LICENSE` also apply to this code; the OpenAI copyright is preserved
  here. Source: https://github.com/openai/CLIP . Its weights are separate
  artifacts and are not included.
- **Dassl.pytorch**: used by CoOp's original training code. This release uses
  a small PyTorch loop and does not vendor Dassl. Source:
  https://github.com/KaiyangZhou/Dassl.pytorch . Check its own license for use.
- **DINOv2**: optional external model source and weights; neither is
  distributed here. Its source repository states Apache License 2.0:
  https://github.com/facebookresearch/dinov2 .
- **DINOv3**: optional external model source and weights; neither is
  distributed here. It uses the separate **DINOv3 License Agreement**, not
  DINOv2's Apache terms. Read https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md
  before obtaining or redistributing its material.

Datasets, pretrained weights, adapted weights, and figure source imagery are
not covered by this software license. The paper PDF and approved paper figures
are supplied for research communication.
