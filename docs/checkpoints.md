# Checkpoints and provenance

`train_apclip.py` and `train_tqcf.py` write `last.pth` and `best.pth` under
the requested output directory. Selection uses **source validation macro-F1**.
AP-CLIP also writes `best_prompt_learner.pth` and
`best_image_adapter.pth` for CoOp-style external loading. These files contain
model adaptation/head weights, resolved recipe, source
class order and split SHA-256, epoch, validation metrics, and optimizer,
scheduler, and random generator state for epoch-boundary resume.

The external adapter is imported from `triview_dinov2_qv_lora_v1`,
`triview_dinov3_qv_lora_v1`, or `craftx-lora-v1`. Its Q/V tensors must match
all transformer blocks, the declared 768-D ViT-B backbone, input size, and
rank. Class order and recorded asset hashes are checked when available.
Auxiliary adaptation projection heads are never loaded into TQCF.

The existing CoOp AP-CLIP checkpoint uses **two files**: the epoch-50
`prompt_learner/model.pth.tar-50` and `adapter/model.pth.tar-50`.
Pass the first as `--apclip-checkpoint`, the second as `--legacy-adapter`,
and `--trusted-legacy` only for files you trust. Old PyTorch optimizer
archives can contain Python objects, so unrestricted pickle loading is opt-in.
The existing TQCF `random_attention.pth` is also accepted by the prediction
loader. It has no resumable optimizer state in the new recipe.

The current release contains **no model weights**. Publish eligible weights
as separate release assets after checking third-party weight terms. Each asset
should state its source data/split, backbone, selected epoch, checksum,
parameter format, and any redistribution restriction.
