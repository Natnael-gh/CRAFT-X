# Source data and fixed manifest

Place the **source training collection** in one ImageFolder directory whose
immediate class folders match `configs/source_classes.json`. The example
directory may also contain generated output folders, but these are never
enumerated because CRAFT-X reads only the explicit class list and a manifest.
Target evaluation datasets are outside this training package.

Create a split once:

```text
python -m craftx.data --data-root DATA_ROOT --classes configs/source_classes.json --output runs/source_split.json --seed 1
```

The manifest records class order, relative image paths, sizes, SHA-256 hashes,
and train/validation membership. Identical image bytes stay in one split.
Use the same file for AP-CLIP, DINOv2 adaptation, and TQCF training.
The split creator refuses to overwrite an existing manifest. The reader checks
all source bytes by default so changed files cannot silently alter a run.

The historical paper checkpoints used a source loader in which validation/test
membership reused the training image collection. `configs/paper_reference/`
records this limitation. The corrected split is a new experiment and must not
inherit the historical reported accuracy without a new measurement.
