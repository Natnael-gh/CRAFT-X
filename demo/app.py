"""Run CRAFT-X inference on a user-supplied X-ray scan."""

import argparse
import sys
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from craftx import load_model


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=Path("CRAFT_weights"))
    parser.add_argument("--clip-checkpoint", type=Path, default=Path("CLIP_VIT_B32.pt"))
    parser.add_argument("--dino-repo", type=Path, default=Path("DINOv2_SOURCE"))
    parser.add_argument("--dino-checkpoint", type=Path, default=Path("DINOv2_REG4.pth"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--trusted-legacy", action="store_true")
    return parser.parse_args(argv)


@st.cache_resource
def manuscript_model(weights, clip, dino_repo, dino, device, trusted_legacy):
    files = {
        "clip_checkpoint": clip,
        "dino_checkpoint": dino,
        "apclip_checkpoint": weights / "prompt_learner/model.pth.tar-50",
        "legacy_adapter": weights / "adapter/model.pth.tar-50",
        "lora_checkpoint": weights / "triview_dinov2_qv_lora_pretrained_518_dino_only.pth",
        "fusion_checkpoint": weights / "random_attention.pth",
    }
    missing = [str(path) for path in (*files.values(), dino_repo / "hubconf.py") if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing model files: " + ", ".join(missing))
    return load_model(**files, dino_repo=dino_repo, device=device, trusted_legacy=trusted_legacy)


def main():
    args = parse_args(sys.argv[1:])
    st.set_page_config(page_title="CRAFT-X Inference", layout="wide")
    st.title("CRAFT-X Inference")

    with st.sidebar:
        with st.form("inference"):
            scan = st.file_uploader("X-ray image", type=("png", "jpg", "jpeg", "tif", "tiff"))
            names = st.text_area("Candidate classes (one per line)", "Gun\nKnife\nScissors")
            run = st.form_submit_button("Run inference", type="primary")
    if not run:
        return
    classes = list(dict.fromkeys(line.strip() for line in names.splitlines() if line.strip()))
    if scan is None or len(classes) < 2:
        st.error("Upload an image and enter at least two candidate classes.")
        return
    try:
        with Image.open(scan) as source:
            image = source.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("The uploaded file could not be opened as an image.")
        return
    try:
        with st.spinner("Running CRAFT-X"):
            model = manuscript_model(
                args.weights_dir, args.clip_checkpoint, args.dino_repo,
                args.dino_checkpoint, args.device, args.trusted_legacy,
            )
            prediction = model.predict(image, classes)
    except Exception as error:
        st.error(str(error))
        return

    image_panel, output_panel = st.columns((3, 2))
    image_panel.image(image, caption=scan.name)
    with output_panel:
        st.metric("Predicted class", prediction["label"])
        scores = sorted(zip(prediction["classes"], prediction["scores"].tolist()),
                        key=lambda pair: pair[1], reverse=True)
        st.dataframe([{"Category": label, "Similarity": score} for label, score in scores],
                     hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
