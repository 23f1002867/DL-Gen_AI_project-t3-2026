import csv
import pickle
from io import StringIO
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from model import (
    CLASSES,
    load_model,
    make_masks,
    predict_probabilities,
    preprocess_image,
    rle_encode,
)


ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "Models"
ENSEMBLE_MODELS = ("unet_effnet_b3", "unet_effnet_b4", "unetpp_effnet_b3")
CLASS_THRESHOLDS = {
    "defect_a": 0.9,
    "defect_b": 0.7,
    "defect_c": 0.6,
    "defect_d": 0.6,
}
CLASS_MINIMUM_AREAS = {
    "defect_a": 100,
    "defect_b": 200,
    "defect_c": 200,
    "defect_d": 400,
}


@st.cache_resource(show_spinner="Loading ensemble models...")
def _cached_model(
    architecture: str, checkpoint: bytes, device_name: str
) -> torch.nn.Module:
    return load_model(architecture, checkpoint, torch.device(device_name))


def _results_csv(rows: list[dict[str, str]]) -> str:
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=("defect_type", "mask_rle"))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


st.set_page_config(
    page_title="SurfaceGuard | Defect detection", page_icon="🔎", layout="centered"
)
st.title("SurfaceGuard")
st.caption("Upload or capture a surface image to get defect types and RLE masks.")

missing_checkpoints = [
    name
    for name in ENSEMBLE_MODELS
    if not (CHECKPOINT_DIR / f"best_{name}.pth").is_file()
]
if missing_checkpoints:
    missing_files = ", ".join(f"best_{name}.pth" for name in missing_checkpoints)
    st.error(f"Missing ensemble checkpoint(s) in Models/: {missing_files}")

upload_tab, camera_tab = st.tabs(("Upload image", "Take a photo"))
with upload_tab:
    uploaded_image = st.file_uploader(
        "Choose an image",
        type=("png", "jpg", "jpeg", "bmp", "tif", "tiff"),
        key="uploaded_image",
    )
with camera_tab:
    camera_image = st.camera_input("Take a picture", key="camera_image")

image_source = camera_image if camera_image is not None else uploaded_image
if image_source is not None:
    try:
        image = Image.open(image_source).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        st.error(f"Could not read the image: {exc}")
        st.stop()

    st.image(image, caption=f"Input image ({image.width} × {image.height})")

    if missing_checkpoints:
        st.info("Add all three trained ensemble checkpoints to Models/ to run detection.")
        st.stop()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        models = [
            _cached_model(
                name,
                (CHECKPOINT_DIR / f"best_{name}.pth").read_bytes(),
                str(device),
            )
            for name in ENSEMBLE_MODELS
        ]
        model_input = preprocess_image(image)
        probabilities = np.mean(
            [
                predict_probabilities(model, model_input, device, use_tta=True)
                for model in models
            ],
            axis=0,
        )
    except (RuntimeError, ValueError, OSError, EOFError, pickle.UnpicklingError) as exc:
        st.error(f"Could not run the ensemble prediction: {exc}")
        st.stop()

    masks = make_masks(probabilities, CLASS_THRESHOLDS, CLASS_MINIMUM_AREAS)
    rows = [
        {
            "defect_type": defect,
            "mask_rle": rle_encode(masks[defect]),
        }
        for defect in CLASSES
    ]
    detected = [row["defect_type"] for row in rows if row["mask_rle"]]

    if detected:
        st.success("Detected defect(s): " + ", ".join(detected))
    else:
        st.info("No defects detected.")

    st.subheader("Defect type and RLE")
    st.caption(
        "RLE uses the competition's column-major format for the model's "
        "800 × 128 output mask. An empty RLE means no pixels were detected "
        "for that defect type."
    )
    st.dataframe(rows, hide_index=True)
    st.download_button(
        "Download RLE results (CSV)",
        data=_results_csv(rows),
        file_name="surfaceguard_predictions.csv",
        mime="text/csv",
    )
