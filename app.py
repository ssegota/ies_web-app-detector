#!/usr/bin/env python3
import io
import time
from typing import List, Dict, Any

import streamlit as st
from PIL import Image
import numpy as np
import importlib
import zipfile
import os, glob

@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    from ultralytics import YOLO
    model = YOLO(model_path)
    return model

def np_bgr_to_rgb(arr: np.ndarray) -> np.ndarray:
    cv2 = importlib.import_module("cv2")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)

def run_inference(img: Image.Image, conf: float, iou: float, classes_filter: List[int] | None):
    model = load_model(model_path)
    np_img = np.array(img)
    start = time.time()
    results = model.predict(img, conf=conf, iou=iou, classes=classes_filter, verbose=False)
    elapsed = time.time() - start

    res = results[0]
    plotted_bgr = res.plot()
    plotted_rgb = np_bgr_to_rgb(plotted_bgr)

    dets = []
    if res.boxes is not None and len(res.boxes) > 0:
        cls_names = res.names
        for box in res.boxes:
            b = box.xyxy[0].tolist()
            dets.append({
                "bbox_xyxy": [round(float(v), 2) for v in b],
                "conf": round(float(box.conf[0]), 3),
                "cls_id": int(box.cls[0]),
                "cls_name": cls_names[int(box.cls[0])]
            })

    meta = {
        "inference_time_sec": round(elapsed, 3),
        "image_size": list(np_img.shape[:2][::-1]),
        "num_detections": len(dets)
    }
    return plotted_rgb, dets, meta

st.set_page_config(page_title="YOLO Detekcija", page_icon="🤖", layout="wide")
st.markdown(
    """
    <style>
      .center {display:flex;justify-content:center;align-items:center;}
      .logo {max-width: 200px; opacity: 0.95; margin-bottom: 0.5rem;}
      footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="center">', unsafe_allow_html=True)
st.image("assets/logo.png", caption=None, use_container_width=False)
st.markdown('</div>', unsafe_allow_html=True)

st.title("Web detekcija objekata (YOLO) — Više slika")
st.caption("Učitaj jednu ili više slika (drag & drop). Aplikacija prikazuje anotirane rezultate i omogućuje preuzimanje ZIP-a.")

with st.sidebar:
    st.header("Postavke")
    conf = st.slider("Confidence threshold", 0.05, 1.00, 0.5, 0.01)
    iou = st.slider("NMS IoU threshold", 0.1, 0.95, 0.45, 0.01)
    model_files = sorted(
        [os.path.basename(p) for p in glob.glob("models/*.pt")] +
        [os.path.basename(p) for p in glob.glob("models/*.onnx")]
    )
    if not model_files:
        st.warning("U folderu **models/** nije pronađen nijedan model (.pt/.onnx).", icon="⚠️")
    selected_model = st.selectbox("Model datoteka", options=model_files if model_files else ["(nema modela)"])
    model_path = os.path.join("models", selected_model) if model_files else None

uploaded_files = st.file_uploader("Učitaj slike", type=["jpg","jpeg","png"], accept_multiple_files=True, label_visibility="collapsed")

if uploaded_files:
    # Load once to get class names (fast due to cache)
    model = load_model(model_path)
    class_names = list(model.names.values()) if hasattr(model, "names") else []
    classes_filter = None

    with st.expander("Filtriraj klase (opcionalno)"):
        selected = st.multiselect("Prikaži samo odabrane klase:", options=class_names, default=[])
        if selected:
            name_to_id = {v: k for k, v in model.names.items()}
            classes_filter = [name_to_id[name] for name in selected]

    annotated_images = []
    dets_all = []

    cols_per_row = 2 if len(uploaded_files) <= 4 else 3
    cols = st.columns(cols_per_row, gap="large")

    with st.spinner("Pokrećem inferenciju nad svim slikama…"):
        for idx, uploaded in enumerate(uploaded_files):
            img = Image.open(uploaded).convert("RGB")
            plotted_rgb, dets, meta = run_inference(img, conf, iou, classes_filter)
            dets_all.append({"file": uploaded.name, "meta": meta, "detections": dets})

            ann_pil = Image.fromarray(plotted_rgb)
            buf = io.BytesIO()
            out_name = os.path.splitext(uploaded.name)[0] + "_annotated.png"
            ann_pil.save(buf, format="PNG")
            annotated_images.append((out_name, buf.getvalue()))

            col = cols[idx % cols_per_row]
            col.subheader(uploaded.name)
            col.image(plotted_rgb, use_container_width=True, caption=f"N={meta['num_detections']} • {meta['inference_time_sec']} s")
    
    with st.expander("Detalji detekcija (JSON)"):
        st.json(dets_all)

    if annotated_images:
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for fname, data in annotated_images:
                zf.writestr(fname, data)
        zip_buf.seek(0)
        st.download_button("Preuzmi sve anotirane slike (ZIP)", data=zip_buf, file_name="annotated_results.zip", mime="application/zip")
else:
    st.info("Dovucite (drag & drop) jednu ili više slika iznad ili kliknite za odabir datoteka.", icon="📤")
