
import io
import os
import time

import gdown
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO


MODEL_PATH = "best.pt"
GOOGLE_DRIVE_FILE_ID = "12U15WeEGTccAA1_speQWJi3QrkXRUgM4"


# ---------- Page settings ----------
st.set_page_config(
    page_title="Vehicle Detection",
    page_icon="🚗",
    layout="wide",
)


# ---------- Styling ----------
st.markdown(
    """
    <style>
    .block-container { padding-top: 3.5rem; max-width: 1200px; }

    .hero {
        background: linear-gradient(120deg, #1e3a8a 0%, #2563eb 55%, #06b6d4 100%);
        border-radius: 18px;
        padding: 2rem 2.25rem;
        margin-bottom: 1.5rem;
    }
    .hero h1 { color: #fff; margin: 0; padding: 0; font-size: 2.1rem; }
    .hero p { color: rgba(255,255,255,.88); margin: .5rem 0 0; font-size: 1.05rem; }

    [data-testid="stMetric"] {
        background: rgba(37, 99, 235, .08);
        border: 1px solid rgba(37, 99, 235, .25);
        border-radius: 14px;
        padding: 1rem 1.25rem;
    }

    [data-testid="stImage"] img { border-radius: 12px; }
    </style>

    <div class="hero">
        <h1>🚗 Vehicle Detection System</h1>
        <p>Upload a road or traffic image and let YOLO find the vehicles.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------- Model Download and Loading ----------
@st.cache_resource(show_spinner="Downloading and loading model...")
def load_model():

    if not os.path.exists(MODEL_PATH):

        url = f"https://drive.google.com/uc?id={GOOGLE_DRIVE_FILE_ID}"

        downloaded_file = gdown.download(
            url,
            MODEL_PATH,
            quiet=False
        )

        if downloaded_file is None:
            raise RuntimeError(
                "Model download failed. Check your Google Drive sharing settings."
            )

    if os.path.getsize(MODEL_PATH) == 0:
        raise RuntimeError("Downloaded model file is empty.")

    return YOLO(MODEL_PATH)


try:
    model = load_model()

except Exception as e:
    st.error(f"Could not download or load the model: {e}")
    st.stop()


# ---------- Sidebar ----------
with st.sidebar:

    st.header("⚙️ Settings")

    confidence = st.slider(
        "Confidence threshold",
        0.1,
        1.0,
        0.25,
        0.05,
        help="Higher values show fewer, more certain detections.",
    )

    st.divider()

    st.subheader("Detectable classes")

    st.markdown(
        "\n".join(f"- {name}" for name in model.names.values())
    )


# ---------- Upload ----------
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "jfif"],
)

if not uploaded_file:
    st.info("👆 Upload a JPG, JPEG, PNG or JFIF image to get started.")
    st.stop()


# ---------- Image Preprocessing ----------
image = ImageOps.exif_transpose(
    Image.open(uploaded_file)
).convert("RGB")


# ---------- Detection ----------
run_key = (uploaded_file.file_id, confidence)

clicked = st.button(
    "🔍 Detect Vehicles",
    type="primary",
    width="stretch"
)


if clicked:

    with st.spinner("Detecting vehicles..."):

        start = time.perf_counter()

        result = model.predict(
            image,
            conf=confidence,
            imgsz=640
        )[0]

        elapsed = time.perf_counter() - start


    detections = [
        {
            "Class": model.names[int(box.cls[0])],
            "Confidence": float(box.conf[0]) * 100,
        }
        for box in result.boxes
    ]


    st.session_state["run"] = {
        "key": run_key,
        "output": result.plot()[:, :, ::-1].copy(),
        "detections": detections,
        "elapsed": elapsed,
    }


run = st.session_state.get("run")


# ---------- Preview ----------
if not run or run["key"] != run_key:

    _, middle, _ = st.columns([1, 2, 1])

    middle.image(
        image,
        caption="Preview",
        width="stretch"
    )

    st.stop()


# ---------- Results ----------
df = pd.DataFrame(
    run["detections"],
    columns=["Class", "Confidence"]
)

st.divider()


# ---------- Metrics ----------
m1, m2, m3, m4 = st.columns(4)

m1.metric("Vehicles found", len(df))

m2.metric("Vehicle types", df["Class"].nunique())

m3.metric(
    "Avg. confidence",
    f"{df['Confidence'].mean():.1f}%" if len(df) else "—"
)

m4.metric(
    "Processing time",
    f"{run['elapsed']:.2f} s"
)


# ---------- Display Images ----------
col1, col2 = st.columns(2)

with col1:

    st.subheader("Original")

    st.image(
        image,
        width="stretch"
    )


with col2:

    st.subheader("Detections")

    st.image(
        run["output"],
        width="stretch"
    )


# ---------- Download Results ----------
buffer = io.BytesIO()

Image.fromarray(run["output"]).save(
    buffer,
    format="PNG"
)


d1, d2 = st.columns(2)

d1.download_button(
    "⬇️ Download annotated image",
    buffer.getvalue(),
    file_name="detections.png",
    mime="image/png",
    width="stretch",
)


d2.download_button(
    "⬇️ Download results (CSV)",
    df.to_csv(index=False),
    file_name="detections.csv",
    mime="text/csv",
    width="stretch",
    disabled=df.empty,
)


if df.empty:

    st.warning(
        "No vehicles detected. Try lowering the confidence threshold."
    )

    st.stop()


# ---------- Detection Summary ----------
st.subheader("Detection Summary")

tab1, tab2 = st.tabs([
    "📊 By type",
    "📋 All detections"
])


with tab1:

    counts = (
        df["Class"]
        .value_counts()
        .rename_axis("Class")
        .reset_index(name="Count")
    )

    st.bar_chart(
        counts,
        x="Class",
        y="Count",
        horizontal=True
    )


with tab2:

    table = (
        df.sort_values(
            "Confidence",
            ascending=False
        )
        .reset_index(drop=True)
    )

    table.index += 1

    st.dataframe(
        table,
        width="stretch",
        column_config={
            "Confidence": st.column_config.ProgressColumn(
                "Confidence",
                format="%.1f%%",
                min_value=0,
                max_value=100
            )
        },
    )
