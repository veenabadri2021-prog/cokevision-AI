"""Dashboard: collects settings, runs the pipeline, shows results."""
import plotly.express as px
import streamlit as st

from src.features import measure_pores, porosity
from src.preprocessing import denoise, load_gray
from src.segmentation import draw_outlines, segment_pores

st.set_page_config(page_title="CokeVision AI", layout="wide")
st.markdown("""<style>
[data-testid="stMetric"] {background:#122743; border-left:4px solid #14b8a6;
  border-radius:6px; padding:14px;}
</style>""", unsafe_allow_html=True)
st.title("CokeVision AI")
st.caption("Automated coke microstructure and pore analysis")

with st.sidebar:
    st.header("Analysis settings")
    file = st.file_uploader("Microscopic image", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])
    crop = st.slider("Crop from bottom (%), to remove a scale bar", 0, 30, 0)
    median_size = st.select_slider("Median filter size", [1, 3, 5, 7], 3)
    gaussian_size = st.select_slider("Gaussian filter size", [1, 3, 5, 7], 5)
    kernel_size = st.select_slider("Morphology kernel size", [1, 3, 5, 7], 3)
    min_area = st.number_input("Smallest pore (pixels)", 1, 10000, 30)
    scale = st.number_input("Micrometres per pixel (0 = unknown)", 0.0, 1000.0, 0.0, format="%.4f")

if file is None:
    st.info("Upload a microscopic coke image in the sidebar to start.")
    st.stop()

try:
    gray = load_gray(file.getvalue())
except ValueError as error:
    st.error(str(error))
    st.stop()

gray = gray[: int(gray.shape[0] * (1 - crop / 100))]
smooth = denoise(gray, median_size, gaussian_size)
binary, mask, labels = segment_pores(smooth, kernel_size, min_area)
pores = measure_pores(labels)
total_porosity = porosity(mask)

unit = "px"
if scale > 0:                      # convert only when calibration is known
    pores["area"] *= scale**2
    pores["perimeter"] *= scale
    unit = "µm"

# Cut-off pores have the wrong shape, so averages use complete pores only.
full = pores[~pores["touches_edge"]]


def fmt(value, digits=2):
    return "n/a" if value != value else f"{value:,.{digits}f}"   # NaN != NaN


c = st.columns(3)
c[0].metric("Porosity", f"{total_porosity:.2f}%")
c[1].metric("Pores detected", len(pores))
c[2].metric(f"Mean area ({unit}²)", fmt(full["area"].mean(), 1))
c = st.columns(4)
c[0].metric(f"Mean perimeter ({unit})", fmt(full["perimeter"].mean(), 1))
c[1].metric("Mean circularity", fmt(full["circularity"].mean()))
c[2].metric("Mean aspect ratio", fmt(full["aspect_ratio"].mean()))
c[3].metric("Mean eccentricity", fmt(full["eccentricity"].mean()))
st.caption(f"Shape averages use {len(full)} pores that do not touch the image edge.")

left, right = st.columns(2)
left.image(gray, caption="Original (grayscale)", width="stretch")
right.image(draw_outlines(gray, mask), caption="Detected pore boundaries", width="stretch")

steps, table, chart = st.tabs(["Processing steps", "Pore measurements", "Size distribution"])
with steps:
    a, b, d = st.columns(3)
    a.image(smooth, caption="1. Noise removed", width="stretch")
    b.image(binary, caption="2. Otsu threshold", width="stretch")
    d.image(mask, caption="3. Morphology and size filter", width="stretch")
with table:
    st.dataframe(pores, hide_index=True, width="stretch")
with chart:
    if full.empty:
        st.write("No complete pores to plot.")
    else:
        fig = px.histogram(full, x="area", nbins=30, labels={"area": f"Pore area ({unit}²)"},
                           color_discrete_sequence=["#14b8a6"])
        st.plotly_chart(fig.update_layout(yaxis_title="Number of pores"))
