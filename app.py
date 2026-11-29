"""Univalent Image Transformer: Streamlit app for Algorithm 3.5.1 and the measures of Section 3.8.
Run locally:  streamlit run app.py"""
import numpy as np
import streamlit as st
from PIL import Image
from scipy.ndimage import binary_erosion
from skimage import data
from skimage.metrics import structural_similarity as ssim
import matplotlib
matplotlib.use("Agg")
from matplotlib import colormaps

import univalent_image as U

st.set_page_config(page_title="Univalent Image Transformer", layout="wide")
st.title("Univalent Image Transformer")
st.caption("Backward mapping with interpolation (Algorithm 3.5.1) and the measures MSE, PSNR and SSIM of Section 3.8. "
           "Educational tool for the thesis experiments; it is not a medical device.")


@st.cache_data(show_spinner=False)
def load(source, file_bytes, max_side):
    """Step 1: grayscale image (ITU-R BT.709 weights), reduced to max_side on the longer side."""
    if source == "Upload" and file_bytes is not None:
        import io
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        k = min(1.0, max_side / max(img.size))
        if k < 1:
            img = img.resize((max(2, round(img.width * k)), max(2, round(img.height * k))), Image.LANCZOS)
        return U.to_gray(np.array(img))
    if source == "scikit-image: cell":
        return U.to_gray(data.cell())
    return U.to_gray(data.camera())


def metrics(A, It, valid):
    """Same definitions as evaluate_38.py (scikit-image SSIM: 7x7 window, K1=0.01, K2=0.03)."""
    Af = A.astype(float)
    mse = np.mean((Af - It) ** 2)
    s, smap = ssim(A, It.astype(np.uint8), data_range=255, full=True)
    core = binary_erosion(valid, np.ones((7, 7), bool))
    msec = np.mean((Af[valid] - It[valid]) ** 2)
    return dict(rho=100 * valid.mean(), MSE=mse, PSNR=10 * np.log10(255 ** 2 / mse) if mse > 0 else np.inf,
                SSIM=s, MSEc=msec, PSNRc=10 * np.log10(255 ** 2 / msec) if msec > 0 else np.inf,
                SSIMc=smap[core].mean() if core.any() else np.nan)


with st.sidebar:
    st.header("Image")
    source = st.radio("Source", ["scikit-image: camera", "scikit-image: cell", "Upload"], label_visibility="collapsed")
    up = st.file_uploader("Image file", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"]) if source == "Upload" else None
    max_side = st.slider("Longer side (pixels)", 128, 1024, 512, 32,
                         help="Large images are slower. The thesis experiments use the full size.")
    st.header("Function")
    kind = st.radio("f", ["Möbius g(a, θ)", "z + εz²"], label_visibility="collapsed")
    if kind.startswith("Möb"):
        are = st.slider("Re a", -0.95, 0.95, 0.30, 0.01)
        aim = st.slider("Im a", -0.95, 0.95, 0.00, 0.01)
        th = st.slider("θ (degrees)", -180, 180, 0, 1)
        a = complex(are, aim)
        if abs(a) >= 0.98:
            a *= 0.98 / abs(a)
            st.warning("|a| must be less than 1; a was scaled to |a| = 0.98.")
        f, finv = U.mobius(a, np.deg2rad(th))
    else:
        eps = st.slider("ε", -0.5, 0.5, 0.5, 0.01, help="z + εz² is univalent in the unit disc exactly when |ε| ≤ 1/2.")
        if abs(eps) < 1e-9:
            eps = 1e-9
        f, finv = U.quadratic(eps)
    r = st.slider("Embedding radius r", 0.50, 0.99, 0.90, 0.01)
    interp = st.radio("Interpolation", ["Bilinear", "Nearest neighbour"])

A = load(source, up.getvalue() if up is not None else None, max_side)
if source == "Upload" and up is None:
    st.info("Upload an image in the sidebar.")
    st.stop()

Ip, It, valid, ok = U.run(A, f, finv, r, 0.0, U.bilinear if interp == "Bilinear" else U.nearest)
q = metrics(A, It, valid)

diff = np.abs(A.astype(float) - It)
D = np.zeros(A.shape + (3,), np.uint8)
scale = max(20.0, np.percentile(diff[valid], 99.5)) if valid.any() else 20.0
D[valid] = (colormaps["magma"](np.clip(diff[valid] / scale, 0, 1))[:, :3] * 255).astype(np.uint8)
D[~valid] = (0x7f, 0xb3, 0xd5)

c = st.columns(4)
c[0].image(A.astype(np.uint8), caption="Original I", use_container_width=True, clamp=True)
c[1].image(Ip.astype(np.uint8), caption="Transformed I′", use_container_width=True, clamp=True)
c[2].image(It.astype(np.uint8), caption="Reconstructed Ĩ", use_container_width=True, clamp=True)
c[3].image(D, caption="|I − Ĩ| (blue: not comparable)", use_container_width=True)

st.subheader("Measures")
m = st.columns(4)
m[0].metric("Comparable pixels ρ", f"{q['rho']:.1f} %")
m[1].metric("MSE (comparable)", f"{q['MSEc']:.2f}")
m[2].metric("PSNR (comparable)", f"{q['PSNRc']:.1f} dB")
m[3].metric("SSIM (comparable)", f"{q['SSIMc']:.3f}")
with st.expander("Whole image (pixels outside the comparable region count as errors)"):
    st.write(f"MSE = {q['MSE']:.2f},  PSNR = {q['PSNR']:.2f} dB,  SSIM = {q['SSIM']:.3f}")
if not kind.startswith("Möb"):
    st.write(f"Pixels of the disc with no source in the image domain: {100 * (1 - ok.mean()):.2f} %")
