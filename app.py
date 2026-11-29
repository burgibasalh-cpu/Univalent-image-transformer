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

import pandas as pd
import univalent_image as U
import steps as S
import report as REP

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

interp_name = "bilinear" if interp == "Bilinear" else "nearest"
interp_fn = U.bilinear if interp_name == "bilinear" else U.nearest
tab1, tab2 = st.tabs(["Image", "Step by step"])

# ---------------------------------------------------------------- tab 1: whole images
with tab1:
    if source == "Upload" and up is None:
        st.info("Upload an image in the sidebar.")
    else:
        A = load(source, up.getvalue() if up is not None else None, max_side)
        Ip, It, valid, ok = U.run(A, f, finv, r, 0.0, interp_fn)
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

        st.subheader("Report")
        lang = st.radio("Report language", ["English", "العربية"], horizontal=True)
        params = {"a": a, "theta_deg": th} if kind.startswith("Möb") else {"eps": eps}
        text = REP.build(A, It, valid, ok, q, "mobius" if kind.startswith("Möb") else "quad", params, interp_name, r, lang)
        st.markdown(text)
        st.download_button("Download the report (.md)", text, file_name="report.md", mime="text/markdown")

# ---------------------------------------------------------------- tab 2: small image, every step
with tab2:
    st.write("Enter a small image and see every number of Algorithm 3.5.1. "
             "The function, r and the interpolation are those of the sidebar.")
    how = st.radio("Image", ["Generate", "Type the matrix"], horizontal=True)
    if how == "Generate":
        g = st.columns(4)
        M2 = g[0].number_input("M (columns)", 2, 40, 25)
        N2 = g[1].number_input("N (rows)", 2, 40, 25)
        kind2 = g[2].selectbox("Content", ["Random", "Gradient", "Checkerboard"])
        seed = g[3].number_input("Seed", 0, 9999, 1)
        A2 = S.make_image(kind2, int(M2), int(N2), int(seed))
    else:
        txt = st.text_area("Rows on separate lines; values 0 to 255 separated by spaces",
                           "10 20 30 40\n50 60 70 80\n90 100 110 120\n130 140 150 160", height=140)
        try:
            A2 = S.parse_matrix(txt)
        except ValueError as e:
            st.error(str(e)); A2 = None
    if A2 is not None and min(A2.shape) >= 2:
        N2, M2 = A2.shape
        tab = S.compute(A2, f, finv, r, interp_fn)
        idx = pd.RangeIndex(N2, name="n  (row)")
        cols = pd.RangeIndex(M2, name="m  (column)")
        cplx = lambda Z: pd.DataFrame(np.vectorize(lambda z: f"{z.real:.4f}{z.imag:+.4f}i")(Z), index=idx, columns=cols)
        num = lambda X, d=0: pd.DataFrame(np.round(X, d), index=idx, columns=cols)

        st.subheader("Trace one pixel")
        p = st.columns(2)
        mm = p[0].number_input("m (column)", 0, M2 - 1, min(M2 - 1, M2 // 2))
        nn = p[1].number_input("n (row)", 0, N2 - 1, min(N2 - 1, N2 // 2))
        rows = S.trace(A2, tab, int(mm), int(nn), r, interp_name)
        st.table(pd.DataFrame(rows, columns=["Step", "Formula", "Value"]).set_index("Step"))

        st.subheader("Tables")
        t1, t2, t3, t4, t5, t6 = st.tabs(["I", "w", "ζ = f⁻¹(w)", "s, t", "I′", "Ĩ"])
        with t1: st.dataframe(num(A2))
        with t2: st.dataframe(cplx(tab["w"]))
        with t3: st.dataframe(cplx(tab["zeta"]))
        with t4:
            st.write("s")
            st.dataframe(num(tab["s"], 4))
            st.write("t")
            st.dataframe(num(tab["t"], 4))
            st.write("Source inside the image (1) or not (0)")
            st.dataframe(num(tab["inside"].astype(int)))
        with t5: st.dataframe(num(tab["Ip"]))
        with t6:
            st.dataframe(num(tab["It"]))
            st.write("Comparable pixels (1) and the measures on them")
            st.dataframe(num(tab["valid"].astype(int)))
        v = tab["valid"]
        if v.any():
            mse = float(np.mean((A2.astype(float)[v] - tab["It"][v]) ** 2))
            st.write(f"ρ = {100 * v.mean():.2f} %,  MSE = {mse:.2f},  "
                     f"PSNR = {10 * np.log10(255 ** 2 / mse) if mse > 0 else float('inf'):.2f} dB")
        st.image(np.kron(np.clip(tab["Ip"], 0, 255), np.ones((max(1, 240 // max(M2, N2)),) * 2)).astype(np.uint8),
                 caption="Transformed image I′ (enlarged)", clamp=True)
