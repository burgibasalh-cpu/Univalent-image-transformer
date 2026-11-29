"""Step-by-step tables for Algorithm 3.5.1 on a small image (no Streamlit needed)."""
import numpy as np
import univalent_image as U


def make_image(kind, M, N, seed=1):
    """Small test images with values in {0,...,255}; array shape (N, M), A[n, m] = I(m, n)."""
    rng = np.random.default_rng(seed)
    if kind == "Random":
        return rng.integers(0, 256, size=(N, M)).astype(np.uint8)
    n, m = np.mgrid[0:N, 0:M]
    if kind == "Gradient":
        return np.rint(255 * (m / max(M - 1, 1) + n / max(N - 1, 1)) / 2).astype(np.uint8)
    if kind == "Checkerboard":
        return (255 * (((m // 2) + (n // 2)) % 2)).astype(np.uint8)
    return np.zeros((N, M), np.uint8)


def parse_matrix(text):
    """Rows on separate lines, values separated by spaces or commas."""
    rows = [[float(v) for v in line.replace(",", " ").split()] for line in text.strip().splitlines() if line.strip()]
    if not rows or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("All rows must have the same number of values.")
    A = np.array(rows)
    if A.min() < 0 or A.max() > 255:
        raise ValueError("Values must lie in 0..255.")
    return np.rint(A).astype(np.uint8)


def compute(A, f, finv, r, interp):
    """Steps 2-8 with every intermediate table."""
    N, M = A.shape
    w, h = U.embed(M, N, r)                                   # Step 2
    zeta, ok = finv(w)                                        # Step 4
    s = (M - 1) / 2.0 * (zeta.real / h + 1.0)                 # Step 5
    t = (N - 1) / 2.0 * (zeta.imag / h + 1.0)
    inside = ok & (s >= 0) & (s <= M - 1) & (t >= 0) & (t <= N - 1)
    Ip2, It2, valid2, _ = U.run(A.astype(float), f, finv, r, 0.0, interp)   # Step 8
    return dict(w=w, h=h, zeta=zeta, ok=ok, s=s, t=t, inside=inside, Ip=Ip2, It=It2, valid=valid2)


def trace(A, tab, m, n, r, interp):
    """Rows (step, formula, value) for the pixel (m, n)."""
    N, M = A.shape
    h = tab["h"]
    w, z, s, t = tab["w"][n, m], tab["zeta"][n, m], tab["s"][n, m], tab["t"][n, m]
    rows = [
        ("Step 2", "w = φ(m,n) = h[x_m + i y_n],  h = r/√2", f"h = {h:.6f},  w = {w.real:.6f} {w.imag:+.6f}i"),
        ("Step 4", "ζ = f⁻¹(w)", f"ζ = {z.real:.6f} {z.imag:+.6f}i" + ("" if tab["ok"][n, m] else "   (ζ is not in the domain)")),
        ("Step 5", "s = (M−1)/2 · (Re ζ / h + 1)", f"s = {s:.6f}"),
        ("Step 5", "t = (N−1)/2 · (Im ζ / h + 1)", f"t = {t:.6f}"),
    ]
    if not tab["inside"][n, m]:
        rows.append(("Step 6", "(s, t) must satisfy 0 ≤ s ≤ M−1 and 0 ≤ t ≤ N−1", "Not satisfied: I′(m,n) = c₀ = 0 (background)"))
        return rows
    if interp == "nearest":
        sn, tn = int(np.clip(np.rint(s), 0, M - 1)), int(np.clip(np.rint(t), 0, N - 1))
        rows.append(("Step 6", "nearest pixel (round s, round t)", f"({sn}, {tn}),  I = {int(A[tn, sn])}"))
        rows.append(("Step 7", "I′(m,n) = I(round s, round t)", f"{int(A[tn, sn])}"))
        return rows
    s0, t0 = min(int(np.floor(s)), M - 2), min(int(np.floor(t)), N - 2)
    lam, mu = s - s0, t - t0
    a, b, c, d = (float(A[t0, s0]), float(A[t0, s0 + 1]), float(A[t0 + 1, s0]), float(A[t0 + 1, s0 + 1]))
    val = (1 - lam) * (1 - mu) * a + lam * (1 - mu) * b + (1 - lam) * mu * c + lam * mu * d
    rows += [
        ("Step 6", "s₀ = min(⌊s⌋, M−2),  t₀ = min(⌊t⌋, N−2)", f"s₀ = {s0},  t₀ = {t0}"),
        ("Step 6", "λ = s − s₀,  μ = t − t₀", f"λ = {lam:.6f},  μ = {mu:.6f}"),
        ("Step 6", "I(s₀,t₀), I(s₀+1,t₀), I(s₀,t₀+1), I(s₀+1,t₀+1)", f"{a:g},  {b:g},  {c:g},  {d:g}"),
        ("Step 6", "(1−λ)(1−μ)I₀₀ + λ(1−μ)I₁₀ + (1−λ)μ I₀₁ + λμ I₁₁", f"{val:.6f}"),
        ("Step 7", "I′(m,n) = round(value)", f"{int(np.clip(np.rint(val), 0, 255))}"),
    ]
    return rows
