"""Algorithm 3.5.1: transformation of a digital image by a univalent function f
(backward mapping + bilinear interpolation).  Convention of Definition 3.3.1:
M = number of columns, N = number of rows, I(m,n) = A[n, m]."""
import numpy as np


def embed(M, N, r):
    """Step 2: w_{m,n} = phi(m,n), array of shape (N, M)."""
    h = r / np.sqrt(2.0)
    u = h * (2.0 * np.arange(M) / (M - 1) - 1.0)
    v = h * (2.0 * np.arange(N) / (N - 1) - 1.0)
    return u[None, :] + 1j * v[:, None], h


def bilinear(A, s, t):
    """Step 6 (Definition 3.4.1, with the edge correction)."""
    N, M = A.shape
    s0 = np.minimum(np.floor(s).astype(int), M - 2)
    t0 = np.minimum(np.floor(t).astype(int), N - 2)
    lam, mu = s - s0, t - t0
    return ((1 - lam) * (1 - mu) * A[t0, s0] + lam * (1 - mu) * A[t0, s0 + 1]
            + (1 - lam) * mu * A[t0 + 1, s0] + lam * mu * A[t0 + 1, s0 + 1])


def nearest(A, s, t):
    N, M = A.shape
    return A[np.clip(np.rint(t).astype(int), 0, N - 1),
             np.clip(np.rint(s).astype(int), 0, M - 1)]


# ---- univalent functions: each returns (function, source map of its inverse) ----
def mobius(a, theta):
    """f = g_{a,theta}.  Returns f and f^{-1}; f^{-1}(w) is always defined (f(D)=D)."""
    b = -np.exp(1j * theta) * a
    f = lambda z: np.exp(1j * theta) * (z - a) / (1 - np.conj(a) * z)
    finv = lambda w: (np.exp(-1j * theta) * (w - b) / (1 - np.conj(b) * w),
                      np.ones(np.shape(w), bool))
    return f, finv


def quadratic(eps):
    """f(z) = z + eps z^2, univalent on D iff |eps| <= 1/2.  The inverse is
    (-1 + sqrt(1+4 eps w)) / (2 eps); of the two roots we keep the one in D.
    The second return value is the membership test w in f(D)."""
    f = lambda z: z + eps * z * z

    def finv(w):
        sq = np.sqrt(1 + 4 * eps * w)
        z1, z2 = (-1 + sq) / (2 * eps), (-1 - sq) / (2 * eps)
        z = np.where(np.abs(z1) <= np.abs(z2), z1, z2)
        return z, np.abs(z) < 1
    return f, finv


def backward(A, source, r, c0, interp=bilinear):
    """Steps 4-7.  source(w) -> (zeta, ok): source point and membership test."""
    N, M = A.shape
    w, h = embed(M, N, r)
    zeta, ok = source(w)
    s = (M - 1) / 2.0 * (zeta.real / h + 1.0)       # Step 5
    t = (N - 1) / 2.0 * (zeta.imag / h + 1.0)
    inside = ok & (s >= 0) & (s <= M - 1) & (t >= 0) & (t <= N - 1)
    out = np.full((N, M), float(c0))
    out[inside] = interp(A, s[inside], t[inside])
    return np.clip(np.rint(out), 0, 255), inside, ok


def run(A, f, finv, r=0.9, c0=0.0, interp=bilinear):
    """Steps 3-8: I', reconstructed image, and the mask of comparable pixels."""
    A = A.astype(float)
    Ip, in1, ok1 = backward(A, finv, r, c0, interp)                 # I'
    fsrc = lambda w: (f(w), np.ones(np.shape(w), bool))             # Step 8
    It, in2, _ = backward(Ip, fsrc, r, c0, interp)
    # comparable pixels: source of the second map inside, and that pixel of I'
    # itself was taken from inside the image
    N, M = A.shape
    w, h = embed(M, N, r)
    z2 = f(w)
    ix = np.clip(np.rint((M - 1) / 2 * (z2.real / h + 1)).astype(int), 0, M - 1)
    iy = np.clip(np.rint((N - 1) / 2 * (z2.imag / h + 1)).astype(int), 0, N - 1)
    valid = in2 & in1[iy, ix]
    return Ip, It, valid, ok1


def to_gray(X):
    """Step 1: grayscale conversion by Rec. ITU-R BT.709 (Part 2, item 3.2):
    I = 0.2126 R + 0.7152 G + 0.0722 B, rounded to {0,...,255}."""
    if X.ndim == 2:
        return X
    w = np.array([0.2126, 0.7152, 0.0722])
    return np.clip(np.rint(X[..., :3].astype(float) @ w), 0, 255).astype(np.uint8)
