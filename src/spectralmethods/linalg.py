r"""Linear-algebra kernels shared by the algorithms.

The central quantity in Colbrook & Hansen (2022) is the injection modulus (smallest singular
value) of rectangular truncations of shifted operators,

.. math:: \sigma_{\inf}\big(P_{f(n)}(A - zI)P_n\big),

which has to be evaluated for many grid points :math:`z`. :func:`shifted_sigma_min` does this in
batches with several interchangeable methods:

``"svd"``
    Batched dense SVD (``torch.linalg.svdvals``). Accurate to :math:`O(u\|B\|)`; the default.
``"gram"``
    Batched Hermitian eigen-decomposition of the :math:`n\times n` Gram matrix :math:`B^*B`,
    which is assembled cheaply for every :math:`z` from three precomputed matrices. The returned
    value is the *residual* :math:`\|Bv\|/\|v\|` of the computed eigenvector :math:`v`, which is
    an upper bound for :math:`\sigma_{\inf}(B)` up to rounding in one matrix-vector product
    (exactly the quantity needed for error bounds). Fast, but loses accuracy when
    :math:`\sigma_{\inf}` is tiny compared with :math:`\|B\|`.
``"sparse"``
    CPU only, per point: shift-invert Lanczos (ARPACK) on the sparse Gram matrix, followed by
    the same residual bound. Much faster for large banded truncations (25x at ``n=1000`` for a
    pentadiagonal matrix), and always a valid upper bound, but because it works with
    :math:`B^*B` it becomes inaccurate when :math:`\|B\|/\sigma_{\inf}(B)` exceeds roughly
    :math:`10^{6}` (e.g. near eigenvalues of operators with large matrix entries). Use it for
    pseudospectra and moderately conditioned problems; use ``"svd"`` for tight error bounds.
``"cholesky"``
    The paper's ``DistSpec`` strategy: find the smallest :math:`l` with :math:`B^*B - (l/n)^2 I`
    not positive definite, by bisection using (batched) Cholesky factorisations. Precision is
    the chosen resolution (``1/n`` in the paper).

Other kernels implement the finite-arithmetic building blocks used in the proofs:
positive-definiteness tests, inertia (number of negative eigenvalues) via the
:math:`PBP^T=LDL^*` decomposition (Lemma 6.8) and eigenvalues to a prescribed precision via
bisection on inertia (Corollary 6.9).
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from .backend import real_dtype, to_numpy

__all__ = [
    "rect_identity",
    "shifted_sigma_min",
    "is_pos_def",
    "inertia_negative",
    "eigenvalues_to_precision",
    "ldl_negative_direction",
    "sparse_shifted_sigma_min",
    "SIGMA_METHODS",
]

SIGMA_METHODS = ("svd", "gram", "sparse", "cholesky")


def rect_identity(m: int, n: int, *, device=None, dtype=None) -> torch.Tensor:
    r"""The :math:`m\times n` matrix :math:`P_mIP_n` (ones on the leading diagonal)."""
    return torch.eye(m, n, device=device, dtype=dtype)


def _batches(k: int, batch_size: int):
    for s in range(0, k, batch_size):
        yield slice(s, min(k, s + batch_size))


def _auto_batch(m: int, n: int, itemsize: int, budget_bytes: float = 2.5e8) -> int:
    """Number of shifted ``m x n`` matrices that fit in a memory budget (with workspace)."""
    return max(1, int(budget_bytes // (3 * m * n * itemsize)))


def shifted_sigma_min(
    M: torch.Tensor,
    z: torch.Tensor,
    *,
    method: str = "svd",
    batch_size: int | None = None,
    resolution: float | None = None,
    sparse_matrix: sp.sparray | None = None,
    col_offset: int = 0,
) -> torch.Tensor:
    r"""Smallest singular values :math:`\sigma_{\inf}(M - z\,\tilde I)` for a batch of shifts.

    Here :math:`M` is an :math:`m\times n` block (:math:`m\ge n`) of an infinite matrix whose
    columns start at column ``col_offset`` (rows always start at 0), and :math:`\tilde I` is the
    corresponding block of the identity, i.e. :math:`\tilde I_{ij}=1` iff ``i == j + col_offset``.

    Parameters
    ----------
    M
        Dense ``(m, n)`` tensor; its device/dtype determine where the computation runs.
    z
        1-D complex tensor of shifts.
    method
        One of ``"svd"``, ``"gram"``, ``"sparse"``, ``"cholesky"`` (see module docstring).
    batch_size
        Number of shifts processed at once (default: chosen from a ~250MB memory budget).
    resolution
        Required for ``method="cholesky"``: the returned values are multiples of
        ``resolution`` with ``value - resolution < sigma <= value``.
    sparse_matrix
        Optional sparse copy of ``M`` (CPU) used by ``method="sparse"``.
    col_offset
        Column index of the first column of ``M`` in the infinite matrix.

    Returns
    -------
    torch.Tensor
        Real tensor of shape ``z.shape`` on ``M.device``.
    """
    if method not in SIGMA_METHODS:
        raise ValueError(f"method must be one of {SIGMA_METHODS}, got {method!r}")
    m, n = M.shape
    if m < n:
        raise ValueError("expected a tall (or square) block, m >= n")
    z = torch.as_tensor(z).to(device=M.device, dtype=M.dtype).reshape(-1)
    out_dtype = real_dtype(M.dtype)
    if method in ("svd", "gram", "cholesky") and M.is_complex():
        # real matrix and real shifts (self-adjoint problems on the real line): real arithmetic
        # is several times faster than complex
        if not torch.any(M.imag) and not torch.any(z.imag):
            M, z = M.real.contiguous(), z.real.contiguous()
    out = torch.empty(z.shape, device=M.device, dtype=out_dtype)
    if z.numel() == 0 or n == 0:
        return out.fill_(math.inf) if n == 0 else out
    Itil = torch.zeros(m, n, device=M.device, dtype=M.dtype)
    k = torch.arange(n, device=M.device)
    inside = (k + col_offset) < m
    Itil[(k + col_offset)[inside], k[inside]] = 1
    bs = batch_size or _auto_batch(m, n, M.element_size())

    if method == "svd":
        for s in _batches(z.numel(), bs):
            B = M[None] - z[s, None, None] * Itil[None]
            out[s] = torch.linalg.svdvals(B)[:, -1]
        return out

    if method in ("gram", "cholesky"):
        G = M.mH @ M  # n x n
        H = Itil.mH @ M  # n x n
        K = Itil.mH @ Itil  # n x n (identity unless the block is cut off)
        if method == "gram":
            for s in _batches(z.numel(), bs):
                zz = z[s, None, None]
                S = G[None] - zz * H.mH[None] - zz.conj() * H[None] + (zz.abs() ** 2) * K[None]
                _, V = torch.linalg.eigh(S)
                v = V[:, :, 0]  # (b, n), unit norm
                Bv = (M[None] @ v[..., None]).squeeze(-1) - z[s, None] * (Itil @ v.T).T
                out[s] = torch.linalg.vector_norm(Bv, dim=1)
            return out
        if resolution is None or resolution <= 0:
            raise ValueError("method='cholesky' requires a positive resolution")
        return _cholesky_bisection(G, H, K, z, float(resolution), bs, out)

    # sparse: CPU, per point
    Ms = sparse_matrix if sparse_matrix is not None else sp.csr_array(to_numpy(M))
    vals = sparse_shifted_sigma_min(Ms, to_numpy(z), col_offset=col_offset)
    return torch.as_tensor(vals, device=M.device, dtype=out.dtype)


def sparse_shifted_sigma_min(Ms: sp.sparray, z, *, col_offset: int = 0) -> np.ndarray:
    r"""CPU/sparse version of :func:`shifted_sigma_min` (``method="sparse"``).

    For each shift, computes the eigenvector of the smallest eigenvalue of the sparse Gram
    matrix :math:`B^*B` by shift-invert Lanczos (ARPACK) and returns the residual
    :math:`\|Bv\|/\|v\|\ge\sigma_{\inf}(B)`. Cost per shift is a sparse factorisation, so this
    scales to truncations with tens of thousands of columns when :math:`B` is banded.
    """
    Ms = sp.csr_array(Ms)
    m, n = Ms.shape
    k = np.arange(n)
    inside = (k + col_offset) < m
    Is = sp.csr_array(
        (np.ones(inside.sum()), ((k + col_offset)[inside], k[inside])), shape=(m, n)
    )
    zs = np.atleast_1d(np.asarray(z, dtype=complex))
    vals = np.empty(zs.shape)
    for t, zt in enumerate(zs):
        vals[t] = _sparse_sigma_min(Ms - zt * Is)
    return vals


def _cholesky_bisection(G, H, K, z, h, bs, out):
    """Smallest l with S(z) - (l h)^2 I not positive definite, by doubling + bisection."""
    n = G.shape[0]
    eye = torch.eye(n, device=G.device, dtype=G.dtype)
    for s in _batches(z.numel(), bs):
        zz = z[s, None, None]
        S = G[None] - zz * H.mH[None] - zz.conj() * H[None] + (zz.abs() ** 2) * K[None]

        def not_pd(l: torch.Tensor, S: torch.Tensor = S) -> torch.Tensor:
            shift = (l.to(S.real.dtype) * h) ** 2
            info = torch.linalg.cholesky_ex(S - shift[:, None, None] * eye).info
            return info != 0

        b = S.shape[0]
        hi = torch.ones(b, dtype=torch.long, device=G.device)
        active = ~not_pd(hi)
        while active.any():  # exponential search for an upper end
            hi = torch.where(active, hi * 2, hi)
            active = active & ~not_pd(hi)
        lo = hi // 2  # S - (lo h)^2 is PD (or lo = 0)
        while ((hi - lo) > 1).any():
            mid = (lo + hi) // 2
            bad = not_pd(mid)
            hi = torch.where(bad, mid, hi)
            lo = torch.where(bad, lo, mid)
        out[s] = hi.to(out.dtype) * h
    return out


def _sparse_sigma_min(B: sp.sparray) -> float:
    """Residual upper bound for sigma_min of a sparse tall matrix via shift-invert Lanczos."""
    S = (B.conj().T @ B).tocsc()
    n = S.shape[0]
    if n <= 64:
        w, V = np.linalg.eigh(S.toarray())
        v = V[:, 0]
    else:
        scale = spla.norm(S, 1)
        try:
            _, V = spla.eigsh(S, k=1, sigma=-1e-12 * scale, which="LM")
            v = V[:, 0]
        except (spla.ArpackNoConvergence, RuntimeError):
            w, V = np.linalg.eigh(S.toarray())
            v = V[:, 0]
    return float(np.linalg.norm(B @ v) / np.linalg.norm(v))


# ---------------------------------------------------------------------------------------------
# Positive definiteness, inertia and eigenvalues (Lemma 6.8 and Corollary 6.9)
# ---------------------------------------------------------------------------------------------


def is_pos_def(S: torch.Tensor) -> torch.Tensor:
    """``IsPosDef`` of Appendix A: batched positive-definiteness test via Cholesky.

    Accepts ``(..., n, n)`` Hermitian tensors and returns a boolean tensor of shape ``(...)``.
    """
    return torch.linalg.cholesky_ex(S).info == 0


def _ldl(H: np.ndarray):
    lu, d, perm = sla.ldl(H, lower=True, hermitian=True)
    return lu, d, perm


def _block_structure(d: np.ndarray) -> list[tuple[int, int]]:
    """Split the block-diagonal D of an LDL* factorisation into (start, size) blocks."""
    blocks, i, n = [], 0, d.shape[0]
    while i < n:
        if i + 1 < n and d[i + 1, i] != 0:
            blocks.append((i, 2))
            i += 2
        else:
            blocks.append((i, 1))
            i += 1
    return blocks


def inertia_negative(H, method: str = "ldl") -> int:
    r"""Number of negative eigenvalues of a Hermitian matrix (Lemma 6.8).

    ``method="ldl"`` follows the proof of Lemma 6.8: compute :math:`PHP^T=LDL^*` with
    Bunch-Kaufman pivoting and apply Sylvester's law of inertia to the :math:`1\times1` and
    :math:`2\times2` blocks of :math:`D` (the sign pattern of a :math:`2\times2` block follows
    from its trace and determinant). ``method="eigh"`` simply counts negative eigenvalues.
    """
    H = to_numpy(H).astype(np.complex128)
    if method == "eigh":
        return int(np.sum(np.linalg.eigvalsh(H) < 0))
    if method != "ldl":
        raise ValueError("method must be 'ldl' or 'eigh'")
    _, d, _ = _ldl(H)
    count = 0
    for i, size in _block_structure(d):
        if size == 1:
            count += int(d[i, i].real < 0)
        else:
            blk = d[i : i + 2, i : i + 2]
            tr, det = np.trace(blk).real, np.linalg.det(blk).real
            if det < 0:
                count += 1  # one positive, one negative eigenvalue
            elif tr < 0:
                count += 2
    return count


def eigenvalues_to_precision(H, eps: float, method: str = "eigh") -> np.ndarray:
    r"""All eigenvalues of a Hermitian matrix, in increasing order, to precision ``eps``.

    ``method="bisection"`` is the constructive proof of Corollary 6.9: locate the spectrum in
    :math:`(-m_1, m_1)` and, for each :math:`k`, find the smallest grid point :math:`j/m_2`
    with at least :math:`k` eigenvalues below it, using only inertia counts (Lemma 6.8). We use
    bisection rather than the linear scan of the proof (as suggested in Remark 6.10), so the
    cost is logarithmic in ``1/eps``. ``method="eigh"`` calls LAPACK (backward stable, the
    practical choice; its error is :math:`O(u\|H\|)`).
    """
    H = to_numpy(H).astype(np.complex128)
    n = H.shape[0]
    if method == "eigh":
        return np.linalg.eigvalsh(H)
    if method != "bisection":
        raise ValueError("method must be 'eigh' or 'bisection'")
    m1 = 1
    while inertia_negative(H + m1 * np.eye(n)) > 0 or inertia_negative(m1 * np.eye(n) - H) > 0:
        m1 *= 2
    m2 = int(math.ceil(1.0 / eps)) + 1
    count_cache: dict[int, int] = {}

    def a(j: int) -> int:  # number of eigenvalues < j/m2
        if j not in count_cache:
            count_cache[j] = inertia_negative(H - (j / m2) * np.eye(n))
        return count_cache[j]

    lam = np.empty(n)
    for k in range(1, n + 1):
        lo, hi = -m1 * m2, m1 * m2  # a(lo) < k <= a(hi)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if a(mid) >= k:
                hi = mid
            else:
                lo = mid
        lam[k - 1] = hi / m2
    return lam


def ldl_negative_direction(H) -> np.ndarray:
    r"""A vector :math:`x` with :math:`x^*Hx<0` from :math:`PHP^T=LDL^*` (proof of Thm 3.16).

    Picks :math:`y` with :math:`y^*Dy<0` (a negative :math:`1\times1` block, or a real vector in
    a :math:`2\times2` block with a negative eigenvalue) and solves :math:`L^*Px = y`. Raises
    ``ValueError`` if :math:`H` is positive semi-definite.
    """
    H = to_numpy(H).astype(np.complex128)
    n = H.shape[0]
    lu, d, perm = _ldl(H)
    y = np.zeros(n, dtype=np.complex128)
    found = False
    for i, size in _block_structure(d):
        if size == 1 and d[i, i].real < 0:
            y[i] = 1.0
            found = True
            break
        if size == 2:
            blk = d[i : i + 2, i : i + 2]
            w, V = np.linalg.eigh(blk)
            if w[0] < 0:
                y[i : i + 2] = V[:, 0]
                found = True
                break
    if not found:
        raise ValueError("matrix is positive semi-definite: no negative direction exists")
    # H = lu d lu^*, with lu[perm] lower triangular. Solve lu^* x = y.
    L = lu[perm]
    # lu^* x = y  <=>  L^* (P x) = y with (P x) = x[perm]
    px = sla.solve_triangular(L.conj().T, y, lower=False)
    x = np.empty_like(px)
    x[perm] = px
    return x
