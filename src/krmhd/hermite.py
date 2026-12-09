"""Orthonormal Hermite functions for the v∥ expansion of the ion compressive distribution G±.

    g(v∥) = Σ_m g_m · ψ_m(v∥/v_th),   ψ_m(v) = N_m · H_m(v) · exp(-v²/2),
    N_m = 1/√(2^m · m! · √π),         ∫ ψ_m ψ_n dv = δ_mn

H_m are the physicist's Hermite polynomials, ∫ H_m H_n exp(-v²) dv =
√π · 2^m · m! · δ_mn (Thesis §2.2, Eq 2.1).

Normalization: v = v∥/v_th with v_th = √(2T_i/m_i), so the Maxwellian weight is
exp(-v∥²/v_th²) = exp(-v²) and each ψ_m carries half of it. The streaming
coefficients √((m+1)/2), √(m/2) in physics.g_rhs follow from
v·H_m = H_{m+1}/2 + m·H_{m-1}. The least-damped eigenvalue of the hierarchy
then converges to the root of Λ = 1 + ζZ(ζ).
"""

from functools import lru_cache, partial
from typing import Any, NamedTuple, Optional
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array


@jax.jit
def hermite_normalization(m: int) -> Array:
    """N_m = 1/√(2^m · m! · √π), computed through log-gamma for stability."""
    log_norm = -0.5 * (
        m * jnp.log(2.0) +
        jax.scipy.special.gammaln(m + 1) +
        0.5 * jnp.log(jnp.pi)
    )
    return jnp.exp(log_norm)


@partial(jax.jit, static_argnames=['m'])
def hermite_polynomial(m: int, v: Array) -> Array:
    """Physicist's H_m(v) by H_0 = 1, H_1 = 2v, H_{m+1} = 2v·H_m - 2m·H_{m-1}.

    Raises:
        ValueError: if m < 0.
    """
    if m < 0:
        raise ValueError(f"Hermite order must be non-negative, got m={m}")

    if m == 0:
        return jnp.ones_like(v)
    if m == 1:
        return 2.0 * v

    def recurrence_step(n, carry):
        H_prev, H_curr = carry
        H_next = 2.0 * v * H_curr - 2.0 * n * H_prev
        return (H_curr, H_next)

    H_0 = jnp.ones_like(v)
    H_1 = 2.0 * v

    _, H_m = jax.lax.fori_loop(1, m, recurrence_step, (H_0, H_1))

    return H_m


@partial(jax.jit, static_argnames=['m'])
def hermite_basis_function(m: int, v: Array, v_th: float = 1.0) -> Array:
    """ψ_m(v) = N_m · H_m(v/v_th) · exp(-v²/(2v_th²)) / √v_th, orthonormal in v.

    v_th is the ion thermal speed √(2T_i/m_i).
    """
    v_normalized = v / v_th

    gaussian = jnp.exp(-0.5 * v_normalized**2)

    H_m = hermite_polynomial(m, v_normalized)

    norm = hermite_normalization(m) / jnp.sqrt(v_th)

    return norm * H_m * gaussian


@partial(jax.jit, static_argnames=['M'])
def closure_zero(g: Array, M: int) -> Array:
    """Truncation closure g_(M+1) = 0, shape [Nz, Ny, Nx//2+1] (Thesis §2.4).

    The default closure of physics.g_rhs. Valid when collisions damp g_M to
    negligible levels; check with check_hermite_convergence.
    """
    return jnp.zeros_like(g[:, :, :, 0])


@partial(jax.jit, static_argnames=['M'])
def closure_symmetric(g: Array, M: int) -> Array:
    """Symmetric closure g_(M+1) = g_(M-1), shape [Nz, Ny, Nx//2+1] (Thesis §2.4).

    With ν > 0 and large enough M the result should not depend on the closure
    (check with check_hermite_convergence).

    Raises:
        ValueError: if M < 2.
    """
    if M < 2:
        raise ValueError(
            f"Symmetric closure requires M ≥ 2 (need gₘ₋₁ for gₘ₊₁ = gₘ₋₁), got M={M}"
        )

    return g[:, :, :, M - 1]


def check_hermite_convergence(
    g: Array,
    threshold: float = 1e-3,
    account_for_rfft: bool = True
) -> dict[str, Any]:
    """Truncation check: is E_M / E_total < threshold for g [Nz, Ny, Nx//2+1, M+1]?

    E_m = Σ_k |g_m(k)|², with kx > 0 counted twice for the rfft conjugate pairs
    when account_for_rfft. E_total = Σ_m E_m is the unweighted moment sum, a
    truncation metric only. It is NOT the conserved free energy when Λ ≠ ∞ or
    under the symmetric closure (see diagnostics.hermite_free_energy, which
    weights m=0 by w₀ = 1 - 1/Λ and, for closure="symmetric", m=M by
    p_M = √M/(√M + √(M+1))). If not converged, raise M or ν (Thesis §2.4).

    Returns a dict with is_converged, energy_fraction (E_M/E_total),
    max_moment_index (M), energy_highest_moment, energy_total and a
    human-readable recommendation.

    Raises:
        ValueError: if M < 1.
    """
    M = g.shape[3] - 1

    if M < 1:
        raise ValueError(f"Need at least 2 moments (M ≥ 1) for convergence check, got M={M}")

    if account_for_rfft:
        g_squared = jnp.abs(g) ** 2
        energy_kx0 = jnp.sum(g_squared[:, :, 0, :], axis=(0, 1))
        energy_kx_pos = jnp.sum(g_squared[:, :, 1:, :], axis=(0, 1, 2))
        energy_per_moment = energy_kx0 + 2.0 * energy_kx_pos
    else:
        energy_per_moment = jnp.sum(jnp.abs(g)**2, axis=(0, 1, 2))

    energy_total = jnp.sum(energy_per_moment)
    energy_highest = energy_per_moment[M]

    if energy_total == 0:
        return {
            'is_converged': True,
            'energy_fraction': 0.0,
            'max_moment_index': M,
            'energy_highest_moment': 0.0,
            'energy_total': 0.0,
            'recommendation': 'All moments are zero - trivially converged.'
        }

    energy_fraction = energy_highest / energy_total

    is_converged = energy_fraction < threshold

    if is_converged:
        recommendation = (
            f"✓ Converged: Energy in g_{M} is {100*energy_fraction:.2f}% of total "
            f"(< {100*threshold:.2f}% threshold). Truncation at M={M} is valid."
        )
    else:
        suggested_M = int(M * 1.2)
        recommendation = (
            f"✗ Not converged: Energy in g_{M} is {100*energy_fraction:.2f}% of total "
            f"(≥ {100*threshold:.2f}% threshold). "
            f"Recommendations: (1) Increase M to ~{suggested_M}, or "
            f"(2) Increase collision frequency ν to damp high moments."
        )

    return {
        'is_converged': bool(is_converged),
        'energy_fraction': float(energy_fraction),
        'max_moment_index': int(M),
        'energy_highest_moment': float(energy_highest),
        'energy_total': float(energy_total),
        'recommendation': recommendation
    }


HERMITE_CLOSURES: tuple[str, ...] = ("zero", "symmetric")

# In place (Issue #186), the lawson_rk4 slice step, physics.g_rhs and imex_solve
# work on a slice, eight moments or a k_z plane at a time, so their temporaries
# do not grow with M. It is slower on a GPU, so:
# - None: on a device that reports its memory, in place when
#   ALL_AT_ONCE_G_BUFFERS g-sized buffers exceed its limit; otherwise above
#   CPU_IN_PLACE_ENTRIES entries.
# - An int: in place above that many entries on any device.
# jit reads it at trace time: set it before the first step or call jax.clear_caches().
HERMITE_IN_PLACE_ENTRIES: Optional[int] = None

# The all-at-once imex_rk222 and lawson_rk4 steps peak at 11.1 g-sized buffers
# (A100, 128³, M = 128, complex128, via gandalf_step); 14 leaves a fifth of the
# memory for cuFFT workspace and fragmentation.
ALL_AT_ONCE_G_BUFFERS = 14
CPU_IN_PLACE_ENTRIES = 2**26  # 1 GiB in complex128


def vary_like(y: Any, x: Any) -> Any:
    """y typed as varying over the same shard_map mesh axes as x, as a loop carry
    initialized from constants must be when the loop's outputs depend on x.

    The identity outside shard_map, and on JAX versions without these types.
    """
    typeof = getattr(jax, "typeof", None)
    vma = tuple(getattr(typeof(x), "vma", ())) if typeof else ()
    return jax.lax.pvary(y, vma) if vma else y


def scratch_like(x: Array, dtype: Any = None) -> Array:
    """A buffer shaped like x, of dtype (x's by default), for a loop to overwrite whole.

    Zeros broadcast from 0·x[0], not from a constant. XLA merges equal constant
    zero buffers into one, copies it for each loop that writes it and may make
    those copies early: four in-place g_rhs calls in one step held four zero
    copies of g at once. 0·x reads x whole, which cost 0.6% of a step.
    """
    return jnp.broadcast_to(0 * x.reshape(-1)[0], x.shape).astype(dtype or x.dtype)


def advance_in_place(g: Any, buffers: int = ALL_AT_ONCE_G_BUFFERS, extra_bytes: int = 0) -> bool:
    """Whether g (an array, tracer or jax.ShapeDtypeStruct) is advanced in place.

    Decided at trace time on the default device; see HERMITE_IN_PLACE_ENTRIES.
    On a mesh, g is one device's share. For a device that reports its memory,
    the all-at-once step holds buffers g-sized buffers plus extra_bytes.
    """
    size = int(np.prod(g.shape))
    if HERMITE_IN_PLACE_ENTRIES is not None:
        return size > HERMITE_IN_PLACE_ENTRIES
    device = jax.local_devices()[0]
    stats = None if device.platform == "cpu" else device.memory_stats()
    if not stats or "bytes_limit" not in stats:
        return size > CPU_IN_PLACE_ENTRIES
    return buffers * size * jnp.dtype(g.dtype).itemsize + extra_bytes > stats["bytes_limit"]


def validate_closure(closure: str, M: int) -> None:
    """Raise ValueError unless `closure` is a supported closure valid for this M."""
    if closure not in HERMITE_CLOSURES:
        raise ValueError(
            f"closure must be one of {HERMITE_CLOSURES} (got {closure!r})"
        )
    if closure == "symmetric" and M < 2:
        raise ValueError(
            f"closure='symmetric' requires M >= 2 (g_(M+1) = g_(M-1)), got M={M}"
        )


@lru_cache(maxsize=None)
def compute_streaming_matrix(M: int, Lambda: float = 1.0, closure: str = "zero"):
    """(M+1)×(M+1) streaming matrix T of dg/dt = ... - i·√β_i·k_z·T·g, a float64 numpy array.

    From the Hermite recurrence (Thesis Eq. 2.7-2.9), T has a zero diagonal and

        T[m, m+1] = √((m+1)/2)        for m ≥ 0
        T[m, m-1] = √(m/2)            for m ≥ 2
        T[1, 0]   = (1 - 1/Λ)/√2      (kinetic correction)

    so T is symmetric only for Λ = ∞ and the zero closure. The closure for the
    unretained g_(M+1) sets the last row:

        "zero":      g_(M+1) = 0        → T[M, M-1] = √(M/2)
        "symmetric": g_(M+1) = g_(M-1)  → T[M, M-1] = √(M/2) + √((M+1)/2)

    The symmetric closure breaks the symmetry of the last row, so the conserved
    free energy weights g_M by p_M ≈ 1/2 (free_energy_weights,
    diagnostics.hermite_free_energy).

    Raises:
        ValueError: from validate_closure.
    """
    import numpy as np

    validate_closure(closure, M)

    size = M + 1
    T = np.zeros((size, size), dtype=np.float64)

    if M >= 1:
        T[0, 1] = np.sqrt(1.0 / 2.0)
        T[1, 0] = (1.0 - 1.0 / Lambda) / np.sqrt(2.0)

    if M >= 2:
        T[1, 2] = np.sqrt(2.0 / 2.0)

    for m in range(2, M + 1):
        if m + 1 <= M:
            T[m, m + 1] = np.sqrt((m + 1) / 2.0)
        T[m, m - 1] = np.sqrt(m / 2.0)

    if closure == "symmetric":
        T[M, M - 1] += np.sqrt((M + 1) / 2.0)

    return T


def free_energy_weights(M: int, Lambda: float, closure: str = "zero") -> np.ndarray:
    """Weights p_m of the Hermite free energy W = Σ_m p_m Σ_k |g_m,k|², a float64 (M+1,) array.

    W = gᵀ·diag(p)·g is conserved by collisionless streaming dg/dt = -i√β_i k_z T g
    iff diag(p)·T is symmetric (detailed balance p_m T[m,n] = p_n T[n,m]), T from
    compute_streaming_matrix. Λ is the thesis's -1/α. With p_1 = 1:

        p_0 = 1 - 1/Λ                               (T[1,0] kinetic correction)
        p_m = 1                  for 1 ≤ m < M
        p_M = 1                                     closure = "zero"
        p_M = √M / (√M + √(M+1))                    closure = "symmetric"

    The symmetric p_M follows from p_(M-1) T[M-1,M] = p_M T[M,M-1]; it is near 1/2
    (0.4495 at M = 2, 0.4881 at M = 10). The same weights make the {Ψ, ·}
    field-line part of ∇∥ conserve W, because the closure enters that term through
    the same combination of g_(M+1) and g_(M-1).

    Raises:
        ValueError: from validate_closure (unknown closure, or "symmetric" with M < 2).
    """
    validate_closure(closure, M)

    weights = np.ones(M + 1, dtype=np.float64)
    weights[0] = 1.0 - 1.0 / Lambda
    if closure == "symmetric":
        weights[M] = np.sqrt(M) / (np.sqrt(M) + np.sqrt(M + 1))
    return weights


# Largest cond(P) compute_streaming_eigensystem accepts (Issue #192). A Lawson step
# on P loses about cond(P)·eps (measured against scipy expm: 6.5e-8·cond(P) in
# float32, 1.3e-16·cond(P) in float64), so 1e3 caps the float32 loss near 1e-4.
# For M ≤ 256, cond(P) ≤ 15 at Λ ≥ 1.01, Λ < 0 and Λ = 1 with even M; it is
# 4e14 or more at Λ = 1 with odd M.
_MAX_EIGENVECTOR_COND = 1e3


def compute_streaming_eigensystem(
    M: int, Lambda: float = 1.0, closure: str = "zero"
) -> tuple[Array, Array, Array, Array]:
    """(T, λ, P, P⁻¹) with T = P·diag(λ)·P⁻¹, for the Lawson schemes.

    The JAX arrays are in the default float precision of the call (float32, or
    float64 under jax_enable_x64); the cache is keyed on it (Issue #194).

    Raises:
        ValueError: If T has complex eigenvalues (as for some 0 < Λ < 1; Λ < 0
            gives real ones), or if cond(P) > _MAX_EIGENVECTOR_COND, as at Λ = 1
            with odd M, where T is defective (Issue #192).
    """
    return _streaming_eigensystem(M, Lambda, closure, jnp.result_type(float))


@lru_cache(maxsize=None)
def _streaming_eigensystem(
    M: int, Lambda: float, closure: str, default_float: Any
) -> tuple[Array, Array, Array, Array]:
    """compute_streaming_eigensystem, cached per default float dtype."""
    T = compute_streaming_matrix(M, Lambda, closure)

    if np.allclose(T, T.T, atol=1e-14):
        eigenvalues, P = np.linalg.eigh(T)
        P_inv = P.T
    else:
        eigenvalues, P = np.linalg.eig(T)
        if np.any(np.abs(np.imag(eigenvalues)) > 1e-6):
            raise ValueError(
                f"Streaming matrix has complex eigenvalues for Lambda={Lambda}. "
                f"The integrating factor requires real eigenvalues for unitarity. "
                f"RMHD ordering requires Lambda >= 1. Max |Im(eigenvalue)| = "
                f"{np.max(np.abs(np.imag(eigenvalues))):.2e}"
            )
        cond = np.linalg.cond(P)
        if cond > _MAX_EIGENVECTOR_COND:
            raise ValueError(
                f"The eigenvector matrix P of the streaming matrix T is ill-conditioned "
                f"at Lambda={Lambda}, M={M}: cond(P) = {cond:.1e} > "
                f"{_MAX_EIGENVECTOR_COND:.0e}. At Lambda = 1 with odd M, T is defective: "
                f"0 is a double eigenvalue with one eigenvector (Issue #192). The Lawson "
                f"schemes ('lawson_rk4', 'lawson_rk4_multirate') step in the eigenbasis "
                f"of T, so their step would be wrong. Use scheme='imex_rk222' or "
                f"'imex_ars343', or Lambda != 1."
            )
        P_inv = np.linalg.inv(P)

    return jnp.array(T), jnp.array(eigenvalues), jnp.array(P), jnp.array(P_inv)


@lru_cache(maxsize=32)
def _damping_diag(M: int, hyper_n: int) -> "np.ndarray":
    """Hyper-collision rates normalized to 1 at m = M, a read-only float64 (M+1,) array.

    Entry m is -(m/M)^hyper_n for m ≥ 2 and 0 for m = 0, 1 (particle number and
    momentum conserved).
    """
    m = np.arange(M + 1, dtype=np.float64)
    if M >= 2:
        rates = -((m / M) ** hyper_n)
    else:
        rates = np.zeros_like(m)
    rates[:2] = 0.0
    # lru_cache hands every caller this array, so an edit would corrupt the cache.
    rates.setflags(write=False)
    return rates


def _streaming_diagonals(
    M: int, Lambda: float, closure: str, dtype: Any
) -> tuple[Array, Array]:
    """Off-diagonals of T as device arrays (upper, lower), each of length M.

    upper[m] = T[m, m+1] and lower[m] = T[m+1, m]. Lambda may be traced: it
    enters only lower[0] = (1 - 1/Λ)/√2, and the rest comes from
    compute_streaming_matrix at trace time.
    """
    T = compute_streaming_matrix(M, 1.0, closure)  # Λ = 1 gives T[1, 0] = 0
    upper = jnp.asarray(np.diag(T, 1), dtype)
    lower = jnp.asarray(np.diag(T, -1), dtype)
    if M >= 1:
        lower = lower.at[0].set(jnp.asarray((1.0 - 1.0 / Lambda) / np.sqrt(2.0), dtype))
    return upper, lower


def apply_implicit_operator(
    g: Array,
    kz: Array,
    beta_i: float,
    nu: float,
    Lambda: float,
    M: int,
    hyper_n: int,
    closure: str = "zero",
) -> Array:
    """L·g for the IMEX implicit operator L = -i·√β_i·k_z·T + ν·D, D = diag(_damping_diag).

    A three-point stencil in m on moment-major g, (M+1, Nz, Ny, Nx//2+1). M,
    hyper_n and closure must be static under jit; the rest may be traced.
    """
    upper, lower = _streaming_diagonals(M, Lambda, closure, kz.dtype)
    per_moment = (slice(None), None, None, None)
    pad = [(0, 0)] * 3
    T_g = jnp.pad(lower[per_moment] * g[:-1], [(1, 0)] + pad) + jnp.pad(
        upper[per_moment] * g[1:], [(0, 1)] + pad
    )
    damping = nu * jnp.asarray(_damping_diag(M, hyper_n), kz.dtype)[per_moment]
    streaming = -1j * jnp.sqrt(beta_i) * kz[:, None, None]
    return streaming * T_g + damping * g


class ImexFactor(NamedTuple):
    """Factors of A = I - γ·dt·L for every k_z, from imex_factor; each field is (M+1, Nz).

    A is tridiagonal in m with A[m, m] = 1 - γ·dt·ν·D_m ≥ 1 and
    A[m, m±1] = i·a·T[m, m±1], a = γ·dt·√β_i·k_z. imex_solve eliminates from
    m = M down and substitutes from m = 0 up:

        b'_M = b_M,   b'_m = b_m + eliminate[m]·b'_(m+1)          (m < M)
        x_0 = inv_pivot[0]·b'_0,   x_m = inv_pivot[m]·(b'_m + substitute[m]·x_(m-1))

    with complex eliminate[m] = -A[m, m+1]/q_(m+1) (0 at m = M) and
    substitute[m] = -A[m, m-1] (0 at m = 0), real inv_pivot = 1/q, and pivots
    q_M = A[M, M], q_m = A[m, m] + a²·T[m, m+1]·T[m+1, m]/q_(m+1).
    """

    eliminate: Array
    substitute: Array
    inv_pivot: Array


def imex_factor(
    kz: Array,
    dt: Array | float,
    gamma: float,
    beta_i: float,
    nu: float,
    Lambda: float,
    M: int,
    hyper_n: int,
    closure: str = "zero",
) -> ImexFactor:
    """Factor A = I - γ·dt·L, L = -i·√β_i·k_z·T + ν·D, for each k_z (Issues #137, #187).

    A is tridiagonal in m for both closures and every Λ, so the factorization
    costs O(M) per k_z and runs on the device. M, hyper_n and closure must be
    static under jit; kz, dt, beta_i, nu and Lambda may be traced, so dt can
    change every step. gamma is the implicit tableau's diagonal coefficient.

    Pivots. The elimination runs from m = M to m = 0 without row exchanges. Every
    q_m is real, because a²·T[m, m+1]·T[m+1, m] is. For m ≥ 1 that product is
    positive, so q_m ≥ A[m, m] ≥ 1 for every Λ. Λ enters only
    q_0 = 1 + a²·(1 - 1/Λ)/(2·q_1), which is ≥ 1 for Λ ≥ 1 and Λ < 0. For
    0 < Λ < 1 it can approach zero, but det A = q_0·q_1·…·q_M, so q_0 vanishes
    only where A is singular, i.e. where 1/(γ·dt) is an eigenvalue of L. That
    range of Λ has a growing mode, so this can happen, and any solver fails
    there. A top-down sweep would instead have the pivot 1 - a²·(1/Λ - 1)/2 at
    m = 1, which vanishes at a finite a even where A is nonsingular.

    Precision. The factors and the solve run in the dtype of kz: complex64 by
    default, complex128 under JAX's x64 mode (no separate switch for the solve).
    In complex64 at M = 128 the relative forward error of imex_solve is below
    2e-7 for √β_i·k_z·dt ≤ 1 and below 7e-7 up to √β_i·k_z·dt = 30, for both
    closures and Λ ∈ {1, ±√5, 0.5}.
    """
    upper, lower = _streaming_diagonals(M, Lambda, closure, kz.dtype)
    dt_gamma = dt * gamma
    diagonal = 1.0 - (dt_gamma * nu) * jnp.asarray(_damping_diag(M, hyper_n), kz.dtype)
    a = (dt_gamma * jnp.sqrt(beta_i)) * kz
    a2_coupling = (a * a)[None, :] * (upper * lower)[:, None]  # (M, Nz)

    def pivot(q_next: Array, row: tuple[Array, Array]) -> tuple[Array, Array]:
        a_mm, a2_coupling_m = row
        q = a_mm + a2_coupling_m / q_next
        return q, q

    q_M = vary_like(jnp.broadcast_to(diagonal[M], a.shape), a)
    _, q_below = jax.lax.scan(pivot, q_M, (diagonal[:M], a2_coupling), reverse=True)
    q = jnp.concatenate([q_below, q_M[None]])  # (M+1, Nz)

    zero = jnp.zeros_like(a)[None]
    eliminate = -1j * jnp.concatenate([a * upper[:, None] / q[1:], zero])
    substitute = -1j * jnp.concatenate([zero, a * lower[:, None]])
    return ImexFactor(eliminate, substitute, 1.0 / q)


def imex_solve(factor: ImexFactor, rhs: Array, difference: bool = False) -> Array | tuple[Array, Array]:
    """Solve (I - γ·dt·L)·x = rhs at every Fourier point, with factors from imex_factor.

    rhs is moment-major, (M+1, Nz, Ny, Nx//2+1); x has its shape and the dtype
    rhs promotes to with the factors. When advance_in_place(rhs) (Issue #186),
    the solve runs one k_z plane at a time and overwrites rhs.

    difference: return (x, x - rhs), x - rhs being γ·dt·L·x. In place, x - rhs
    overwrites rhs and x takes a new buffer, so the pair holds two copies of g,
    not the three of x, rhs and their difference.
    """
    if advance_in_place(rhs):

        def plane(iz: Array, b: Array) -> Array:
            f = ImexFactor(*(jax.lax.dynamic_slice_in_dim(a, iz, 1, axis=1) for a in factor))
            x = _imex_solve_all(f, jax.lax.dynamic_slice_in_dim(b, iz, 1, axis=1))
            return jax.lax.dynamic_update_slice_in_dim(b, x, iz, axis=1)

        def plane_and_difference(iz: Array, c: tuple[Array, Array]) -> tuple[Array, Array]:
            x, b = c
            f = ImexFactor(*(jax.lax.dynamic_slice_in_dim(a, iz, 1, axis=1) for a in factor))
            b_iz = jax.lax.dynamic_slice_in_dim(b, iz, 1, axis=1)
            x_iz = _imex_solve_all(f, b_iz)
            return (jax.lax.dynamic_update_slice_in_dim(x, x_iz, iz, axis=1),
                    jax.lax.dynamic_update_slice_in_dim(b, x_iz - b_iz, iz, axis=1))

        rhs = rhs.astype(jnp.result_type(rhs, *factor))  # as the all-at-once solve
        if difference:
            return jax.lax.fori_loop(0, rhs.shape[1], plane_and_difference, (scratch_like(rhs), rhs))
        return jax.lax.fori_loop(0, rhs.shape[1], plane, rhs)
    x = _imex_solve_all(factor, rhs)
    return (x, x - rhs) if difference else x


def _imex_solve_all(factor: ImexFactor, x: Array) -> Array:
    """imex_solve on all of x at once; the factor fields (M+1, Nz) match x's Nz."""
    M = x.shape[0] - 1

    def row(a: Array, m: Array) -> Array:
        return jax.lax.dynamic_index_in_dim(a, m, 0, keepdims=False)

    def eliminate(i: Array, x: Array) -> Array:
        m = M - 1 - i
        x_m = row(x, m) + row(factor.eliminate, m)[:, None, None] * row(x, m + 1)
        return jax.lax.dynamic_update_index_in_dim(x, x_m, m, 0)

    def substitute(m: Array, x: Array) -> Array:
        x_m = row(factor.inv_pivot, m)[:, None, None] * (
            row(x, m) + row(factor.substitute, m)[:, None, None] * row(x, m - 1)
        )
        return jax.lax.dynamic_update_index_in_dim(x, x_m, m, 0)

    x = jax.lax.fori_loop(0, M, eliminate, x)
    x = x.at[0].multiply(factor.inv_pivot[0][:, None, None])
    return jax.lax.fori_loop(1, M + 1, substitute, x)
