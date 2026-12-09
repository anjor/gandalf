"""3D Fourier spectral infrastructure for the KRMHD solver.

SpectralGrid3D (grid, wavenumbers, 2/3-rule mask), rfftn transforms,
spectral derivatives and Laplacians, dealiasing, and the Hermitian projection
of the self-paired kx=0/Nyquist rfft planes. Fourier arrays are stored as
[Nz, Ny, Nx//2+1] (rfft in x); z is parallel to B₀.
"""

import math
from functools import partial
from typing import Optional
import jax
import jax.numpy as jnp
from jax import Array
from pydantic import BaseModel, Field, ConfigDict, field_validator


def _dealias_keep_1d(N: int, rfft: bool = False) -> Array:
    """Boolean 2/3-rule keep-mask along one periodic axis of N points: |n| <= (N-1)//3.

    n is the integer mode number in FFT ordering: [0, ..., N//2] on the rfft axis
    (rfft=True, length N//2+1), [0, ..., N/2-1, -N/2, ..., -1] otherwise.

    Why 3|n| < N: a product of kept modes n1, n2 (|n1|, |n2| <= K) has
    |n1 + n2| <= 2K and aliases to n1 + n2 ∓ N, of magnitude >= N - 2K. That lands
    outside the kept band, where the mask removes it, iff 3K < N. The same
    condition makes the grid sum of a triple product of kept modes equal its
    integral, so the semi-discrete brackets conserve the ideal quadratic
    invariants exactly. |k| <= (2/3)·k_Nyquist gives the same set unless 3 | N,
    where it also keeps |n| = N/3, and two such modes alias onto -N/3 (Issue #171).

    K = (N-1)//3 is also the edge that normalises the hyper-dissipation in
    timestepping.py (idx_max, idy_max, idz_max).
    """
    n_keep = (N - 1) // 3
    if rfft:
        n = jnp.arange(N // 2 + 1)
    else:
        idx = jnp.arange(N)
        n = jnp.where(idx < N // 2, idx, idx - N)  # fftfreq ordering, integers
    return jnp.abs(n) <= n_keep


class SpectralGrid3D(BaseModel):
    """Immutable periodic grid Nx × Ny × Nz (all even) on Lx × Ly × Lz, z ∥ B₀.

    kx = rfftfreq [Nx//2+1] (non-negative), ky [Ny] and kz [Nz] in FFT ordering,
    all as 2π/L × mode number. dealias_mask [Nz, Ny, Nx//2+1] is True for kept
    modes. Build it with SpectralGrid3D.create.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    Nx: int = Field(gt=0, description="Number of grid points in x")
    Ny: int = Field(gt=0, description="Number of grid points in y")
    Nz: int = Field(gt=0, description="Number of grid points in z")
    Lx: float = Field(gt=0.0, description="Domain size in x")
    Ly: float = Field(gt=0.0, description="Domain size in y")
    Lz: float = Field(gt=0.0, description="Domain size in z")
    kx: Array = Field(description="Wavenumber array in x (non-negative)")
    ky: Array = Field(description="Wavenumber array in y (includes negative)")
    kz: Array = Field(description="Wavenumber array in z (includes negative)")
    dealias_mask: Array = Field(description="Boolean mask for 2/3 rule dealiasing")

    @field_validator("Nx", "Ny", "Nz")
    @classmethod
    def validate_even_dimensions(cls, v: int) -> int:
        """Ensure grid dimensions are even for proper FFT symmetry."""
        if v % 2 != 0:
            raise ValueError(f"Grid dimension must be even, got {v}")
        return v

    @classmethod
    def create(
        cls,
        Nx: int,
        Ny: int,
        Nz: int,
        Lx: float = 2 * jnp.pi,
        Ly: float = 2 * jnp.pi,
        Lz: float = 2 * jnp.pi,
    ) -> "SpectralGrid3D":
        """Build a grid with its wavenumbers and 2/3-rule mask.

        The mask keeps |n| <= (N-1)//3 in each of x, y and z (see _dealias_keep_1d).
        z is masked too because the nonlinear products are formed on the 3D grid.

        Raises:
            ValueError: if a dimension is not a positive even integer or a length is <= 0.
        """
        if Nx <= 0 or Ny <= 0 or Nz <= 0:
            raise ValueError(
                f"Grid dimensions must be positive, got Nx={Nx}, Ny={Ny}, Nz={Nz}"
            )
        if Nx % 2 != 0 or Ny % 2 != 0 or Nz % 2 != 0:
            raise ValueError(
                f"Grid dimensions must be even, got Nx={Nx}, Ny={Ny}, Nz={Nz}"
            )
        if Lx <= 0 or Ly <= 0 or Lz <= 0:
            raise ValueError(
                f"Domain sizes must be positive, got Lx={Lx}, Ly={Ly}, Lz={Lz}"
            )

        kx = jnp.fft.rfftfreq(Nx, d=Lx / (2 * jnp.pi * Nx))
        ky = jnp.fft.fftfreq(Ny, d=Ly / (2 * jnp.pi * Ny))
        kz = jnp.fft.fftfreq(Nz, d=Lz / (2 * jnp.pi * Nz))

        keep_x = _dealias_keep_1d(Nx, rfft=True)
        keep_y = _dealias_keep_1d(Ny)
        keep_z = _dealias_keep_1d(Nz)
        dealias_mask = (
            keep_z[:, jnp.newaxis, jnp.newaxis]
            & keep_y[jnp.newaxis, :, jnp.newaxis]
            & keep_x[jnp.newaxis, jnp.newaxis, :]
        )

        return cls(
            Nx=Nx,
            Ny=Ny,
            Nz=Nz,
            Lx=Lx,
            Ly=Ly,
            Lz=Lz,
            kx=kx,
            ky=ky,
            kz=kz,
            dealias_mask=dealias_mask,
        )


def _spectral_grid_3d_flatten(grid: SpectralGrid3D):
    """Pytree children: kx, ky, kz, dealias_mask. Static aux data: Nx, Ny, Nz, Lx, Ly, Lz."""
    children = (grid.kx, grid.ky, grid.kz, grid.dealias_mask)
    aux_data = (grid.Nx, grid.Ny, grid.Nz, grid.Lx, grid.Ly, grid.Lz)
    return children, aux_data


def _spectral_grid_3d_unflatten(aux_data, children):
    """Rebuild the grid from its pytree parts, bypassing create so arrays pass through as-is."""
    Nx, Ny, Nz, Lx, Ly, Lz = aux_data
    kx, ky, kz, dealias_mask = children
    return SpectralGrid3D(
        Nx=Nx,
        Ny=Ny,
        Nz=Nz,
        Lx=Lx,
        Ly=Ly,
        Lz=Lz,
        kx=kx,
        ky=ky,
        kz=kz,
        dealias_mask=dealias_mask,
    )


jax.tree_util.register_pytree_node(
    SpectralGrid3D,
    _spectral_grid_3d_flatten,
    _spectral_grid_3d_unflatten,
)


@jax.jit
def rfftn_forward(field_real: Array) -> Array:
    """Forward 3D rfftn of a real [Nz, Ny, Nx] field to [Nz, Ny, Nx//2+1]; unnormalised."""
    return jnp.fft.rfftn(field_real, axes=(0, 1, 2))


def rfftn_inverse(field_fourier: Array, Nz: int, Ny: int, Nx: int) -> Array:
    """Inverse of rfftn_forward to a real [Nz, Ny, Nx] field; irfftn applies 1/(Nx·Ny·Nz).

    Not jitted: the output shape arguments must be static.
    """
    return jnp.fft.irfftn(field_fourier, s=(Nz, Ny, Nx), axes=(0, 1, 2))


# On a GPU, XLA's batched inverse FFT returns wrong but finite values once its
# real output has 2³¹ entries or more (JAX 0.9.1 on a B200; Issue #219). The
# forward transform stays right, measured to 33 slices of 512³.
IRFFTN_MAX_ENTRIES = 2**31 - 1


def irfftn_batched(field_fourier: Array, Nz: int, Ny: int, Nx: int) -> Array:
    """Inverse rfft over the last three axes of [..., Nz, Ny, Nx//2+1], any leading batch.

    Past IRFFTN_MAX_ENTRIES real entries it transforms the batch in groups of at
    most half of it, written one after another into the output.
    """
    batch = field_fourier.shape[:-3]
    count = math.prod(batch)
    fits = max(1, IRFFTN_MAX_ENTRIES // (Nz * Ny * Nx))
    if count <= fits:
        return jnp.fft.irfftn(field_fourier, s=(Nz, Ny, Nx), axes=(-3, -2, -1))
    fields = field_fourier.reshape((count,) + field_fourier.shape[-3:])
    size = min(fits, -(-count // 2))
    real = jnp.zeros((count, Nz, Ny, Nx), jnp.finfo(field_fourier.dtype).dtype)
    for start in range(0, count, size):
        group = jnp.fft.irfftn(fields[start:start + size], s=(Nz, Ny, Nx), axes=(-3, -2, -1))
        real = real.at[start:start + size].set(group)
    return real.reshape(batch + (Nz, Ny, Nx))


@partial(jax.jit, static_argnames=['ndim'])
def _broadcast_wavenumber_x(k: Array, ndim: int) -> Array:
    """Shape kx for a [Ny, Nx//2+1] (ndim=2) or [Nz, Ny, Nx//2+1] (ndim=3) field."""
    if ndim == 2:
        return k[jnp.newaxis, :]  # [1, Nx//2+1]
    elif ndim == 3:
        return k[jnp.newaxis, jnp.newaxis, :]  # [1, 1, Nx//2+1]
    else:
        raise ValueError(f"Unsupported field dimensionality: {ndim}")


@partial(jax.jit, static_argnames=['ndim'])
def _broadcast_wavenumber_y(k: Array, ndim: int) -> Array:
    """Shape ky for a [Ny, Nx//2+1] (ndim=2) or [Nz, Ny, Nx//2+1] (ndim=3) field."""
    if ndim == 2:
        return k[:, jnp.newaxis]  # [Ny, 1]
    elif ndim == 3:
        return k[jnp.newaxis, :, jnp.newaxis]  # [1, Ny, 1]
    else:
        raise ValueError(f"Unsupported field dimensionality: {ndim}")


@jax.jit
def derivative_x(field_fourier: Array, kx: Array) -> Array:
    """∂f/∂x → i·kx·f̂ for a 2D or 3D Fourier field."""
    kx_nd = _broadcast_wavenumber_x(kx, field_fourier.ndim)
    return 1j * kx_nd * field_fourier


@jax.jit
def derivative_y(field_fourier: Array, ky: Array) -> Array:
    """∂f/∂y → i·ky·f̂ for a 2D or 3D Fourier field."""
    ky_nd = _broadcast_wavenumber_y(ky, field_fourier.ndim)
    return 1j * ky_nd * field_fourier


@jax.jit
def derivative_z(field_fourier: Array, kz: Array) -> Array:
    """∇∥f = ∂f/∂z → i·kz·f̂ for a 3D Fourier field.

    Raises:
        ValueError: if field_fourier is not 3D.
    """
    if field_fourier.ndim != 3:
        raise ValueError(f"Unsupported field dimensionality: {field_fourier.ndim}")
    kz_3d = kz[:, jnp.newaxis, jnp.newaxis]
    return 1j * kz_3d * field_fourier


@jax.jit
def laplacian(field_fourier: Array, kx: Array, ky: Array, kz: Optional[Array] = None) -> Array:
    """∇²f → -k²·f̂, with k² = kx² + ky² (+ kz² if kz is given and the field is 3D).

    With kz=None a 3D field gets ∇²⊥ on each z-plane, the form the
    perpendicular dynamics use; pass kz for the full 3D ∇².
    """
    ndim = field_fourier.ndim
    kx_nd = _broadcast_wavenumber_x(kx, ndim)
    ky_nd = _broadcast_wavenumber_y(ky, ndim)
    k_squared = kx_nd**2 + ky_nd**2

    if ndim == 3 and kz is not None:
        kz_nd = kz[:, jnp.newaxis, jnp.newaxis]
        k_squared = k_squared + kz_nd**2

    return -k_squared * field_fourier


@jax.jit
def dealias(field_fourier: Array, dealias_mask: Array) -> Array:
    """Zero the modes outside the 2/3-rule mask. Apply after every nonlinear product."""
    return field_fourier * dealias_mask


def _rfft_paired_planes(Nx: int) -> tuple[int, ...]:
    """rfft x-indices whose planes store both Hermitian partners: kx=0, and Nyquist for even Nx.

    For odd Nx the last rfft index is an ordinary kx > 0 mode and must not be touched.
    """
    return (0, Nx // 2) if Nx % 2 == 0 else (0,)


def rfft_weights(Nx: int) -> Array:
    """Weight [Nx//2+1] of each rfft kx plane in a sum over all modes: 1 at kx = 0 and Nyquist, 2 elsewhere."""
    n = jnp.arange(Nx // 2 + 1)
    return jnp.where((n == 0) | (n == Nx // 2), 1.0, 2.0)


def _rfft_partner(plane: Array) -> Array:
    """Value at (-kz, -ky) for every (kz, ky) of a [Nz, Ny, ...] plane: flip both axes, roll by one."""
    return jnp.roll(jnp.flip(plane, axis=(0, 1)), shift=1, axis=(0, 1))


def _check_rfft_shape(field: Array, Nx: int) -> None:
    """Raise if field is not in 3D rfftn storage [Nz, Ny, Nx//2+1, ...] for this Nx."""
    if field.ndim < 3 or field.shape[2] != Nx // 2 + 1:
        raise ValueError(
            f"Expected rfftn storage [Nz, Ny, Nx//2+1, ...] with Nx={Nx} "
            f"(axis 2 of length {Nx // 2 + 1}), got shape {field.shape}"
        )


@partial(jax.jit, static_argnames=("Nx",))
def enforce_hermitian(field: Array, Nx: int) -> Array:
    """Project the self-paired planes of an rfftn field onto their Hermitian part.

    On the kx=0 plane (and kx=Nyquist for even Nx) both partners (kx, ky, kz) and
    (kx, -ky, -kz) are stored, and a real field needs f(kx, -ky, -kz) =
    f*(kx, ky, kz). The violating anti-Hermitian "ghost" is dropped by irfftn, so
    the dynamics never see it, but the linear operators keep it in the Fourier
    state and every Fourier-space diagnostic counts it (Issues #156, #165). Taking
    the real part of each entry does NOT remove it.

    f → (f + conj(f_partner))/2 removes it exactly and leaves irfftn(f) unchanged.
    Self-partnered entries (ky, kz each 0 or Nyquist) become real; kx > 0 planes
    are untouched; the projection is idempotent. Works on [Nz, Ny, Nx//2+1] and
    with trailing axes (e.g. Hermite [..., M+1]).

    For independent equal-variance draws at the two partners the expected power
    per entry halves, E|f'|² = E|f|²/2. Callers that need the kx=0 modes to match
    the kx > 0 spectrum must rescale.
    """
    _check_rfft_shape(field, Nx)
    for ix in _rfft_paired_planes(Nx):
        plane = field[:, :, ix]
        field = field.at[:, :, ix].set(0.5 * (plane + jnp.conj(_rfft_partner(plane))))
    return field


@partial(jax.jit, static_argnames=("Nx", "relative_to"))
def anti_hermitian_fraction(field: Array, Nx: int, relative_to: str = "planes") -> Array:
    """Anti-Hermitian share of the stored power on the self-paired rfft planes.

    f_A = (f - conj(f_partner))/2 is what enforce_hermitian removes; it is
    orthogonal to the Hermitian part, so the share is in [0, 1]. Power is the
    unweighted Σ|f|² over rfft entries, trailing axes included. 0 when the
    denominator is 0.

    relative_to (static): "planes" divides by the power on the paired planes (the
    ghost's share there); "total" divides by the whole array's power (the share
    unweighted Fourier sums overcount; robust for round-off thresholds when the
    planes hold little power).
    """
    _check_rfft_shape(field, Nx)
    if relative_to not in ("planes", "total"):
        raise ValueError(f"relative_to must be 'planes' or 'total', got {relative_to!r}")
    anti_power = 0.0
    plane_power = 0.0
    for ix in _rfft_paired_planes(Nx):
        plane = field[:, :, ix]
        anti = 0.5 * (plane - jnp.conj(_rfft_partner(plane)))
        anti_power = anti_power + jnp.sum(jnp.abs(anti) ** 2)
        plane_power = plane_power + jnp.sum(jnp.abs(plane) ** 2)
    denom = plane_power if relative_to == "planes" else jnp.sum(jnp.abs(field) ** 2)
    return jnp.where(denom > 0, anti_power / jnp.where(denom > 0, denom, 1.0), 0.0)
