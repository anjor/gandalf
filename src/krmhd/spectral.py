"""
Core spectral infrastructure for KRMHD solver.

This module provides 2D and 3D spectral operations using FFT methods:
- SpectralGrid2D: Pydantic model defining 2D grid parameters and wavenumbers
- SpectralGrid3D: Pydantic model defining 3D grid parameters and wavenumbers
- SpectralField2D/3D: Manages real-space and Fourier-space representations
- FFT operations using rfft2/rfftn for real-to-complex transforms
- Spectral derivatives (∂x, ∂y, ∂z) computed as multiplication in Fourier space
- Laplacian operators (∇², ∇²⊥) for 2D and 3D fields
- Poisson solvers for ∇²φ = ω and ∇²⊥φ = ω
- Dealiasing using the 2/3 rule to prevent aliasing errors
- Hermitian projection of the self-paired kx=0/Nyquist rfft planes

All performance-critical functions are JIT-compiled with JAX.
"""

import math
from functools import partial
from typing import Optional
import jax
import jax.numpy as jnp
from jax import Array
from pydantic import BaseModel, Field, ConfigDict, PrivateAttr, field_validator


def _dealias_keep_1d(N: int, rfft: bool = False) -> Array:
    """
    Boolean 2/3-rule keep-mask along one periodic axis of N points.

    Keeps the integer mode numbers n with |n| <= (N-1)//3, i.e. 3|n| < N.
    The mode numbers follow FFT ordering: n = [0, 1, ..., N//2] on the
    rfft (last) axis and n = [0, 1, ..., N/2-1, -N/2, ..., -1] otherwise,
    matching the kx, ky, kz arrays of the grids below.

    Why 3|n| < N: a quadratic product of kept modes n1, n2 (|n1|, |n2| <= K)
    has |n1 + n2| <= 2K. On the grid it can alias to n1 + n2 ∓ N, whose
    magnitude is at least N - 2K. The aliased content lands outside the kept
    band, and the mask removes it, iff N - 2K > K, i.e. 3K < N. The same
    condition makes the grid sum of a triple product of kept modes equal
    its continuous integral, so the semi-discrete pseudo-spectral brackets
    conserve the ideal quadratic invariants exactly. The comparison
    |k| <= (2/3)·k_Nyquist gives the same set unless 3 divides N, in which
    case it also keeps |n| = N/3, and two such modes alias onto -N/3
    (Issue #171).

    K = (N-1)//3 is the same edge that normalises the hyper-dissipation in
    timestepping.py (idx_max, idy_max, idz_max).

    Args:
        N: Number of grid points along the axis
        rfft: True for the rfft (non-negative, length N//2+1) axis

    Returns:
        Boolean array of shape [N//2+1] if rfft else [N]
    """
    n_keep = (N - 1) // 3
    if rfft:
        n = jnp.arange(N // 2 + 1)
    else:
        idx = jnp.arange(N)
        n = jnp.where(idx < N // 2, idx, idx - N)  # fftfreq ordering, integers
    return jnp.abs(n) <= n_keep


class SpectralGrid2D(BaseModel):
    """
    Immutable 2D spectral grid specification with wavenumber arrays.

    Defines a rectangular grid in real space (Nx × Ny) with periodic boundary
    conditions. Wavenumber arrays are pre-computed for spectral derivatives,
    and a dealiasing mask implements the 2/3 rule for nonlinear operations.

    Attributes:
        Nx: Number of grid points in x direction (must be > 0)
        Ny: Number of grid points in y direction (must be > 0)
        Lx: Physical domain size in x direction (must be > 0)
        Ly: Physical domain size in y direction (must be > 0)
        kx: Wavenumber array in x (shape: [Nx//2+1], non-negative for rfft2)
        ky: Wavenumber array in y (shape: [Ny], includes negative frequencies)
        dealias_mask: Boolean mask for 2/3 rule dealiasing (shape: [Ny, Nx//2+1])

    Example:
        >>> grid = SpectralGrid2D.create(Nx=256, Ny=256, Lx=1.0, Ly=1.0)
        >>> grid.Nx
        256
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    Nx: int = Field(gt=0, description="Number of grid points in x")
    Ny: int = Field(gt=0, description="Number of grid points in y")
    Lx: float = Field(gt=0.0, description="Domain size in x")
    Ly: float = Field(gt=0.0, description="Domain size in y")
    kx: Array = Field(description="Wavenumber array in x (non-negative)")
    ky: Array = Field(description="Wavenumber array in y (includes negative)")
    dealias_mask: Array = Field(description="Boolean mask for 2/3 rule dealiasing")

    @field_validator("Nx", "Ny")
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
        Lx: float = 2 * jnp.pi,
        Ly: float = 2 * jnp.pi,
    ) -> "SpectralGrid2D":
        """
        Factory method to create a SpectralGrid2D with computed wavenumbers.

        Wavenumber arrays follow the rfft2 convention:
        - kx: [0, 1, 2, ..., Nx//2] (non-negative only, exploits reality)
        - ky: [0, 1, ..., Ny//2-1, -Ny//2, ..., -1] (standard FFT ordering)

        The 2/3 dealiasing mask keeps the modes with integer mode numbers
        |nx| <= (Nx-1)//3 and |ny| <= (Ny-1)//3 (3|n| < N in each direction),
        which makes quadratic nonlinear terms alias-free. For N not divisible
        by 3 this is the same set as |k| <= (2/3)·k_Nyquist; for N divisible
        by 3 the edge |n| = N/3 is excluded (Issue #171).

        Args:
            Nx: Number of grid points in x (must be even and > 0)
            Ny: Number of grid points in y (must be even and > 0)
            Lx: Physical domain size in x (default: 2π)
            Ly: Physical domain size in y (default: 2π)

        Returns:
            SpectralGrid2D instance with pre-computed wavenumbers and mask

        Raises:
            ValueError: If Nx or Ny are not positive even integers, or if Lx, Ly ≤ 0
        """
        # Early validation before JAX operations
        if Nx <= 0 or Ny <= 0:
            raise ValueError(f"Grid dimensions must be positive, got Nx={Nx}, Ny={Ny}")
        if Nx % 2 != 0 or Ny % 2 != 0:
            raise ValueError(f"Grid dimensions must be even, got Nx={Nx}, Ny={Ny}")
        if Lx <= 0 or Ly <= 0:
            raise ValueError(f"Domain sizes must be positive, got Lx={Lx}, Ly={Ly}")

        # Wavenumber arrays (frequency space)
        kx = jnp.fft.rfftfreq(Nx, d=Lx / (2 * jnp.pi * Nx))
        ky = jnp.fft.fftfreq(Ny, d=Ly / (2 * jnp.pi * Ny))

        # 2/3 rule dealiasing on integer mode numbers: keep |n| <= (N-1)//3
        # per direction (see _dealias_keep_1d). Built from integers rather
        # than a float comparison against (2/3)·k_Nyquist, which keeps the
        # aliasing edge |n| = N/3 when 3 divides N.
        # Mask: True where mode should be kept, False where it should be zeroed.
        # Shape matches rfft2 output [Ny, Nx//2+1].
        keep_x = _dealias_keep_1d(Nx, rfft=True)  # [Nx//2+1]
        keep_y = _dealias_keep_1d(Ny)  # [Ny]
        dealias_mask = keep_y[:, jnp.newaxis] & keep_x[jnp.newaxis, :]

        return cls(
            Nx=Nx,
            Ny=Ny,
            Lx=Lx,
            Ly=Ly,
            kx=kx,
            ky=ky,
            dealias_mask=dealias_mask,
        )


# Register SpectralGrid2D as JAX pytree
def _spectral_grid_2d_flatten(grid: SpectralGrid2D):
    """
    Flatten SpectralGrid2D into arrays (children) and static data (aux_data).

    Arrays (children): kx, ky, dealias_mask
    Static data (aux_data): Nx, Ny, Lx, Ly
    """
    children = (grid.kx, grid.ky, grid.dealias_mask)
    aux_data = (grid.Nx, grid.Ny, grid.Lx, grid.Ly)
    return children, aux_data


def _spectral_grid_2d_unflatten(aux_data, children):
    """
    Reconstruct SpectralGrid2D from aux_data and children.

    This bypasses the factory method and directly constructs the object,
    preserving the exact arrays from JAX tree operations.
    """
    Nx, Ny, Lx, Ly = aux_data
    kx, ky, dealias_mask = children
    return SpectralGrid2D(
        Nx=Nx,
        Ny=Ny,
        Lx=Lx,
        Ly=Ly,
        kx=kx,
        ky=ky,
        dealias_mask=dealias_mask,
    )


# Register with JAX
jax.tree_util.register_pytree_node(
    SpectralGrid2D,
    _spectral_grid_2d_flatten,
    _spectral_grid_2d_unflatten,
)


class SpectralGrid3D(BaseModel):
    """
    Immutable 3D spectral grid specification with wavenumber arrays.

    Defines a rectangular grid in real space (Nx × Ny × Nz) with periodic boundary
    conditions. Wavenumber arrays are pre-computed for spectral derivatives,
    and a dealiasing mask implements the 2/3 rule for nonlinear operations.

    The z-direction is parallel to the background magnetic field B₀.

    Attributes:
        Nx: Number of grid points in x direction (must be > 0, even)
        Ny: Number of grid points in y direction (must be > 0, even)
        Nz: Number of grid points in z direction (must be > 0, even)
        Lx: Physical domain size in x direction (must be > 0)
        Ly: Physical domain size in y direction (must be > 0)
        Lz: Physical domain size in z direction (must be > 0)
        kx: Wavenumber array in x (shape: [Nx//2+1], non-negative for rfftn)
        ky: Wavenumber array in y (shape: [Ny], includes negative frequencies)
        kz: Wavenumber array in z (shape: [Nz], includes negative frequencies)
        dealias_mask: Boolean mask for 2/3 rule dealiasing (shape: [Nz, Ny, Nx//2+1])

    Example:
        >>> grid = SpectralGrid3D.create(Nx=128, Ny=128, Nz=128,
        ...                               Lx=1.0, Ly=1.0, Lz=2*jnp.pi)
        >>> grid.Nx
        128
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
        """
        Factory method to create a SpectralGrid3D with computed wavenumbers.

        Wavenumber arrays follow the rfftn convention:
        - kx: [0, 1, 2, ..., Nx//2] (non-negative only, exploits reality)
        - ky: [0, 1, ..., Ny//2-1, -Ny//2, ..., -1] (standard FFT ordering)
        - kz: [0, 1, ..., Nz//2-1, -Nz//2, ..., -1] (standard FFT ordering)

        The 2/3 dealiasing mask keeps the modes with integer mode numbers
        |nx| <= (Nx-1)//3, |ny| <= (Ny-1)//3 and |nz| <= (Nz-1)//3 (3|n| < N
        in each direction), which makes quadratic nonlinear terms alias-free.
        For N not divisible by 3 this is the same set as
        |k| <= (2/3)·k_Nyquist; for N divisible by 3 the edge |n| = N/3 is
        excluded (Issue #171).

        Args:
            Nx: Number of grid points in x (must be even and > 0)
            Ny: Number of grid points in y (must be even and > 0)
            Nz: Number of grid points in z (must be even and > 0)
            Lx: Physical domain size in x (default: 2π)
            Ly: Physical domain size in y (default: 2π)
            Lz: Physical domain size in z (default: 2π)

        Returns:
            SpectralGrid3D instance with pre-computed wavenumbers and mask

        Raises:
            ValueError: If Nx, Ny, or Nz are not positive even integers, or if Lx, Ly, Lz ≤ 0
        """
        # Early validation before JAX operations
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

        # Wavenumber arrays (frequency space)
        kx = jnp.fft.rfftfreq(Nx, d=Lx / (2 * jnp.pi * Nx))
        ky = jnp.fft.fftfreq(Ny, d=Ly / (2 * jnp.pi * Ny))
        kz = jnp.fft.fftfreq(Nz, d=Lz / (2 * jnp.pi * Nz))

        # 2/3 rule dealiasing on integer mode numbers: keep |n| <= (N-1)//3
        # per direction (see _dealias_keep_1d). Built from integers rather
        # than a float comparison against (2/3)·k_Nyquist, which keeps the
        # aliasing edge |n| = N/3 when 3 divides N. The z-direction is masked
        # too: the nonlinear products are formed on the 3D grid, so they alias
        # in z as well.
        # Mask: True where mode should be kept, False where it should be zeroed.
        # Shape matches rfftn output [Nz, Ny, Nx//2+1].
        keep_x = _dealias_keep_1d(Nx, rfft=True)  # [Nx//2+1]
        keep_y = _dealias_keep_1d(Ny)  # [Ny]
        keep_z = _dealias_keep_1d(Nz)  # [Nz]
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


# Register SpectralGrid3D as JAX pytree
def _spectral_grid_3d_flatten(grid: SpectralGrid3D):
    """
    Flatten SpectralGrid3D into arrays (children) and static data (aux_data).

    Arrays (children): kx, ky, kz, dealias_mask
    Static data (aux_data): Nx, Ny, Nz, Lx, Ly, Lz
    """
    children = (grid.kx, grid.ky, grid.kz, grid.dealias_mask)
    aux_data = (grid.Nx, grid.Ny, grid.Nz, grid.Lx, grid.Ly, grid.Lz)
    return children, aux_data


def _spectral_grid_3d_unflatten(aux_data, children):
    """
    Reconstruct SpectralGrid3D from aux_data and children.

    This bypasses the factory method and directly constructs the object,
    preserving the exact arrays from JAX tree operations.
    """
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


# Register with JAX
jax.tree_util.register_pytree_node(
    SpectralGrid3D,
    _spectral_grid_3d_flatten,
    _spectral_grid_3d_unflatten,
)


class SpectralField2D(BaseModel):
    """
    Manages a 2D field in both real and Fourier space with lazy evaluation.

    Stores a field in ONE of {real, Fourier} representation and transforms
    on-demand when the other is accessed. This avoids redundant FFTs.

    Attributes:
        grid: The spectral grid defining the field's domain
        _real: Private cache for real-space representation (Ny × Nx)
        _fourier: Private cache for Fourier-space representation (Ny × Nx//2+1)

    Example:
        >>> grid = SpectralGrid2D.create(64, 64)
        >>> field_real = jnp.sin(jnp.linspace(0, 2*jnp.pi, 64))
        >>> field = SpectralField2D.from_real(field_real, grid)
        >>> field_k = field.fourier  # Lazy FFT on first access
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    grid: SpectralGrid2D
    _real: Optional[Array] = PrivateAttr(default=None)
    _fourier: Optional[Array] = PrivateAttr(default=None)

    @classmethod
    def from_real(cls, field_real: Array, grid: SpectralGrid2D) -> "SpectralField2D":
        """
        Create a SpectralField2D from real-space data.

        Args:
            field_real: Real-space field array (shape: [Ny, Nx])
            grid: SpectralGrid2D defining the domain

        Returns:
            SpectralField2D with real data cached

        Raises:
            ValueError: If field_real shape does not match grid dimensions
        """
        expected_shape = (grid.Ny, grid.Nx)
        if field_real.shape != expected_shape:
            raise ValueError(
                f"Field shape {field_real.shape} does not match grid shape {expected_shape}"
            )
        instance = cls(grid=grid)
        instance._real = field_real
        return instance

    @classmethod
    def from_fourier(
        cls, field_fourier: Array, grid: SpectralGrid2D
    ) -> "SpectralField2D":
        """
        Create a SpectralField2D from Fourier-space data.

        Args:
            field_fourier: Fourier-space field array (shape: [Ny, Nx//2+1])
            grid: SpectralGrid2D defining the domain

        Returns:
            SpectralField2D with Fourier data cached

        Raises:
            ValueError: If field_fourier shape does not match grid dimensions
        """
        expected_shape = (grid.Ny, grid.Nx // 2 + 1)
        if field_fourier.shape != expected_shape:
            raise ValueError(
                f"Field shape {field_fourier.shape} does not match expected Fourier shape {expected_shape}"
            )
        instance = cls(grid=grid)
        instance._fourier = field_fourier
        return instance

    @property
    def real(self) -> Array:
        """
        Get real-space representation, transforming from Fourier if needed.

        Returns:
            Real-space array (shape: [Ny, Nx])

        Warning:
            The returned array is cached. While JAX arrays are conceptually immutable,
            do not modify the returned array as it may lead to inconsistent state.
            Create a copy if modifications are needed: `field.real.copy()`
        """
        if self._real is None:
            if self._fourier is None:
                raise ValueError("Field has neither real nor Fourier data")
            self._real = rfft2_inverse(self._fourier, self.grid.Ny, self.grid.Nx)
        return self._real

    @property
    def fourier(self) -> Array:
        """
        Get Fourier-space representation, transforming from real if needed.

        Returns:
            Fourier-space array (shape: [Ny, Nx//2+1])

        Warning:
            The returned array is cached. While JAX arrays are conceptually immutable,
            do not modify the returned array as it may lead to inconsistent state.
            Create a copy if modifications are needed: `field.fourier.copy()`
        """
        if self._fourier is None:
            if self._real is None:
                raise ValueError("Field has neither real nor Fourier data")
            self._fourier = rfft2_forward(self._real)
        return self._fourier


class SpectralField3D(BaseModel):
    """
    Manages a 3D field in both real and Fourier space with lazy evaluation.

    Stores a field in ONE of {real, Fourier} representation and transforms
    on-demand when the other is accessed. This avoids redundant FFTs.

    Attributes:
        grid: The spectral grid defining the field's domain
        _real: Private cache for real-space representation (Nz × Ny × Nx)
        _fourier: Private cache for Fourier-space representation (Nz × Ny × Nx//2+1)

    Example:
        >>> grid = SpectralGrid3D.create(64, 64, 64)
        >>> field_real = jnp.sin(jnp.linspace(0, 2*jnp.pi, 64*64*64).reshape(64,64,64))
        >>> field = SpectralField3D.from_real(field_real, grid)
        >>> field_k = field.fourier  # Lazy FFT on first access
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    grid: SpectralGrid3D
    _real: Optional[Array] = PrivateAttr(default=None)
    _fourier: Optional[Array] = PrivateAttr(default=None)

    @classmethod
    def from_real(cls, field_real: Array, grid: SpectralGrid3D) -> "SpectralField3D":
        """
        Create a SpectralField3D from real-space data.

        Args:
            field_real: Real-space field array (shape: [Nz, Ny, Nx])
            grid: SpectralGrid3D defining the domain

        Returns:
            SpectralField3D with real data cached

        Raises:
            ValueError: If field_real shape does not match grid dimensions
        """
        expected_shape = (grid.Nz, grid.Ny, grid.Nx)
        if field_real.shape != expected_shape:
            raise ValueError(
                f"Field shape {field_real.shape} does not match grid shape {expected_shape}"
            )
        instance = cls(grid=grid)
        instance._real = field_real
        return instance

    @classmethod
    def from_fourier(
        cls, field_fourier: Array, grid: SpectralGrid3D
    ) -> "SpectralField3D":
        """
        Create a SpectralField3D from Fourier-space data.

        Args:
            field_fourier: Fourier-space field array (shape: [Nz, Ny, Nx//2+1])
            grid: SpectralGrid3D defining the domain

        Returns:
            SpectralField3D with Fourier data cached

        Raises:
            ValueError: If field_fourier shape does not match grid dimensions
        """
        expected_shape = (grid.Nz, grid.Ny, grid.Nx // 2 + 1)
        if field_fourier.shape != expected_shape:
            raise ValueError(
                f"Field shape {field_fourier.shape} does not match expected Fourier shape {expected_shape}"
            )
        instance = cls(grid=grid)
        instance._fourier = field_fourier
        return instance

    @property
    def real(self) -> Array:
        """
        Get real-space representation, transforming from Fourier if needed.

        Returns:
            Real-space array (shape: [Nz, Ny, Nx])

        Warning:
            The returned array is cached. While JAX arrays are conceptually immutable,
            do not modify the returned array as it may lead to inconsistent state.
            Create a copy if modifications are needed: `field.real.copy()`
        """
        if self._real is None:
            if self._fourier is None:
                raise ValueError("Field has neither real nor Fourier data")
            self._real = rfftn_inverse(
                self._fourier, self.grid.Nz, self.grid.Ny, self.grid.Nx
            )
        return self._real

    @property
    def fourier(self) -> Array:
        """
        Get Fourier-space representation, transforming from real if needed.

        Returns:
            Fourier-space array (shape: [Nz, Ny, Nx//2+1])

        Warning:
            The returned array is cached. While JAX arrays are conceptually immutable,
            do not modify the returned array as it may lead to inconsistent state.
            Create a copy if modifications are needed: `field.fourier.copy()`
        """
        if self._fourier is None:
            if self._real is None:
                raise ValueError("Field has neither real nor Fourier data")
            self._fourier = rfftn_forward(self._real)
        return self._fourier


# =============================================================================
# FFT Operations (JIT-compiled)
# =============================================================================


@jax.jit
def rfft2_forward(field_real: Array) -> Array:
    """
    Forward 2D real-to-complex FFT.

    Uses rfft2 to exploit reality condition: F(-k) = F*(k), saving 50% memory.

    Args:
        field_real: Real-space field (shape: [Ny, Nx])

    Returns:
        Fourier-space field (shape: [Ny, Nx//2+1], complex)

    Note:
        No normalization on forward transform (normalization is on inverse).
    """
    return jnp.fft.rfft2(field_real)


def rfft2_inverse(field_fourier: Array, Ny: int, Nx: int) -> Array:
    """
    Inverse 2D complex-to-real FFT.

    Args:
        field_fourier: Fourier-space field (shape: [Ny, Nx//2+1], complex)
        Ny: Output shape in y direction
        Nx: Output shape in x direction

    Returns:
        Real-space field (shape: [Ny, Nx], real)

    Note:
        Normalization factor 1/(Nx*Ny) is automatically applied by irfft2.
        Not JIT-compiled because shape arguments cannot be traced.
        The underlying jnp.fft.irfft2 is already highly optimized.
    """
    return jnp.fft.irfft2(field_fourier, s=(Ny, Nx))


@jax.jit
def rfftn_forward(field_real: Array) -> Array:
    """
    Forward 3D real-to-complex FFT.

    Uses rfftn to exploit reality condition: F(-k) = F*(k), saving ~50% memory.
    The real FFT is performed only in the x-direction (last axis).

    Args:
        field_real: Real-space field (shape: [Nz, Ny, Nx])

    Returns:
        Fourier-space field (shape: [Nz, Ny, Nx//2+1], complex)

    Note:
        No normalization on forward transform (normalization is on inverse).
        Uses axes=(0, 1, 2) for full 3D transform with rfft in x-direction.
    """
    return jnp.fft.rfftn(field_real, axes=(0, 1, 2))


def rfftn_inverse(field_fourier: Array, Nz: int, Ny: int, Nx: int) -> Array:
    """
    Inverse 3D complex-to-real FFT.

    Args:
        field_fourier: Fourier-space field (shape: [Nz, Ny, Nx//2+1], complex)
        Nz: Output shape in z direction
        Ny: Output shape in y direction
        Nx: Output shape in x direction

    Returns:
        Real-space field (shape: [Nz, Ny, Nx], real)

    Note:
        Normalization factor 1/(Nx*Ny*Nz) is automatically applied by irfftn.
        Not JIT-compiled because shape arguments cannot be traced.
        The underlying jnp.fft.irfftn is already highly optimized.
    """
    return jnp.fft.irfftn(field_fourier, s=(Nz, Ny, Nx), axes=(0, 1, 2))


# On a GPU, XLA's batched inverse FFT returns wrong but finite values once its
# real output has 2³¹ entries or more (JAX 0.9.1 on a B200; Issue #219). The
# forward transform stays right, measured to 33 slices of 512³.
IRFFTN_MAX_ENTRIES = 2**31 - 1


def irfftn_batched(field_fourier: Array, Nz: int, Ny: int, Nx: int) -> Array:
    """
    Inverse rfft over the last three axes of [..., Nz, Ny, Nx//2+1], with any
    leading batch axes. Past IRFFTN_MAX_ENTRIES real entries it transforms the
    batch in groups of at most half of it, written one after another into the
    output.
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


# =============================================================================
# Spectral Derivatives (JIT-compiled)
# =============================================================================


@partial(jax.jit, static_argnames=['ndim'])
def _broadcast_wavenumber_x(k: Array, ndim: int) -> Array:
    """
    Broadcast 1D wavenumber array for x-direction to match field dimensionality.

    Args:
        k: 1D wavenumber array
        ndim: Target dimensionality (2 or 3) - static argument for JIT compilation

    Returns:
        Broadcasted array with shape appropriate for element-wise multiplication
        - 2D: [1, len(k)] for shape [Ny, Nx//2+1]
        - 3D: [1, 1, len(k)] for shape [Nz, Ny, Nx//2+1]

    Note:
        JIT-compiled with ndim as a static argument, allowing JAX to specialize
        the function for each dimensionality without recompilation overhead.
    """
    if ndim == 2:
        return k[jnp.newaxis, :]  # [1, Nx//2+1]
    elif ndim == 3:
        return k[jnp.newaxis, jnp.newaxis, :]  # [1, 1, Nx//2+1]
    else:
        raise ValueError(f"Unsupported field dimensionality: {ndim}")


@partial(jax.jit, static_argnames=['ndim'])
def _broadcast_wavenumber_y(k: Array, ndim: int) -> Array:
    """
    Broadcast 1D wavenumber array for y-direction to match field dimensionality.

    Args:
        k: 1D wavenumber array
        ndim: Target dimensionality (2 or 3) - static argument for JIT compilation

    Returns:
        Broadcasted array with shape appropriate for element-wise multiplication
        - 2D: [len(k), 1] for shape [Ny, Nx//2+1]
        - 3D: [1, len(k), 1] for shape [Nz, Ny, Nx//2+1]

    Note:
        JIT-compiled with ndim as a static argument, allowing JAX to specialize
        the function for each dimensionality without recompilation overhead.
    """
    if ndim == 2:
        return k[:, jnp.newaxis]  # [Ny, 1]
    elif ndim == 3:
        return k[jnp.newaxis, :, jnp.newaxis]  # [1, Ny, 1]
    else:
        raise ValueError(f"Unsupported field dimensionality: {ndim}")


@jax.jit
def derivative_x(field_fourier: Array, kx: Array) -> Array:
    """
    Compute ∂f/∂x in Fourier space: ∂f/∂x → i·kx·f̂(k).

    This is exact for band-limited functions (no truncation error).

    Args:
        field_fourier: Fourier-space field (shape: [Ny, Nx//2+1] or [Nz, Ny, Nx//2+1])
        kx: Wavenumber array in x (shape: [Nx//2+1])

    Returns:
        Fourier-space derivative ∂f/∂x (same shape as input)

    Example:
        >>> # For f(x) = sin(kx), ∂f/∂x = k·cos(kx)
        >>> df_dx_fourier = derivative_x(f_fourier, grid.kx)
        >>> df_dx_real = rfft2_inverse(df_dx_fourier, grid.Ny, grid.Nx)
    """
    kx_nd = _broadcast_wavenumber_x(kx, field_fourier.ndim)
    return 1j * kx_nd * field_fourier


@jax.jit
def derivative_y(field_fourier: Array, ky: Array) -> Array:
    """
    Compute ∂f/∂y in Fourier space: ∂f/∂y → i·ky·f̂(k).

    This is exact for band-limited functions (no truncation error).

    Args:
        field_fourier: Fourier-space field (shape: [Ny, Nx//2+1] or [Nz, Ny, Nx//2+1])
        ky: Wavenumber array in y (shape: [Ny])

    Returns:
        Fourier-space derivative ∂f/∂y (same shape as input)

    Example:
        >>> # For f(y) = sin(ky), ∂f/∂y = k·cos(ky)
        >>> df_dy_fourier = derivative_y(f_fourier, grid.ky)
        >>> df_dy_real = rfft2_inverse(df_dy_fourier, grid.Ny, grid.Nx)
    """
    ky_nd = _broadcast_wavenumber_y(ky, field_fourier.ndim)
    return 1j * ky_nd * field_fourier


@jax.jit
def derivative_z(field_fourier: Array, kz: Array) -> Array:
    """
    Compute ∂f/∂z in Fourier space: ∂f/∂z → i·kz·f̂(k).

    This is the parallel gradient operator ∇∥ for KRMHD with B₀ = B₀ẑ.
    Exact for band-limited functions (no truncation error).

    Args:
        field_fourier: Fourier-space field (shape: [Nz, Ny, Nx//2+1])
        kz: Wavenumber array in z (shape: [Nz])

    Returns:
        Fourier-space derivative ∂f/∂z (shape: [Nz, Ny, Nx//2+1])

    Raises:
        ValueError: If field_fourier is not 3D

    Example:
        >>> # For f(z) = sin(kz), ∂f/∂z = k·cos(kz)
        >>> df_dz_fourier = derivative_z(f_fourier, grid.kz)
        >>> df_dz_real = rfftn_inverse(df_dz_fourier, grid.Nz, grid.Ny, grid.Nx)
    """
    if field_fourier.ndim != 3:
        raise ValueError(f"Unsupported field dimensionality: {field_fourier.ndim}")
    # Broadcast kz to shape [Nz, Ny, Nx//2+1]
    kz_3d = kz[:, jnp.newaxis, jnp.newaxis]  # Shape: [Nz, 1, 1]
    return 1j * kz_3d * field_fourier


@jax.jit
def laplacian(field_fourier: Array, kx: Array, ky: Array, kz: Optional[Array] = None) -> Array:
    """
    Compute Laplacian ∇²f in Fourier space.

    For 2D: ∇²f → -(kx² + ky²)·f̂(k)
    For 3D: ∇²f → -(kx² + ky² + kz²)·f̂(k)

    This is a fundamental operation in KRMHD for the Poisson solver and
    dissipation terms. More efficient than computing individual second derivatives.

    Args:
        field_fourier: Fourier-space field (shape: [Ny, Nx//2+1] or [Nz, Ny, Nx//2+1])
        kx: Wavenumber array in x (shape: [Nx//2+1])
        ky: Wavenumber array in y (shape: [Ny])
        kz: Wavenumber array in z (shape: [Nz], optional for 3D)

    Returns:
        Fourier-space Laplacian ∇²f (same shape as input)

    Example:
        >>> # 2D: For f(x,y) = sin(kx*x)·sin(ky*y), ∇²f = -(kx² + ky²)·f
        >>> lap_fourier = laplacian(f_fourier, grid.kx, grid.ky)
        >>> lap_real = rfft2_inverse(lap_fourier, grid.Ny, grid.Nx)

        >>> # 3D: Include kz for full 3D Laplacian
        >>> lap_fourier_3d = laplacian(f_fourier_3d, grid.kx, grid.ky, grid.kz)

    Note:
        **When to use kz=None:**
        - KRMHD Poisson solver: k²φ = ∇²⊥A∥ requires perpendicular Laplacian only
        - Perpendicular dynamics: Use kz=None for ∇²⊥ = ∂²/∂x² + ∂²/∂y²
        - Dissipation in 3D: Use kz=grid.kz for full 3D Laplacian ∇² = ∇²⊥ + ∂²/∂z²

        For 3D fields, kz=None computes perpendicular Laplacian at each z-plane,
        which is the standard form for KRMHD turbulent cascade operators.
    """
    ndim = field_fourier.ndim
    kx_nd = _broadcast_wavenumber_x(kx, ndim)
    ky_nd = _broadcast_wavenumber_y(ky, ndim)
    k_squared = kx_nd**2 + ky_nd**2

    # Add z-component for full 3D Laplacian if requested
    if ndim == 3 and kz is not None:
        kz_nd = kz[:, jnp.newaxis, jnp.newaxis]  # Shape: [Nz, 1, 1]
        k_squared = k_squared + kz_nd**2

    # ∇²f = -k²·f̂(k)
    return -k_squared * field_fourier


# =============================================================================
# Dealiasing (JIT-compiled)
# =============================================================================


@jax.jit
def dealias(field_fourier: Array, dealias_mask: Array) -> Array:
    """
    Apply 2/3 rule dealiasing by zeroing high-wavenumber modes.

    Prevents aliasing errors in nonlinear terms by ensuring products of
    dealiased fields remain properly resolved. Modes outside the grid's
    2/3-rule mask, i.e. with integer mode number |n| > (N-1)//3 in any
    direction, are set to zero.

    This is CRITICAL for stability in nonlinear spectral codes.

    Args:
        field_fourier: Fourier-space field (shape: [Ny, Nx//2+1])
        dealias_mask: Boolean mask for dealiasing (shape: [Ny, Nx//2+1])

    Returns:
        Dealiased Fourier-space field (shape: [Ny, Nx//2+1])

    Example:
        >>> # After computing nonlinear term: f * g
        >>> fg_fourier = rfft2_forward(f_real * g_real)
        >>> fg_fourier = dealias(fg_fourier, grid.dealias_mask)  # MUST dealias!
    """
    return field_fourier * dealias_mask


# =============================================================================
# Reality Condition on Self-Paired rfft Planes (Issues #156, #165)
# =============================================================================


def _rfft_paired_planes(Nx: int) -> tuple[int, ...]:
    """
    rfft x-indices whose planes store both Hermitian partners explicitly.

    The kx=0 plane always does. The kx=Nyquist plane (index Nx//2) does only
    for even Nx. For odd Nx the last rfft index is an ordinary kx > 0 mode
    whose partner is implied, so it must not be touched.
    """
    return (0, Nx // 2) if Nx % 2 == 0 else (0,)


def _rfft_partner(plane: Array) -> Array:
    """
    Value at (-kz, -ky) for every (kz, ky) entry of a [Nz, Ny, ...] Fourier plane.

    Index i maps to (-i) mod N, so flip both axes and roll by one. Trailing
    axes (e.g. the Hermite index m) are carried along unchanged.
    """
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
    """
    Project the self-paired planes of an rfftn field onto their Hermitian part.

    In rfft storage [Nz, Ny, Nx//2+1], a mode (kx, ky, kz) with kx > 0 has its
    conjugate partner (-kx, -ky, -kz) implied. On the kx=0 plane (and the
    kx=Nyquist plane for even Nx) the partner (kx, -ky, -kz) is stored
    explicitly, and a real field needs f(kx, -ky, -kz) = f*(kx, ky, kz)
    between the two stored entries.

    Whatever violates this is an anti-Hermitian "ghost". irfftn discards it,
    so the dynamics never see it, but the linear operators preserve it in the
    Fourier state and every Fourier-space diagnostic counts it (Issues #156,
    #165). Taking the real part of each entry does NOT remove it: two
    independent real values are conjugates only if they are equal.

    The projection f → (f + conj(f_partner)) / 2 removes it exactly and leaves
    irfftn(f) unchanged. Entries that are their own partner (ky and kz each 0
    or Nyquist) become real. All kx > 0 planes are untouched, and the
    projection is idempotent.

    For independent draws of equal variance at the two partners, the cross
    term averages to zero, so the expected power per entry halves: E|f'|² =
    E|f|²/2, the same as taking the real part. Callers that need the kx=0
    modes to match the kx > 0 spectrum must rescale.

    Args:
        field: Complex Fourier field [Nz, Ny, Nx//2+1] or with trailing axes,
            e.g. Hermite moments [Nz, Ny, Nx//2+1, M+1]
        Nx: Full grid size in x (static); the Nyquist plane exists only if even

    Returns:
        Field of the same shape whose kx=0 (and Nyquist) planes satisfy
        Hermitian symmetry exactly

    Example:
        >>> g = enforce_hermitian(state.g, grid.Nx)  # every g_m at once
    """
    _check_rfft_shape(field, Nx)
    for ix in _rfft_paired_planes(Nx):
        plane = field[:, :, ix]
        field = field.at[:, :, ix].set(0.5 * (plane + jnp.conj(_rfft_partner(plane))))
    return field


@partial(jax.jit, static_argnames=("Nx", "relative_to"))
def anti_hermitian_fraction(field: Array, Nx: int, relative_to: str = "planes") -> Array:
    """
    Anti-Hermitian share of the stored power on the self-paired rfft planes.

    The anti-Hermitian part f_A = (f - conj(f_partner)) / 2 of the kx=0 (and
    even-Nx Nyquist) planes is what enforce_hermitian removes. It is
    orthogonal to the Hermitian part, so the share lies in [0, 1]. "Stored
    power" is the unweighted sum Σ|f|² over rfft entries (all trailing axes,
    e.g. every Hermite moment, included).

    Args:
        field: Complex Fourier field [Nz, Ny, Nx//2+1, ...]
        Nx: Full grid size in x (static)
        relative_to: Denominator (static).
            "planes" (default): stored power on the paired planes, i.e. the
            ghost's share of the kx=0/Nyquist power.
            "total": stored power of the whole array, i.e. the share that
            unweighted Fourier-space sums overcount. Robust when the paired
            planes hold little power, so it suits round-off thresholds.

    Returns:
        Scalar share (0-d array); 0 when the denominator is 0

    Example:
        >>> float(anti_hermitian_fraction(state.z_plus, grid.Nx))  # ≈ 0 when clean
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


# =============================================================================
# Poisson Solver (JIT-compiled)
# =============================================================================


@jax.jit
def poisson_solve_2d(omega_fourier: Array, kx: Array, ky: Array) -> Array:
    """
    Solve 2D Poisson equation ∇²φ = ω in Fourier space.

    In Fourier space, using the convention that laplacian() returns -k²·φ̂:
        F{∇²φ} = -k²·φ̂ = F{ω}
        Therefore: φ̂ = -ω̂/k²

    The k=0 mode (constant component) is set to zero since the Poisson
    equation only determines φ up to an additive constant.

    Args:
        omega_fourier: Fourier-space vorticity field (shape: [Ny, Nx//2+1])
        kx: Wavenumber array in x (shape: [Nx//2+1])
        ky: Wavenumber array in y (shape: [Ny])

    Returns:
        Fourier-space solution φ̂ (shape: [Ny, Nx//2+1])

    Raises:
        ValueError: If omega_fourier is not 2D

    Physics context:
        In KRMHD, this solves for the stream function φ from vorticity:
            ω = ∇²φ  (in 2D incompressible flow)
        The stream function generates velocity via: v = ẑ × ∇φ

    Example:
        >>> # Manufactured solution: φ = sin(x)·cos(y)
        >>> # Then: ω = ∇²φ = -2·sin(x)·cos(y)
        >>> omega_real = -2 * jnp.sin(x) * jnp.cos(y)
        >>> omega_fourier = rfft2_forward(omega_real)
        >>> phi_fourier = poisson_solve_2d(omega_fourier, grid.kx, grid.ky)
        >>> phi_real = rfft2_inverse(phi_fourier, grid.Ny, grid.Nx)

    Note:
        - k=0 mode is fixed at zero (arbitrary constant choice)
        - No boundary conditions needed (periodic domain)
        - Division by zero at k=0 is handled via jnp.where
        - This is spectrally accurate (no truncation error)
    """
    # Validate input dimensions
    if omega_fourier.ndim != 2:
        raise ValueError(
            f"Expected 2D field, got {omega_fourier.ndim}D with shape {omega_fourier.shape}"
        )
    # Broadcast wavenumbers to match field shape
    kx_2d = _broadcast_wavenumber_x(kx, ndim=2)
    ky_2d = _broadcast_wavenumber_y(ky, ndim=2)

    # Compute k² = kx² + ky²
    k_squared = kx_2d**2 + ky_2d**2

    # Solve: φ̂ = -ω̂/k²
    # Since laplacian() returns F{∇²φ} = -k²·φ̂, we have -k²·φ̂ = ω̂, thus φ̂ = -ω̂/k²
    # Use jnp.where to handle k=0 mode (set to zero)
    phi_fourier = jnp.where(
        k_squared > 0.0,
        -omega_fourier / k_squared,
        0.0 + 0.0j  # k=0 mode set to zero
    )

    return phi_fourier


@jax.jit
def poisson_solve_3d(
    omega_fourier: Array,
    kx: Array,
    ky: Array,
    kz: Optional[Array] = None
) -> Array:
    """
    Solve 3D Poisson equation in Fourier space.

    Solves either:
    - Perpendicular Laplacian (kz=None): ∇²⊥φ = ω  where ∇²⊥ = ∂²/∂x² + ∂²/∂y²
    - Full 3D Laplacian (kz provided): ∇²φ = ω  where ∇² = ∂²/∂x² + ∂²/∂y² + ∂²/∂z²

    In Fourier space, using the convention that laplacian() returns -k²·φ̂:
        F{∇²⊥φ} = -(kx² + ky²)·φ̂ = F{ω}  →  φ̂ = -ω̂/(kx² + ky²)
        F{∇²φ} = -(kx² + ky² + kz²)·φ̂ = F{ω}  →  φ̂ = -ω̂/k²

    The k=0 mode is set to zero for each case.

    Args:
        omega_fourier: Fourier-space source field (shape: [Nz, Ny, Nx//2+1])
        kx: Wavenumber array in x (shape: [Nx//2+1])
        ky: Wavenumber array in y (shape: [Ny])
        kz: Wavenumber array in z (shape: [Nz], optional)
            If None: solve ∇²⊥φ = ω (perpendicular Laplacian)
            If provided: solve ∇²φ = ω (full 3D Laplacian)

    Returns:
        Fourier-space solution φ̂ (shape: [Nz, Ny, Nx//2+1])

    Physics context:
        In KRMHD with B₀ = B₀ẑ, the Poisson bracket formulation requires
        solving the perpendicular Poisson equation:
            ∇²⊥φ = ∇²⊥A∥
        This determines φ at each z-plane independently when kz=None.

        For problems requiring full 3D coupling, use kz=grid.kz.

    Example:
        >>> # KRMHD: Solve ∇²⊥φ = ∇²⊥A∥ (perpendicular only)
        >>> omega_fourier = laplacian(A_parallel_fourier, grid.kx, grid.ky, kz=None)
        >>> phi_fourier = poisson_solve_3d(omega_fourier, grid.kx, grid.ky, kz=None)

        >>> # Alternative: Full 3D Poisson equation
        >>> phi_fourier_3d = poisson_solve_3d(omega_fourier, grid.kx, grid.ky, grid.kz)

    Note:
        - Default (kz=None) uses perpendicular Laplacian for KRMHD
        - k=0 mode is fixed at zero for each k∥ mode
        - Spectrally accurate (no truncation error)
    """
    if omega_fourier.ndim != 3:
        raise ValueError(
            f"Expected 3D field, got {omega_fourier.ndim}D with shape {omega_fourier.shape}"
        )

    # Broadcast wavenumbers to match 3D field shape
    kx_3d = _broadcast_wavenumber_x(kx, ndim=3)
    ky_3d = _broadcast_wavenumber_y(ky, ndim=3)

    # Compute perpendicular k²⊥ = kx² + ky²
    k_squared = kx_3d**2 + ky_3d**2

    # Add parallel component if requested
    if kz is not None:
        kz_3d = kz[:, jnp.newaxis, jnp.newaxis]  # Shape: [Nz, 1, 1]
        k_squared = k_squared + kz_3d**2

    # Solve: φ̂ = -ω̂/k²
    # Since laplacian() returns F{∇²φ} = -k²·φ̂, we have -k²·φ̂ = ω̂, thus φ̂ = -ω̂/k²
    # Use jnp.where to handle k=0 mode (set to zero)
    phi_fourier = jnp.where(
        k_squared > 0.0,
        -omega_fourier / k_squared,
        0.0 + 0.0j  # k=0 mode set to zero
    )

    return phi_fourier
