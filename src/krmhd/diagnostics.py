"""Diagnostics for KRMHD runs.

Energy spectra, turbulence health metrics, field-line following, Hermite free energy
and flux, energy history and plots.

Spectral energies are perpendicular gradient energies, ½k⊥²(|φ̂|² + |Â∥|²) with
φ = (z⁺ + z⁻)/2 and A∥ = (z⁺ - z⁻)/2, summed with rfft weights (kx = 0 and the
kx Nyquist plane once, other kx twice) and divided by N⊥ = Nx·Ny, the
normalization of physics.energy. The binned spectra (energy_spectrum_1d,
energy_spectrum_perpendicular*) are densities: every mode falls in a bin, so
Σ E·Δk equals the physics.energy total up to rounding for any n_bins.
energy_spectrum_parallel is per kz mode: Σ E = E_total.

References: Boldyrev (2006) PRL 96:115002; Schekochihin et al. (2009) ApJS 182:310.
"""

from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass, field
from functools import partial
import warnings

import jax
import jax.numpy as jnp
from jax import Array
from jax.ops import segment_sum
import matplotlib.pyplot as plt
import numpy as np

from krmhd.hermite import free_energy_weights
from krmhd.physics import KRMHDState, energy as compute_energy, poisson_bracket_3d
from krmhd.spectral import (
    SpectralGrid3D,
    rfftn_inverse,
    derivative_x,
    derivative_y,
)


# |B| below which field-line following takes b̂ = ẑ.
B_MAGNITUDE_MIN = 1e-8

# Field-line step cap, as a multiple of Lz/dz. It must be multiplicative: where
# b̂_z is small the arc length to cross the box is much longer than Lz.
FIELD_LINE_SAFETY_FACTOR = 10


@partial(jax.jit, static_argnames=('n_bins',))
def energy_spectrum_1d(
    state: KRMHDState,
    n_bins: Optional[int] = None,
) -> Tuple[Array, Array]:
    """Shell-averaged energy spectrum E(|k|), |k| = √(kx² + ky² + kz²).

    Bins are n_bins (default Nx//2) uniform shells from 0 to the corner |k| of the box.
    Returns (bin centres, E). E is a density per unit |k| (see the module docstring for
    the normalization). n_bins is static under jit.
    """
    grid = state.grid
    if n_bins is None:
        n_bins = grid.Nx // 2

    z_plus = state.z_plus
    z_minus = state.z_minus
    kx = grid.kx
    ky = grid.ky
    kz = grid.kz
    Nx, Ny, Nz = grid.Nx, grid.Ny, grid.Nz

    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]  # Shape: [1, 1, Nx//2+1]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]  # Shape: [1, Ny, 1]
    kz_3d = kz[:, jnp.newaxis, jnp.newaxis]  # Shape: [Nz, 1, 1]

    k_mag = jnp.sqrt(kx_3d**2 + ky_3d**2 + kz_3d**2)

    # Perpendicular gradient energy: k⊥², not k², even though the bins are in |k|.
    k_perp_squared = kx_3d**2 + ky_3d**2
    phi = (z_plus + z_minus) / 2.0
    A_parallel = (z_plus - z_minus) / 2.0
    energy_density = 0.5 * k_perp_squared * (jnp.abs(phi)**2 + jnp.abs(A_parallel)**2)

    # rfft weights: kx = 0 and the Nyquist plane once, other kx twice
    kx_zero = (kx_3d == 0.0)
    kx_nyquist = (kx_3d == kx_3d[0, 0, -1]) if (Nx % 2 == 0) else jnp.zeros_like(kx_3d, dtype=bool)
    kx_middle = ~(kx_zero | kx_nyquist)
    doubling_factor = jnp.where(kx_middle, 2.0, 1.0)
    energy_density = energy_density * doubling_factor

    k_max = jnp.sqrt(kx[-1]**2 + ky[Ny//2]**2 + kz[Nz//2]**2)
    k_bins = jnp.linspace(0, k_max, n_bins + 1)
    k_centers = 0.5 * (k_bins[:-1] + k_bins[1:])

    k_indices = jnp.digitize(k_mag.flatten(), k_bins) - 1
    k_indices = jnp.clip(k_indices, 0, n_bins - 1)
    energy_flat = energy_density.flatten()
    E_k = segment_sum(energy_flat, k_indices, num_segments=n_bins)

    # Divide by N⊥ = Nx·Ny (as physics.energy) and Δk, so Σ E·Δk = E_total.
    N_perp = Nx * Ny
    dk = jnp.maximum(k_bins[1] - k_bins[0], 1e-10)
    E_k = E_k / (N_perp * dk)

    return k_centers, E_k


@partial(jax.jit, static_argnames=('n_bins',))
def energy_spectrum_perpendicular(
    state: KRMHDState,
    n_bins: Optional[int] = None,
) -> Tuple[Array, Array]:
    """Total (kinetic + magnetic) E(k⊥), k⊥ = √(kx² + ky²), summed over kz.

    Binned on n_bins (default Nx//2) uniform bins from 0 to the corner k⊥; returns
    (bin centres, E), E a density per unit k⊥ (module docstring). This is the main RMHD
    cascade diagnostic. The _kinetic and _magnetic variants split it.

    Raises:
        ValueError: n_bins < 2.
    """
    grid = state.grid
    if n_bins is None:
        n_bins = grid.Nx // 2

    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2 to create valid bins, got {n_bins}")

    z_plus = state.z_plus
    z_minus = state.z_minus
    kx = grid.kx
    ky = grid.ky
    Nx, Ny, Nz = grid.Nx, grid.Ny, grid.Nz

    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]  # [1, 1, Nx//2+1]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]  # [1, Ny, 1]

    k_perp = jnp.sqrt(kx_3d**2 + ky_3d**2)
    
    k_perp_squared = kx_3d**2 + ky_3d**2
    phi = (z_plus + z_minus) / 2.0
    A_parallel = (z_plus - z_minus) / 2.0
    energy_density = 0.5 * k_perp_squared * (jnp.abs(phi)**2 + jnp.abs(A_parallel)**2)
    
    kx_zero = (kx_3d == 0.0)
    kx_nyquist = (kx_3d == kx_3d[0, 0, -1]) if (Nx % 2 == 0) else jnp.zeros_like(kx_3d, dtype=bool)
    kx_middle = ~(kx_zero | kx_nyquist)
    doubling_factor = jnp.where(kx_middle, 2.0, 1.0)
    energy_density = energy_density * doubling_factor
    
    k_perp_max = jnp.sqrt(kx[-1]**2 + ky[Ny//2]**2)
    k_perp_bins = jnp.linspace(0, k_perp_max, n_bins + 1)
    k_perp_centers = 0.5 * (k_perp_bins[:-1] + k_perp_bins[1:])

    k_perp = jnp.broadcast_to(k_perp, (Nz, Ny, Nx//2+1))

    k_perp_indices = jnp.digitize(k_perp.flatten(), k_perp_bins) - 1
    k_perp_indices = jnp.clip(k_perp_indices, 0, n_bins - 1)
    energy_flat = energy_density.flatten()
    E_perp = segment_sum(energy_flat, k_perp_indices, num_segments=n_bins)

    N_perp = Nx * Ny
    dk = jnp.maximum(k_perp_bins[1] - k_perp_bins[0], 1e-10)
    E_perp = E_perp / (N_perp * dk)
    
    return k_perp_centers, E_perp


@partial(jax.jit, static_argnames=('n_bins',))
def energy_spectrum_perpendicular_kinetic(
    state: KRMHDState,
    n_bins: Optional[int] = None,
) -> Tuple[Array, Array]:
    """Kinetic E_kin(k⊥) = ½ Σ_kz k⊥²|φ̂|², φ = (z⁺ + z⁻)/2; binned as energy_spectrum_perpendicular.

    Raises:
        ValueError: n_bins < 2.
    """
    grid = state.grid
    if n_bins is None:
        n_bins = grid.Nx // 2

    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2 to create valid bins, got {n_bins}")

    z_plus = state.z_plus
    z_minus = state.z_minus
    kx = grid.kx
    ky = grid.ky
    Nx, Ny, Nz = grid.Nx, grid.Ny, grid.Nz

    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]  # [1, 1, Nx//2+1]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]  # [1, Ny, 1]

    k_perp = jnp.sqrt(kx_3d**2 + ky_3d**2)
    k_perp_squared = kx_3d**2 + ky_3d**2

    phi = (z_plus + z_minus) / 2.0
    energy_density = 0.5 * k_perp_squared * jnp.abs(phi)**2

    kx_zero = (kx_3d == 0.0)
    kx_nyquist = (kx_3d == kx_3d[0, 0, -1]) if (Nx % 2 == 0) else jnp.zeros_like(kx_3d, dtype=bool)
    kx_middle = ~(kx_zero | kx_nyquist)
    doubling_factor = jnp.where(kx_middle, 2.0, 1.0)
    energy_density = energy_density * doubling_factor

    k_perp_max = jnp.sqrt(kx[-1]**2 + ky[Ny//2]**2)
    k_perp_bins = jnp.linspace(0, k_perp_max, n_bins + 1)
    k_perp_centers = 0.5 * (k_perp_bins[:-1] + k_perp_bins[1:])

    k_perp = jnp.broadcast_to(k_perp, (Nz, Ny, Nx//2+1))

    k_perp_indices = jnp.digitize(k_perp.flatten(), k_perp_bins) - 1
    k_perp_indices = jnp.clip(k_perp_indices, 0, n_bins - 1)
    energy_flat = energy_density.flatten()
    E_kin_perp = segment_sum(energy_flat, k_perp_indices, num_segments=n_bins)

    N_perp = Nx * Ny
    dk_perp = jnp.maximum(k_perp_bins[1] - k_perp_bins[0], 1e-10)
    E_kin_perp = E_kin_perp / (N_perp * dk_perp)

    return k_perp_centers, E_kin_perp


@partial(jax.jit, static_argnames=('n_bins',))
def energy_spectrum_perpendicular_magnetic(
    state: KRMHDState,
    n_bins: Optional[int] = None,
) -> Tuple[Array, Array]:
    """Magnetic E_mag(k⊥) = ½ Σ_kz k⊥²|Â∥|², A∥ = (z⁺ - z⁻)/2; binned as energy_spectrum_perpendicular.

    Raises:
        ValueError: n_bins < 2.
    """
    grid = state.grid
    if n_bins is None:
        n_bins = grid.Nx // 2

    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2 to create valid bins, got {n_bins}")

    z_plus = state.z_plus
    z_minus = state.z_minus
    kx = grid.kx
    ky = grid.ky
    Nx, Ny, Nz = grid.Nx, grid.Ny, grid.Nz

    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]  # [1, 1, Nx//2+1]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]  # [1, Ny, 1]

    k_perp = jnp.sqrt(kx_3d**2 + ky_3d**2)
    k_perp_squared = kx_3d**2 + ky_3d**2

    A_parallel = (z_plus - z_minus) / 2.0
    energy_density = 0.5 * k_perp_squared * jnp.abs(A_parallel)**2

    kx_zero = (kx_3d == 0.0)
    kx_nyquist = (kx_3d == kx_3d[0, 0, -1]) if (Nx % 2 == 0) else jnp.zeros_like(kx_3d, dtype=bool)
    kx_middle = ~(kx_zero | kx_nyquist)
    doubling_factor = jnp.where(kx_middle, 2.0, 1.0)
    energy_density = energy_density * doubling_factor

    k_perp_max = jnp.sqrt(kx[-1]**2 + ky[Ny//2]**2)
    k_perp_bins = jnp.linspace(0, k_perp_max, n_bins + 1)
    k_perp_centers = 0.5 * (k_perp_bins[:-1] + k_perp_bins[1:])

    k_perp = jnp.broadcast_to(k_perp, (Nz, Ny, Nx//2+1))

    k_perp_indices = jnp.digitize(k_perp.flatten(), k_perp_bins) - 1
    k_perp_indices = jnp.clip(k_perp_indices, 0, n_bins - 1)
    energy_flat = energy_density.flatten()
    E_mag_perp = segment_sum(energy_flat, k_perp_indices, num_segments=n_bins)

    N_perp = Nx * Ny
    dk_perp = jnp.maximum(k_perp_bins[1] - k_perp_bins[0], 1e-10)
    E_mag_perp = E_mag_perp / (N_perp * dk_perp)

    return k_perp_centers, E_mag_perp


@partial(jax.jit)
def energy_spectrum_parallel(
    state: KRMHDState,
) -> Tuple[Array, Array]:
    """Energy per kz mode, summed over (kx, ky); returns (grid.kz, E) in FFT ordering.

    Not a density: no division by Δkz, so Σ E = E_total (original GANDALF convention).
    kz is the grid's z, not the field-line k∥.
    """
    z_plus = state.z_plus
    z_minus = state.z_minus
    grid = state.grid
    kx = grid.kx
    ky = grid.ky
    kz = grid.kz
    Nx, Ny = grid.Nx, grid.Ny
    
    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]  # [1, 1, Nx//2+1]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]  # [1, Ny, 1]
    k_perp_squared = kx_3d**2 + ky_3d**2

    phi = (z_plus + z_minus) / 2.0
    A_parallel = (z_plus - z_minus) / 2.0
    energy_density = 0.5 * k_perp_squared * (jnp.abs(phi)**2 + jnp.abs(A_parallel)**2)
    
    kx_zero = (kx_3d == 0.0)
    kx_nyquist = (kx_3d == kx_3d[0, 0, -1]) if (Nx % 2 == 0) else jnp.zeros_like(kx_3d, dtype=bool)
    kx_middle = ~(kx_zero | kx_nyquist)
    doubling_factor = jnp.where(kx_middle, 2.0, 1.0)
    energy_density = energy_density * doubling_factor
    
    E_parallel = jnp.sum(energy_density, axis=(1, 2))  # Sum over ky, kx

    # Energy per kz mode, not a density: divide by N⊥ only, so Σ E = E_total.
    N_perp = Nx * Ny
    E_parallel = E_parallel / N_perp

    return kz, E_parallel


@dataclass
class TurbulenceDiagnostics:
    """Turbulence health metrics at one time, for tracking forced-run instabilities (Issue #82).

    Fields (see compute_turbulence_diagnostics):
        time: simulation time.
        max_velocity: max |φ| in real space, φ = (z⁺ + z⁻)/2. This is the stream
            function, not |v⊥| = |∇⊥φ|.
        cfl_number: max_velocity·dt / min(dx, dy, dz).
        max_nonlinear: max over the grid of |{z⁻, ∇²z⁺}| + |{z⁺, ∇²z⁻}|, ∇² the full
            3D Laplacian.
        energy_highk: fraction (0-1) of the perpendicular gradient energy at
            k⊥ > k_threshold·k_max, k_max the 2/3-rule edge.
        critical_balance_ratio: median τ_nl/τ_A over the inertial-range modes; 0.0
            when unreliable.
        energy_total: physics.energy total.
    """
    time: float
    max_velocity: float
    cfl_number: float
    max_nonlinear: float
    energy_highk: float
    critical_balance_ratio: float
    energy_total: float


def compute_turbulence_diagnostics(
    state: KRMHDState,
    dt: float,
    v_A: float = 1.0,
    k_threshold: float = 0.9,  # Fraction of k_max for high-k energy
) -> TurbulenceDiagnostics:
    """Fill a TurbulenceDiagnostics for state. Not jitted: it returns Python floats.

    dt is in Alfvén times. k_threshold sets the high-k fraction cut at
    k_threshold·k_max, k_max = |(2π/Lx·(Nx-1)//3, 2π/Ly·(Ny-1)//3)|, so the default 0.9
    sees pile-up before the dealiasing edge.

    Critical balance uses τ_nl = 1/(k⊥ v_k), v_k = √(|z⁺|² + |z⁻|²)/2, and
    τ_A = 1/(|kz| v_A), over 0.1 ≤ k⊥/k_Ny ≤ 0.3 (k_Ny = πNx/Lx) and
    |kz| > 0.05 k_Ny. Goldreich & Sridhar (1995) predict a ratio of
    order 1 in developed turbulence. A median above 1e10 or NaN (too few modes, or
    near-zero k∥ or v) warns and is set to 0.0.

    Expect CFL < 0.5 for stability. References: Issue #82 (64³ instability), PR #81
    (parameter search).
    """
    Nz, Ny, Nx_h = state.z_plus.shape
    Nx = 2 * (Nx_h - 1)  # Real space x-dimension for rfft

    Lx = state.grid.Lx
    Ly = state.grid.Ly
    Lz = state.grid.Lz
    dx = Lx / Nx
    dy = Ly / Ny
    dz = Lz / Nz
    min_dx = jnp.min(jnp.array([dx, dy, dz]))

    kx = state.grid.kx  # Shape: [Nx//2+1]
    ky = state.grid.ky  # Shape: [Ny]
    kz = state.grid.kz  # Shape: [Nz]

    # max_velocity is max |(z⁺ + z⁻)/2| = max |φ|, not |∇⊥φ|
    velocity_fourier = (state.z_plus + state.z_minus) / 2.0
    velocity_real = rfftn_inverse(velocity_fourier, Nz, Ny, Nx)
    max_velocity = jnp.max(jnp.abs(velocity_real))

    cfl_number = max_velocity * dt / min_dx

    # max_nonlinear: max |{z⁻, ∇²z⁺}| + |{z⁺, ∇²z⁻}|, ∇² the full 3D Laplacian
    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]  # [1, 1, Nx//2+1]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]  # [1, Ny, 1]
    kz_3d = kz[:, jnp.newaxis, jnp.newaxis]  # [Nz, 1, 1]
    k_perp_sq = kx_3d**2 + ky_3d**2

    lap_z_plus = -(k_perp_sq + kz_3d**2) * state.z_plus
    lap_z_minus = -(k_perp_sq + kz_3d**2) * state.z_minus

    # Brackets in real space: {f, g} = ∂ₓf ∂ᵧg - ∂ᵧf ∂ₓg
    z_plus_real = rfftn_inverse(state.z_plus, Nz, Ny, Nx)
    z_minus_real = rfftn_inverse(state.z_minus, Nz, Ny, Nx)
    lap_z_plus_real = rfftn_inverse(lap_z_plus, Nz, Ny, Nx)
    lap_z_minus_real = rfftn_inverse(lap_z_minus, Nz, Ny, Nx)

    dz_plus_dx_real = rfftn_inverse(derivative_x(state.z_plus, kx), Nz, Ny, Nx)
    dz_plus_dy_real = rfftn_inverse(derivative_y(state.z_plus, ky), Nz, Ny, Nx)
    dz_minus_dx_real = rfftn_inverse(derivative_x(state.z_minus, kx), Nz, Ny, Nx)
    dz_minus_dy_real = rfftn_inverse(derivative_y(state.z_minus, ky), Nz, Ny, Nx)

    dlap_plus_dx_real = rfftn_inverse(derivative_x(lap_z_plus, kx), Nz, Ny, Nx)
    dlap_plus_dy_real = rfftn_inverse(derivative_y(lap_z_plus, ky), Nz, Ny, Nx)
    dlap_minus_dx_real = rfftn_inverse(derivative_x(lap_z_minus, kx), Nz, Ny, Nx)
    dlap_minus_dy_real = rfftn_inverse(derivative_y(lap_z_minus, ky), Nz, Ny, Nx)

    # Poisson brackets: {z⁻, ∇²z⁺} and {z⁺, ∇²z⁻}
    pb1 = dz_minus_dx_real * dlap_plus_dy_real - dz_minus_dy_real * dlap_plus_dx_real
    pb2 = dz_plus_dx_real * dlap_minus_dy_real - dz_plus_dy_real * dlap_minus_dx_real

    max_nonlinear = jnp.max(jnp.abs(pb1) + jnp.abs(pb2))

    # energy_highk: gradient-energy fraction at k⊥ > k_threshold·k_max
    k_perp = jnp.sqrt(k_perp_sq)

    # k_max at 2/3 dealiasing boundary
    idx_max_x = (Nx - 1) // 3
    idx_max_y = (Ny - 1) // 3
    k_max_x = (2 * jnp.pi / Lx) * idx_max_x
    k_max_y = (2 * jnp.pi / Ly) * idx_max_y
    k_max = jnp.sqrt(k_max_x**2 + k_max_y**2)

    # energy_total is reported from physics.energy
    from krmhd.physics import energy as compute_energy_components

    energy_dict = compute_energy_components(state)
    energy_total_physical = energy_dict["total"]

    kx_3d = state.grid.kx[jnp.newaxis, jnp.newaxis, :]
    ky_3d = state.grid.ky[jnp.newaxis, :, jnp.newaxis]
    k_perp_squared = kx_3d**2 + ky_3d**2

    # Elsasser → φ, A∥ gradient energy
    phi_3d = 0.5 * (state.z_plus + state.z_minus)
    A_par_3d = 0.5 * (state.z_plus - state.z_minus)
    energy_density = 0.5 * k_perp_squared * (jnp.abs(phi_3d)**2 + jnp.abs(A_par_3d)**2)

    kx_zero = (kx_3d == 0.0)
    kx_nyquist = (kx_3d == kx_3d[0, 0, -1]) if (Nx % 2 == 0) else jnp.zeros_like(kx_3d, dtype=bool)
    kx_middle = ~(kx_zero | kx_nyquist)
    rfft_factor = jnp.where(kx_middle, 2.0, 1.0)

    high_k_mask = k_perp > (k_threshold * k_max)

    energy_highk_normalized = jnp.sum(jnp.where(high_k_mask, rfft_factor * energy_density, 0.0)) / (Nx * Ny)
    energy_total_from_gradient = jnp.sum(rfft_factor * energy_density) / (Nx * Ny)

    energy_highk_fraction = energy_highk_normalized / (energy_total_from_gradient + 1e-30)

    # Critical balance τ_nl/τ_A over the inertial range
    k_nyquist = jnp.pi * Nx / Lx
    k_inertial_min = 0.1 * k_nyquist  # 10% of Nyquist (avoids large-scale forcing)
    k_inertial_max = 0.3 * k_nyquist  # 30% of Nyquist (avoids dissipation range)

    # Drop kz ≈ 0 modes, whose τ_A is infinite
    k_parallel_min = jnp.maximum(0.5 * k_inertial_min, 0.01 * k_nyquist)
    inertial_mask = (
        (k_perp >= k_inertial_min) &
        (k_perp <= k_inertial_max) &
        (k_perp > 0) &
        (jnp.abs(kz_3d) > k_parallel_min)  # Exclude kz ≈ 0
    )

    v_perp_k = jnp.sqrt(jnp.abs(state.z_plus)**2 + jnp.abs(state.z_minus)**2) / 2.0

    tau_nl = 1.0 / (k_perp * v_perp_k + 1e-30)

    k_parallel = jnp.abs(kz_3d)
    tau_A_k = 1.0 / (k_parallel * v_A + 1e-30)

    cb_ratio = tau_nl / tau_A_k

    # Median over inertial range (more robust to outliers than mean)
    cb_ratio_inertial_values = jnp.where(inertial_mask, cb_ratio, jnp.nan)
    valid_cb = cb_ratio_inertial_values[jnp.isfinite(cb_ratio_inertial_values)]
    cb_ratio_median = jnp.median(valid_cb) if valid_cb.size > 0 else 0.0

    # Above 1e10 means a near-zero k∥ or v in a denominator
    cb_ratio_value = float(cb_ratio_median.item() if hasattr(cb_ratio_median, 'item') else cb_ratio_median)
    if cb_ratio_value > 1e10 or jnp.isnan(cb_ratio_value):
        import warnings
        warnings.warn(
            f"Critical balance ratio unreliable ({cb_ratio_value:.2e}): "
            f"likely too few modes in inertial range or near-zero k_parallel. "
            f"Inertial range: k_perp ∈ [{k_inertial_min:.3f}, {k_inertial_max:.3f}], "
            f"k_parallel min: {k_parallel_min:.3e}. Setting to 0.0.",
            UserWarning,
            stacklevel=2
        )
        cb_ratio_value = 0.0

    return TurbulenceDiagnostics(
        time=float(state.time.item() if hasattr(state.time, 'item') else state.time),
        max_velocity=float(max_velocity.item()),
        cfl_number=float(cfl_number.item()),
        max_nonlinear=float(max_nonlinear.item()),
        energy_highk=float(energy_highk_fraction.item()),
        critical_balance_ratio=cb_ratio_value,  # Already converted to float and validated
        energy_total=float(energy_total_physical),  # Use physics.energy() for consistency
    )


@partial(jax.jit, static_argnames=['padding_factor'])
def spectral_pad_and_ifft(
    field_fourier: Array,
    padding_factor: int = 2,
) -> Array:
    """Zero-pad a Fourier field by padding_factor in each direction and return it in real space.

    Zero-padding is ideal sinc interpolation, exact on the fine grid points for a
    band-limited field. Values are rescaled by padding_factor³ so the field keeps its
    amplitude. Output is [Nz·p, Ny·p, Nx·p]: p³ times the memory and FFT cost.

    Raises:
        ValueError: Nx, Ny or Nz < 4.
    """
    Nz, Ny, Nx_half = field_fourier.shape
    Nx = (Nx_half - 1) * 2  # Original Nx from rfft format

    if Nx < 4 or Ny < 4 or Nz < 4:
        raise ValueError(
            f"Grid too small for spectral padding: Nx={Nx}, Ny={Ny}, Nz={Nz}. "
            f"Minimum size is 4 in each dimension."
        )

    Nz_pad = Nz * padding_factor
    Ny_pad = Ny * padding_factor
    Nx_pad = Nx * padding_factor
    Nx_pad_half = Nx_pad // 2 + 1

    field_padded = jnp.zeros((Nz_pad, Ny_pad, Nx_pad_half), dtype=complex)

    # Copy the four (±kz, ±ky) blocks; kx is non-negative and needs no wraparound.
    ky_pos = Ny // 2 + 1  # Number of positive ky frequencies
    ky_neg = Ny - ky_pos  # Number of negative ky frequencies

    kz_pos = Nz // 2 + 1  # Number of positive kz frequencies
    kz_neg = Nz - kz_pos  # Number of negative kz frequencies

    field_padded = field_padded.at[:kz_pos, :ky_pos, :Nx_half].set(
        field_fourier[:kz_pos, :ky_pos, :]
    )

    if ky_neg > 0:
        field_padded = field_padded.at[:kz_pos, -ky_neg:, :Nx_half].set(
            field_fourier[:kz_pos, -ky_neg:, :]
        )

    if kz_neg > 0:
        field_padded = field_padded.at[-kz_neg:, :ky_pos, :Nx_half].set(
            field_fourier[-kz_neg:, :ky_pos, :]
        )

    if kz_neg > 0 and ky_neg > 0:
        field_padded = field_padded.at[-kz_neg:, -ky_neg:, :Nx_half].set(
            field_fourier[-kz_neg:, -ky_neg:, :]
        )

    # irfftn divides by N_pad, not N, so rescale by padding_factor³ = N_pad/N.
    # Copied modes keep their Hermitian symmetry. The kx Nyquist plane becomes interior
    # and counts twice, so it must be zero, as it is in a dealiased field.
    field_real_fine = jnp.fft.irfftn(field_padded, s=(Nz_pad, Ny_pad, Nx_pad))
    field_real_fine = field_real_fine * (padding_factor ** 3)

    return field_real_fine


@partial(jax.jit, static_argnames=['padding_factor'])
def interpolate_on_fine_grid(
    field_fine: Array,
    position: Array,
    Lx: float,
    Ly: float,
    Lz: float,
    padding_factor: int = 2,
) -> Array:
    """Trilinear interpolation of a spectral_pad_and_ifft field at a physical position [x, y, z].

    Periodic in all three directions. The error is O(h²/padding_factor²), h the coarse
    spacing: not spectral, but far better than trilinear on the coarse grid.
    padding_factor must match field_fine.
    """
    Nz_fine, Ny_fine, Nx_fine = field_fine.shape

    ix_float = (position[0] % Lx) / Lx * Nx_fine
    iy_float = (position[1] % Ly) / Ly * Ny_fine
    iz_float = (position[2] % Lz) / Lz * Nz_fine

    ix0 = jnp.floor(ix_float).astype(int) % Nx_fine
    iy0 = jnp.floor(iy_float).astype(int) % Ny_fine
    iz0 = jnp.floor(iz_float).astype(int) % Nz_fine

    ix1 = (ix0 + 1) % Nx_fine
    iy1 = (iy0 + 1) % Ny_fine
    iz1 = (iz0 + 1) % Nz_fine

    dx = ix_float - jnp.floor(ix_float)
    dy = iy_float - jnp.floor(iy_float)
    dz = iz_float - jnp.floor(iz_float)

    c000 = field_fine[iz0, iy0, ix0] * (1 - dx) * (1 - dy) * (1 - dz)
    c001 = field_fine[iz0, iy0, ix1] * dx * (1 - dy) * (1 - dz)
    c010 = field_fine[iz0, iy1, ix0] * (1 - dx) * dy * (1 - dz)
    c011 = field_fine[iz0, iy1, ix1] * dx * dy * (1 - dz)
    c100 = field_fine[iz1, iy0, ix0] * (1 - dx) * (1 - dy) * dz
    c101 = field_fine[iz1, iy0, ix1] * dx * (1 - dy) * dz
    c110 = field_fine[iz1, iy1, ix0] * (1 - dx) * dy * dz
    c111 = field_fine[iz1, iy1, ix1] * dx * dy * dz

    return c000 + c001 + c010 + c011 + c100 + c101 + c110 + c111


def compute_magnetic_field_components(
    state: KRMHDState,
    padding_factor: int = 2,
) -> Dict[str, Array]:
    """Return {'Bx', 'By', 'Bz'} on the padded fine grid, each [Nz·p, Ny·p, Nx·p].

    B = B₀ẑ + B⊥ with B⊥ = ẑ × ∇Ψ = (-∂yΨ, ∂xΨ, 0), Ψ = (z⁺ - z⁻)/2, so that
    B⊥·∇⊥f = {Ψ, f} and ∇∥ = ∂z + {Ψ, ·} as in the Elsasser and Hermite RHS
    (Issue #159). Bz = B₀ = 1 exactly: δB∥ is not evolved here. It is a derived
    diagnostic of the Λ± Hermite hierarchies (thesis; dne_dbpar.cu in the original
    GANDALF), not yet implemented, and O(ε) in the RMHD ordering.

    Memory: 3·p³ × the base grid, about 3.1 GB at 256³ with p = 2.
    """
    grid = state.grid

    Psi = (state.z_plus - state.z_minus) / 2.0

    # B⊥ = ẑ × ∇Ψ: this sign matches ∇∥ = ∂z + {Ψ, ·} (Issue #159)
    Bx_fourier = -derivative_y(Psi, grid.ky)
    By_fourier = derivative_x(Psi, grid.kx)

    Bx_fine = spectral_pad_and_ifft(Bx_fourier, padding_factor)
    By_fine = spectral_pad_and_ifft(By_fourier, padding_factor)

    # δB∥ is not evolved: Bz = B₀
    Bz_fine = jnp.ones_like(Bx_fine)  # B₀ = 1 in code units

    return {
        'Bx': Bx_fine,
        'By': By_fine,
        'Bz': Bz_fine,
    }


def _follow_field_line_from_B(
    B_components: Dict[str, Array],
    grid: 'SpectralGrid3D',
    x0: float,
    y0: float,
    dz: Optional[float] = None,
    padding_factor: int = 2,
) -> Array:
    """Integrate one field line through precomputed B components; see follow_field_line."""
    if dz is None:
        dz = grid.Lz / (10 * grid.Nz)

    Bx_fine = B_components['Bx']
    By_fine = B_components['By']
    Bz_fine = B_components['Bz']

    trajectory_list = []

    pos = jnp.array([x0, y0, -grid.Lz / 2])
    trajectory_list.append(pos.copy())

    # Python loop: the number of steps is not known in advance (FIELD_LINE_SAFETY_FACTOR).
    n_steps_max = int(jnp.ceil(grid.Lz / dz)) * FIELD_LINE_SAFETY_FACTOR

    for step in range(n_steps_max):
        if pos[2] >= grid.Lz / 2:
            break

        Bx = interpolate_on_fine_grid(Bx_fine, pos, grid.Lx, grid.Ly, grid.Lz, padding_factor)
        By = interpolate_on_fine_grid(By_fine, pos, grid.Lx, grid.Ly, grid.Lz, padding_factor)
        Bz = interpolate_on_fine_grid(Bz_fine, pos, grid.Lx, grid.Ly, grid.Lz, padding_factor)

        B = jnp.array([Bx, By, Bz])
        B_magnitude = jnp.linalg.norm(B)

        # b̂ = ẑ at magnetic nulls
        b_hat = jnp.where(
            B_magnitude > B_MAGNITUDE_MIN,
            B / B_magnitude,
            jnp.array([0.0, 0.0, 1.0])  # Default to z-direction
        )

        pos_half = pos + 0.5 * dz * b_hat

        pos_half = pos_half.at[0].set(pos_half[0] % grid.Lx)
        pos_half = pos_half.at[1].set(pos_half[1] % grid.Ly)

        Bx_half = interpolate_on_fine_grid(Bx_fine, pos_half, grid.Lx, grid.Ly, grid.Lz, padding_factor)
        By_half = interpolate_on_fine_grid(By_fine, pos_half, grid.Lx, grid.Ly, grid.Lz, padding_factor)
        Bz_half = interpolate_on_fine_grid(Bz_fine, pos_half, grid.Lx, grid.Ly, grid.Lz, padding_factor)

        B_half = jnp.array([Bx_half, By_half, Bz_half])
        B_half_magnitude = jnp.linalg.norm(B_half)

        b_hat_half = jnp.where(
            B_half_magnitude > B_MAGNITUDE_MIN,
            B_half / B_half_magnitude,
            jnp.array([0.0, 0.0, 1.0])  # Default to z-direction
        )

        pos_new = pos + dz * b_hat_half

        pos_new = pos_new.at[0].set(pos_new[0] % grid.Lx)
        pos_new = pos_new.at[1].set(pos_new[1] % grid.Ly)

        pos = pos_new
        trajectory_list.append(pos.copy())

    if pos[2] < grid.Lz / 2:
        warnings.warn(
            f"Field line integration incomplete: stopped at z={float(pos[2]):.3f} "
            f"< z_max={grid.Lz/2:.3f} after {n_steps_max} steps. "
            f"Field line likely spiraling due to locally small Bz (nearly horizontal b̂). "
            f"Consider: (1) decreasing dz, (2) increasing safety margin, "
            f"or (3) using adaptive step size ds = dz / max(|b̂_z|, 0.1).",
            RuntimeWarning,
            stacklevel=2
        )

    trajectory = jnp.array(trajectory_list)

    return trajectory


def follow_field_line(
    state: KRMHDState,
    x0: float,
    y0: float,
    dz: Optional[float] = None,
    padding_factor: int = 2,
) -> Array:
    """Trace the field line dr/ds = b̂ = B/|B| from (x0, y0, -Lz/2) to z = Lz/2.

    Returns the [n_steps, 3] trajectory of (x, y, z), periodic in x and y. RK2 midpoint
    steps of fixed arc length dz (default Lz/(10·Nz)) along b̂, with B interpolated on
    the padded grid (compute_magnetic_field_components). Where |B| < B_MAGNITUDE_MIN,
    b̂ = ẑ. Wandering is δr⊥ ~ ε·Lz, ε ~ δB⊥/B₀.

    z advances dz·b̂_z per step, so where |B⊥| is not small against Bz the line needs
    more steps. The loop stops at FIELD_LINE_SAFETY_FACTOR·Lz/dz steps and warns if
    z_max was not reached; then lower dz or step adaptively, ds = dz/max(|b̂_z|, 0.1).

    A Python loop, not jitted (a jax.lax.scan rewrite is Issue #61). B is computed per
    call: for many lines from one state, plot_field_lines computes it once.
    """
    B_components = compute_magnetic_field_components(state, padding_factor)

    return _follow_field_line_from_B(
        B_components, state.grid, x0, y0, dz, padding_factor
    )


@dataclass
class EnergyHistory:
    """Time series of physics.energy (magnetic, kinetic, total) for E(t) checks.

    Inviscid runs keep E_total constant; resistive runs decay; selective decay raises
    E_magnetic/E_kinetic.
    """
    times: List[float] = field(default_factory=list)
    E_magnetic: List[float] = field(default_factory=list)
    E_kinetic: List[float] = field(default_factory=list)
    E_total: List[float] = field(default_factory=list)

    def append(self, state: KRMHDState) -> None:
        """Record state.time and physics.energy(state)."""
        energies = compute_energy(state)
        self.times.append(state.time)
        self.E_magnetic.append(energies['magnetic'])
        self.E_kinetic.append(energies['kinetic'])
        self.E_total.append(energies['total'])


def plot_state(
    state: KRMHDState,
    z_slice: int = 0,
    figsize: Tuple[float, float] = (12, 5),
    filename: Optional[str] = None,
    show: bool = True,
) -> None:
    """Plot real-space φ and A∥ in the z-plane of index z_slice.

    Like every plot_* function, it saves to filename if given and shows the figure if show.
    """
    grid = state.grid

    phi = (state.z_plus + state.z_minus) / 2.0
    A_parallel = (state.z_plus - state.z_minus) / 2.0

    phi_slice_fourier = phi[z_slice, :, :]
    A_slice_fourier = A_parallel[z_slice, :, :]

    # rfftn_inverse is 3D: add a unit z axis
    phi_slice_3d = phi_slice_fourier[jnp.newaxis, :, :]
    A_slice_3d = A_slice_fourier[jnp.newaxis, :, :]

    phi_real = rfftn_inverse(phi_slice_3d, 1, grid.Ny, grid.Nx)[0, :, :]
    A_real = rfftn_inverse(A_slice_3d, 1, grid.Ny, grid.Nx)[0, :, :]

    x = np.linspace(0, grid.Lx, grid.Nx, endpoint=False)
    y = np.linspace(0, grid.Ly, grid.Ny, endpoint=False)
    X, Y = np.meshgrid(x, y)

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    im1 = axes[0].pcolormesh(X, Y, phi_real, shading='auto', cmap='RdBu_r')
    axes[0].set_xlabel('x / Lx')
    axes[0].set_ylabel('y / Ly')
    axes[0].set_title(f'φ (stream function) at z={z_slice}')
    axes[0].set_aspect('equal')
    plt.colorbar(im1, ax=axes[0], label='φ')

    im2 = axes[1].pcolormesh(X, Y, A_real, shading='auto', cmap='RdBu_r')
    axes[1].set_xlabel('x / Lx')
    axes[1].set_ylabel('y / Ly')
    axes[1].set_title(f'A∥ (parallel vector potential) at z={z_slice}')
    axes[1].set_aspect('equal')
    plt.colorbar(im2, ax=axes[1], label='A∥')

    plt.suptitle(f'KRMHD State at t = {state.time:.3f}', fontsize=14)
    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')

    if show:
        plt.show()
        plt.close()  # Close figure after showing to prevent memory leak
    else:
        plt.close()


def plot_energy_history(
    history: EnergyHistory,
    figsize: Tuple[float, float] = (10, 6),
    log_scale: bool = False,
    filename: Optional[str] = None,
    show: bool = True,
) -> None:
    """Plot E_magnetic, E_kinetic and E_total against time."""
    times = np.array(history.times)
    E_mag = np.array(history.E_magnetic)
    E_kin = np.array(history.E_kinetic)
    E_tot = np.array(history.E_total)

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(times, E_mag, 'b-', label='Magnetic', linewidth=2)
    ax.plot(times, E_kin, 'r-', label='Kinetic', linewidth=2)
    ax.plot(times, E_tot, 'k--', label='Total', linewidth=2)

    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Energy', fontsize=12)
    ax.set_title('Energy Evolution', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    if log_scale:
        ax.set_yscale('log')

    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')

    if show:
        plt.show()
        plt.close()  # Close figure after showing to prevent memory leak
    else:
        plt.close()


def plot_energy_spectrum(
    k: Array,
    E_k: Array,
    spectrum_type: str = '1D',
    reference_slope: Optional[float] = None,
    figsize: Tuple[float, float] = (8, 6),
    filename: Optional[str] = None,
    show: bool = True,
) -> None:
    """Plot E(k) on log-log axes, dropping k ≤ 0 or E ≤ 0.

    reference_slope draws k^slope through the middle point of the spectrum.
    spectrum_type only labels the axes.
    """
    k = np.array(k)
    E_k = np.array(E_k)

    valid = (k > 0) & (E_k > 0)
    k = k[valid]
    E_k = E_k[valid]

    fig, ax = plt.subplots(figsize=figsize)

    ax.loglog(k, E_k, 'b-', linewidth=2, label=f'E({spectrum_type})')

    if reference_slope is not None:
        k_ref = k[len(k) // 2]
        E_ref = E_k[len(E_k) // 2]

        k_line = np.logspace(np.log10(k.min()), np.log10(k.max()), 100)
        E_line = E_ref * (k_line / k_ref)**reference_slope

        ax.loglog(k_line, E_line, 'k--', linewidth=1.5,
                 label=f'k^({reference_slope:.2f})')

    ax.set_xlabel(f'k ({spectrum_type})', fontsize=12)
    ax.set_ylabel('E(k)', fontsize=12)
    ax.set_title(f'Energy Spectrum: {spectrum_type}', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')

    if show:
        plt.show()
        plt.close()  # Close figure after showing to prevent memory leak
    else:
        plt.close()


def plot_field_lines(
    state: KRMHDState,
    n_lines: int = 10,
    padding_factor: int = 2,
    figsize: Tuple[float, float] = (14, 5),
    filename: Optional[str] = None,
    show: bool = True,
) -> None:
    """Trace n_lines field lines and plot them in 3D and as an (x, y) projection.

    Start points are evenly spaced along the diagonal. B is computed once and reused for all lines.
    """
    grid = state.grid

    x_starts = np.linspace(0, grid.Lx, n_lines, endpoint=False)
    y_starts = np.linspace(0, grid.Ly, n_lines, endpoint=False)

    fig = plt.figure(figsize=figsize)
    ax3d = fig.add_subplot(121, projection='3d')
    ax2d = fig.add_subplot(122)

    B_components = compute_magnetic_field_components(state, padding_factor)

    for i in range(n_lines):
        x0 = x_starts[i]
        y0 = y_starts[i]

        trajectory = _follow_field_line_from_B(
            B_components, state.grid, x0, y0, padding_factor=padding_factor
        )

        traj_np = np.array(trajectory)
        x_traj = traj_np[:, 0]
        y_traj = traj_np[:, 1]
        z_traj = traj_np[:, 2]

        ax3d.plot(x_traj, y_traj, z_traj, alpha=0.7, linewidth=1)

        ax2d.plot(x_traj, y_traj, alpha=0.7, linewidth=1)

    ax3d.set_xlabel('x')
    ax3d.set_ylabel('y')
    ax3d.set_zlabel('z')
    ax3d.set_title('Field Line Trajectories (3D)')
    ax3d.set_xlim(0, grid.Lx)
    ax3d.set_ylim(0, grid.Ly)
    ax3d.set_zlim(-grid.Lz/2, grid.Lz/2)

    ax2d.set_xlabel('x')
    ax2d.set_ylabel('y')
    ax2d.set_title('Field Line Wandering (x-y projection)')
    ax2d.set_xlim(0, grid.Lx)
    ax2d.set_ylim(0, grid.Ly)
    ax2d.set_aspect('equal')
    ax2d.grid(True, alpha=0.3)

    plt.suptitle(f'Magnetic Field Lines at t = {state.time:.3f}', fontsize=14)
    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')

    if show:
        plt.show()
        plt.close()
    else:
        plt.close()


def plot_parallel_spectrum_comparison(
    state: KRMHDState,
    padding_factor: int = 2,
    figsize: Tuple[float, float] = (12, 5),
    filename: Optional[str] = None,
    show: bool = True,
) -> None:
    """Placeholder comparison of E(kz) with the field-line E(k∥).

    The field-line k∥ spectrum is not implemented, so both panels show E(kz).
    """
    grid = state.grid

    kz, E_kz = energy_spectrum_parallel(state)  # This is actually E(kz)

    # TODO: field-line k∥ spectrum; E(kz) stands in for it
    k_parallel = kz
    E_parallel = E_kz

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    kz = np.array(kz)
    E_kz = np.array(E_kz)
    k_parallel = np.array(k_parallel)
    E_parallel = np.array(E_parallel)

    valid_kz = (kz > 0) & (E_kz > 0)
    valid_kpar = (k_parallel > 0) & (E_parallel > 0)

    axes[0].semilogy(kz[valid_kz], E_kz[valid_kz], 'b-', linewidth=2)
    axes[0].set_xlabel('kz', fontsize=12)
    axes[0].set_ylabel('E(kz)', fontsize=12)
    axes[0].set_title('Simple kz Spectrum', fontsize=13)
    axes[0].grid(True, alpha=0.3)

    axes[1].semilogy(k_parallel[valid_kpar], E_parallel[valid_kpar], 'r-', linewidth=2)
    axes[1].set_xlabel('k∥ (field-line)', fontsize=12)
    axes[1].set_ylabel('E(k∥)', fontsize=12)
    axes[1].set_title('True Field-Line k∥ Spectrum', fontsize=13)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(f'Parallel Spectrum Comparison at t = {state.time:.3f}', fontsize=14)
    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')

    if show:
        plt.show()
        plt.close()
    else:
        plt.close()


def hermite_flux(state: KRMHDState) -> Array:
    """Per-mode Hermite free-energy flux from moment m to m+1, shape [Nz, Ny, Nx//2+1, M].

        F_{m+½,k} = √βᵢ · pₘ · √((m+1)/2) · Re[gₘ*(k) · (∇∥gₘ₊₁)(k)]

    with ∇∥ = ∂z + {Ψ, ·}, Ψ = (z⁺ - z⁻)/2, p₀ = 1 - 1/Λ and pₘ = 1 for m ≥ 1.
    Positive F is phase mixing (towards higher m), negative is unmixing.

    physics.g_rhs couples moments m and m+1 through √βᵢ·√((m+1)/2)·∇∥, with the
    (1 - 1/Λ) factor on the g₁ ← g₀ link. The free energy
    W = ½[(1 - 1/Λ)|g₀|² + Σ_{m≥1} |gₘ|²] then obeys, per moment,

        d/dt ½pₘ⟨|gₘ|²⟩ = F_{m-½} - F_{m+½} + (advection, dissipation)

    with F_{m+½} = Σₖ w_k F_{m+½,k}, w_k the rfft mode weights (2 for kx > 0 off
    Nyquist, else 1); the returned values are not weighted. The {Φ, ·} advection
    integrates to zero over the box.

    The flux does not depend on the closure. Under closure="symmetric" the last
    moment's budget holds with p_M = √M/(√M + √(M+1)) (hermite_free_energy):
    d/dt ½p_M⟨|g_M|²⟩ = F_{M-½}, since p_M times the g_M ← g_(M-1) coupling
    √(M/2) + √((M+1)/2) is √(M/2). No link coefficient involves p_M.

    Both parts of ∇∥ are needed. The ∂z part alone gives -k_z·Im[gₘ₊₁·gₘ*]. The
    {Ψ, ·} part carries the transfer along the perturbed field and is comparable to
    the backward flux once the turbulence is not weak (Issue #159). The bracket is
    mapped over moments with jax.lax.map, one Poisson bracket per transition: a
    jax.vmap would batch the inverse FFTs past 2³¹ entries (Issue #219).

    References: thesis §2.5.3, Eq. 2.30; Schekochihin et al. (2016) JPP 82:905820212;
    Adkins & Schekochihin (2018) JPP 84:905840107.
    """
    grid = state.grid
    M = state.M  # Number of moments (g has shape [..., M+1])

    g_m = state.g[:, :, :, :-1]        # Shape: [Nz, Ny, Nx//2+1, M]
    g_m_plus_1 = state.g[:, :, :, 1:]  # Shape: [Nz, Ny, Nx//2+1, M]

    # ∇∥gₘ₊₁ = ∂z gₘ₊₁ + {Ψ, gₘ₊₁}
    psi = (state.z_plus - state.z_minus) / 2.0
    k_parallel = grid.kz[:, jnp.newaxis, jnp.newaxis, jnp.newaxis]
    grad_z = 1j * k_parallel * g_m_plus_1
    bracket_psi = jnp.moveaxis(
        jax.lax.map(
            lambda h: poisson_bracket_3d(
                psi, h, grid.kx, grid.ky, grid.Nz, grid.Ny, grid.Nx, grid.dealias_mask
            ),
            jnp.moveaxis(g_m_plus_1, -1, 0),
        ),
        0,
        -1,
    )
    grad_par = grad_z + bracket_psi

    # Link coefficient √βᵢ·pₘ·√((m+1)/2), with p₀ = 1 - 1/Λ, pₘ = 1 (m ≥ 1)
    m_indices = jnp.arange(M)
    p_m = jnp.where(m_indices == 0, 1.0 - 1.0 / state.Lambda, 1.0)
    coupling = jnp.sqrt(state.beta_i) * p_m * jnp.sqrt((m_indices + 1) / 2.0)

    flux = coupling * jnp.real(jnp.conj(g_m) * grad_par)  # [Nz, Ny, Nx//2+1, M]

    return flux


def _compute_rfft_weighted_energy(
    field_squared: Array,
    mask: Optional[Array],
    grid: SpectralGrid3D,
    sum_axes: tuple,
) -> Array:
    """Sum field_squared over sum_axes and the kx axis (axis 2) with rfft mode weights.

    kx = 0 and the even-Nx Nyquist plane count once, other kx twice. mask, if given,
    multiplies field_squared first. sum_axes must not include axis 2.
    """
    if mask is not None:
        field_squared = field_squared * mask

    kx_axis = 2

    assert field_squared.ndim >= 3, \
        f"Expected at least 3D array for rfft weighting, got {field_squared.ndim}D"

    energy_kx0 = jnp.sum(
        jnp.take(field_squared, 0, axis=kx_axis),
        axis=sum_axes
    )

    if grid.Nx % 2 == 0:
        energy_kx_nyquist = jnp.sum(
            jnp.take(field_squared, -1, axis=kx_axis),
            axis=sum_axes
        )

        slices = [slice(None)] * field_squared.ndim
        slices[kx_axis] = slice(1, -1)
        field_squared_middle = field_squared[tuple(slices)]

        sum_axes_with_kx = tuple(ax if ax < kx_axis else ax for ax in sum_axes) + (kx_axis,)
        energy_kx_pos = jnp.sum(field_squared_middle, axis=sum_axes_with_kx)

        energy = energy_kx0 + 2.0 * energy_kx_pos + energy_kx_nyquist
    else:
        slices = [slice(None)] * field_squared.ndim
        slices[kx_axis] = slice(1, None)
        field_squared_pos = field_squared[tuple(slices)]

        sum_axes_with_kx = tuple(ax if ax < kx_axis else ax for ax in sum_axes) + (kx_axis,)
        energy_kx_pos = jnp.sum(field_squared_pos, axis=sum_axes_with_kx)

        energy = energy_kx0 + 2.0 * energy_kx_pos

    return energy


def hermite_moment_energy(state: KRMHDState, account_for_rfft: bool = True) -> Array:
    """Per-moment Hermite spectrum Eₘ = Σₖ |gₘ,ₖ|², shape [M+1].

    This is not the conserved free energy. For finite Λ, T[1,0] carries the (1 - 1/Λ)
    factor, so Σₘ Eₘ is not conserved by streaming; use hermite_free_energy for
    budgets. account_for_rfft=False skips the rfft weights (see
    _compute_rfft_weighted_energy). A converged truncation has E_M ≪ E_0.
    """
    M = state.M
    g = state.g  # Shape: [Nz, Ny, Nx//2+1, M+1]
    grid = state.grid

    g_squared = jnp.abs(g) ** 2  # Shape: [Nz, Ny, Nx//2+1, M+1]

    if account_for_rfft:
        energy = _compute_rfft_weighted_energy(
            g_squared,
            mask=None,  # No mask - sum all modes
            grid=grid,
            sum_axes=(0, 1),  # Sum over z, y (keep moment axis)
        )
    else:
        energy = jnp.sum(g_squared, axis=(0, 1, 2))  # Shape: [M+1]

    return energy


def hermite_free_energy(
    state: KRMHDState,
    account_for_rfft: bool = True,
    closure: str = "zero",
) -> float:
    """Λ-weighted Hermite free energy W = Σₘ wₘ Σₖ |gₘ,ₖ|², the hierarchy's quadratic invariant.

    Weights (hermite.free_energy_weights):

        w₀ = 1 - 1/Λ,    wₘ = 1  for 1 ≤ m < M,
        w_M = 1                          closure = "zero"
        w_M = √M / (√M + √(M+1))         closure = "symmetric"

    W is exactly conserved by the inviscid, collisionless dynamics when `closure`
    matches the one the state is evolved with (gandalf_step / krmhd_rhs `closure`, or
    config.physics.closure). The state does not record its closure.

    Derivation (detailed balance). Parallel streaming is

        dgₘ/dt = -i·√βᵢ·k∥·Σₙ T[m,n]·gₙ

    with the tridiagonal T of hermite.compute_streaming_matrix(M, Λ, closure):

        T[0,1] = √(1/2),  T[1,0] = (1 - 1/Λ)/√2,  T[1,2] = 1,
        T[m,m+1] = √((m+1)/2),  T[m,m-1] = √(m/2)   (m ≥ 2),

    and, for closure = "symmetric" (g_(M+1) = g_(M-1)), T[M,M-1] = √(M/2) + √((M+1)/2).

    d/dt Σₘ wₘ|gₘ|² = 0 for all g and k∥ requires wₘ·T[m,n] = wₙ·T[n,m]. Under the
    zero closure the only asymmetric pair is (0,1):

        w₀·√(1/2) = w₁·(1 - 1/Λ)/√2   ⇒   w₀ = (1 - 1/Λ)·w₁

    The symmetric closure also makes (M-1, M) asymmetric:

        w_(M-1)·√(M/2) = w_M·[√(M/2) + √((M+1)/2)]
            ⇒   w_M = √M / (√M + √(M+1))  ≈ 1/2.

    {Φ, gₘ} conserves each Σₖ|gₘ|², and {Ψ, ·} carries the same moment couplings as
    ∂z (closure included), so W is an invariant of the full nonlinear hierarchy.
    Collisions and resistivity give dW/dt ≤ 0.

    Special cases: Λ → ∞ gives w₀ → 1, the unweighted sum. Λ = 1 gives w₀ = 0 and g₀
    decouples (T[1,0] = 0). Λ = -1 gives w₀ = 2, the thesis-standard α = 1 case
    (α = -1/Λ, docs/HERMITE_CASCADE_INVESTIGATION.md): α = 1 budgets weight m = 0 by 2.

    Positivity: for 0 < Λ < 1, w₀ < 0 and W is indefinite, but
    hermite.compute_streaming_eigensystem rejects that range (complex eigenvalues).
    For Λ > 1 or Λ < 0, W is positive definite; at Λ = 1 it is semi-definite.
    w_M > 0 for both closures.

    M = 0 gives W = w₀·E₀; M = 1 has only the zero closure, W = w₀·E₀ + E₁.

    Raises:
        ValueError: unknown closure, or closure = "symmetric" with M < 2
            (hermite.validate_closure).
    """
    weights = free_energy_weights(state.M, state.Lambda, closure)
    E_m = hermite_moment_energy(state, account_for_rfft)
    # Zero closure: tail weights are exactly 1 and w₀ a Python float, so this is
    # bit-identical to w₀·E₀ + Σₘ≥₁ Eₘ (pre-#164). E_m[1:] is empty for M = 0.
    w0 = float(weights[0])
    w_tail = jnp.asarray(weights[1:], dtype=E_m.dtype)
    return float(w0 * E_m[0] + jnp.sum(w_tail * E_m[1:]))


def phase_mixing_energy(state: KRMHDState, m: int, account_for_rfft: bool = True) -> float:
    """Σₖ |gₘ,ₖ|² over the modes whose hermite_flux F_{m+½,k} > 0 (phase mixing, m → m+1).

    With phase_unmixing_energy it splits Eₘ; modes with zero flux are in neither.
    Each call computes hermite_flux in full.

    Raises:
        ValueError: m >= M.
    """
    if m >= state.M:
        raise ValueError(f"Moment index m={m} must be < M={state.M}")

    flux = hermite_flux(state)  # Shape: [Nz, Ny, Nx//2+1, M]
    flux_m = flux[:, :, :, m]   # Shape: [Nz, Ny, Nx//2+1]

    mixing_mask = flux_m > 0.0  # Boolean mask: [Nz, Ny, Nx//2+1]

    g_m = state.g[:, :, :, m]  # Shape: [Nz, Ny, Nx//2+1]
    g_m_squared = jnp.abs(g_m) ** 2

    if account_for_rfft:
        g_m_squared_4d = g_m_squared[:, :, :, jnp.newaxis]
        mixing_mask_4d = mixing_mask[:, :, :, jnp.newaxis]

        energy_array = _compute_rfft_weighted_energy(
            g_m_squared_4d,
            mask=mixing_mask_4d,
            grid=state.grid,
            sum_axes=(0, 1),  # Sum over z, y (keep dummy moment axis)
        )
        E_mixing = float(energy_array[0])
    else:
        E_mixing = float(jnp.sum(g_m_squared * mixing_mask))

    return E_mixing


def phase_unmixing_energy(state: KRMHDState, m: int, account_for_rfft: bool = True) -> float:
    """Σₖ |gₘ,ₖ|² over the modes with hermite_flux F_{m+½,k} < 0 (unmixing, m+1 → m).

    Unmixing comes from nonlinear advection and the plasma echo (Schekochihin et al.
    2016; Adkins & Schekochihin 2018); in steady state it balances phase mixing.
    See phase_mixing_energy.

    Raises:
        ValueError: m >= M.
    """
    if m >= state.M:
        raise ValueError(f"Moment index m={m} must be < M={state.M}")

    flux = hermite_flux(state)  # Shape: [Nz, Ny, Nx//2+1, M]
    flux_m = flux[:, :, :, m]   # Shape: [Nz, Ny, Nx//2+1]

    unmixing_mask = flux_m < 0.0  # Boolean mask: [Nz, Ny, Nx//2+1]

    g_m = state.g[:, :, :, m]  # Shape: [Nz, Ny, Nx//2+1]
    g_m_squared = jnp.abs(g_m) ** 2

    if account_for_rfft:
        g_m_squared_4d = g_m_squared[:, :, :, jnp.newaxis]
        unmixing_mask_4d = unmixing_mask[:, :, :, jnp.newaxis]

        energy_array = _compute_rfft_weighted_energy(
            g_m_squared_4d,
            mask=unmixing_mask_4d,
            grid=state.grid,
            sum_axes=(0, 1),  # Sum over z, y (keep dummy moment axis)
        )
        E_unmixing = float(energy_array[0])
    else:
        E_unmixing = float(jnp.sum(g_m_squared * unmixing_mask))

    return E_unmixing
