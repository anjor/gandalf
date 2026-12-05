"""
Diagnostic functions for KRMHD simulations.

This module provides tools for analyzing and visualizing KRMHD turbulence:
- Energy spectra: E(k), E(k⊥), E(k∥)
- Energy history tracking: E(t) for all components
- State visualization: 2D slices of fields

All spectrum calculations use Parseval's theorem and properly account for:
- rfft storage (only positive kx frequencies)
- Reality condition for real fields
- Shell averaging for isotropic spectra

Example usage:
    >>> from krmhd import initialize_random_spectrum, gandalf_step, EnergyHistory
    >>> from krmhd.diagnostics import energy_spectrum_1d, plot_state
    >>>
    >>> # Initialize and evolve
    >>> state = initialize_random_spectrum(grid, M=20, alpha=5/3)
    >>> history = EnergyHistory()
    >>> for i in range(100):
    ...     history.append(state)
    ...     state = gandalf_step(state, dt=0.01, eta=0.01, v_A=1.0)
    >>>
    >>> # Analyze results
    >>> k, E_k = energy_spectrum_1d(state)
    >>> plot_energy_history(history)
    >>> plot_state(state)

Physics context:
    Energy spectra characterize turbulent cascades:
    - k^(-5/3): Kolmogorov spectrum (isotropic 3D turbulence)
    - k^(-3/2): Kraichnan spectrum (2D turbulence)
    - k⊥ cascade dominates in RMHD due to strong guide field
    - k∥ structure from Alfvén wave propagation

Note on Parseval's Theorem Accuracy:
    All spectrum functions satisfy Parseval's theorem: ∫ E(k)dk ≈ E_total

    Typical accuracy: ~10% relative error for default binning (32 bins).

    This error comes from BINNING DISCRETIZATION, not implementation bugs:
    1. Discrete shell averaging introduces artifacts when assigning modes to bins
    2. Coarse k-space sampling (32 bins for 64³ grid) causes integration error
    3. Edge effects at high-k near the Nyquist frequency

    The underlying physics and DFT normalization are correct. Using finer binning
    (n_bins=64 or 128) reduces error to ~1-2%, at the cost of increased computation.

    To verify energy conservation for any spectrum type:
        k, E_k = energy_spectrum_1d(state)
        dk = k[1] - k[0]
        E_from_spectrum = jnp.sum(E_k) * dk
        E_total = state.grid.energy(state)
        rel_error = abs(E_from_spectrum - E_total) / E_total
        # Expect rel_error < 0.1 for 32 bins, < 0.02 for 64 bins

References:
    - Boldyrev (2006) PRL 96:115002 - RMHD turbulence theory
    - Schekochihin et al. (2009) ApJS 182:310 - Kinetic cascades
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
from matplotlib.colors import LogNorm
import numpy as np

from krmhd.hermite import free_energy_weights
from krmhd.physics import KRMHDState, energy as compute_energy, poisson_bracket_3d
from krmhd.spectral import (
    SpectralGrid3D,
    rfftn_inverse,
    derivative_x,
    derivative_y,
)


# =============================================================================
# Constants for Field Line Following
# =============================================================================

# Minimum magnetic field magnitude for direction calculation
# Below this, default to z-direction (mean field B₀)
B_MAGNITUDE_MIN = 1e-8

# Safety factor for maximum integration steps
# Multiplicative margin: allows field lines up to N× longer than straight path
# When Bz locally small (due to δB∥ fluctuations), field lines become nearly horizontal
# (b̂_z ≈ 0), causing slow z-progress. Arc length can be >> Lz in such regions.
# This is a numerical concern, independent of overall ε ~ δB⊥/B₀ amplitude.
FIELD_LINE_SAFETY_FACTOR = 10


# =============================================================================
# Energy Spectrum Functions
# =============================================================================


@partial(jax.jit, static_argnames=('n_bins',))
# Note: With KRMHDState registered as a pytree, grid dimensions (Nx, Ny, Nz)
# are automatically inferred from aux_data during tracing. Only n_bins needs to
# be explicitly marked as static since it affects array shapes.
def energy_spectrum_1d(
    state: KRMHDState,
    n_bins: Optional[int] = None,
) -> Tuple[Array, Array]:
    """
    Compute 1D spherically-averaged energy spectrum E(k) vs |k|.

    Shell-averages energy over all wavenumbers with the same magnitude
    |k| = √(kx² + ky² + kz²). Useful for isotropic turbulence analysis.

    Now JIT-compiled directly thanks to KRMHDState pytree registration!

    Args:
        state: KRMHD state containing z_plus, z_minus fields
        n_bins: Number of radial bins for spectrum (default: Nx//2)

    Returns:
        Tuple of (k_bins, E_k) where:
        - k_bins: Array of wavenumber magnitudes [n_bins]
        - E_k: Energy per wavenumber bin [n_bins]

    Algorithm:
        1. Compute |k| for each Fourier mode
        2. Bin modes by |k| into shells
        3. Sum energy in each shell (vectorized with segment_sum)
        4. Normalize by bin width and account for rfft doubling

    Properties:
        - Integral ∑E(k)Δk ≈ E_total (Parseval's theorem)
        - E(k) ≥ 0 (energy is non-negative)
        - E(k → ∞) → 0 (energy concentrated at low k)

    Example:
        >>> k, E_k = energy_spectrum_1d(state)
        >>> # Plot on log-log scale
        >>> plt.loglog(k, E_k)
        >>> plt.loglog(k, k**(-5/3), 'k--', label='k^(-5/3)')
        >>> plt.xlabel('|k|')
        >>> plt.ylabel('E(k)')
        >>> plt.legend()

    Physics:
        For isotropic turbulence, E(k) represents the kinetic + magnetic
        energy per unit wavenumber in a spherical shell of radius k.
        The Kolmogorov spectrum E(k) ∝ k^(-5/3) appears in 3D turbulence.

    Performance:
        JIT-compiled with KRMHDState as pytree (eliminates wrapper overhead).
        Segment_sum provides 10-100× speedup vs Python loops.
    """
    # Extract grid info (static arguments inferred from state structure)
    grid = state.grid
    if n_bins is None:
        n_bins = grid.Nx // 2

    # Extract fields and grid arrays
    z_plus = state.z_plus
    z_minus = state.z_minus
    kx = grid.kx
    ky = grid.ky
    kz = grid.kz
    Nx, Ny, Nz = grid.Nx, grid.Ny, grid.Nz

    # Create 3D wavenumber arrays
    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]  # Shape: [1, 1, Nx//2+1]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]  # Shape: [1, Ny, 1]
    kz_3d = kz[:, jnp.newaxis, jnp.newaxis]  # Shape: [Nz, 1, 1]

    # Compute wavenumber magnitude |k|
    k_mag = jnp.sqrt(kx_3d**2 + ky_3d**2 + kz_3d**2)

    # Compute energy density (perpendicular derivatives only for RMHD)
    #
    # Energy formula derivation:
    #   Real-space energy: E = (1/2) ∫ |∇⊥φ|² + |∇⊥A∥|² dx
    #   Parseval's theorem: ∫ |∇⊥f|² dx = ∫ k⊥²|f̂(k)|² dk (in Fourier space)
    #   Spectral energy: E(k) = (1/2) k⊥² (|φ̂(k)|² + |Â∥(k)|²)
    #
    # Why k⊥² only (not full k²):
    #   RMHD energy is in perpendicular gradients/flows only. Parallel gradients
    #   enter through Alfvén propagation but don't contribute to Elsasser energy.
    #   This is correct RMHD physics, not an approximation.
    #
    k_perp_squared = kx_3d**2 + ky_3d**2
    phi = (z_plus + z_minus) / 2.0
    A_parallel = (z_plus - z_minus) / 2.0
    energy_density = 0.5 * k_perp_squared * (jnp.abs(phi)**2 + jnp.abs(A_parallel)**2)

    # Handle rfft doubling for reality condition
    kx_zero = (kx_3d == 0.0)
    kx_nyquist = (kx_3d == kx_3d[0, 0, -1]) if (Nx % 2 == 0) else jnp.zeros_like(kx_3d, dtype=bool)
    kx_middle = ~(kx_zero | kx_nyquist)
    doubling_factor = jnp.where(kx_middle, 2.0, 1.0)
    energy_density = energy_density * doubling_factor

    # Create bins for |k|
    k_max = jnp.sqrt(kx[-1]**2 + ky[Ny//2]**2 + kz[Nz//2]**2)
    k_bins = jnp.linspace(0, k_max, n_bins + 1)
    k_centers = 0.5 * (k_bins[:-1] + k_bins[1:])

    # Bin and sum energy using segment_sum
    k_indices = jnp.digitize(k_mag.flatten(), k_bins) - 1
    k_indices = jnp.clip(k_indices, 0, n_bins - 1)
    energy_flat = energy_density.flatten()
    E_k = segment_sum(energy_flat, k_indices, num_segments=n_bins)

    # Normalize to satisfy Parseval's theorem: ∫ E(k)dk = E_total
    #
    # Two normalization factors:
    # 1. Divide by N_perp = Nx * Ny (NOT Nz * Ny * Nx):
    #    - DFT normalization to match real-space energy
    #    - energy() function uses same N_perp for perpendicular energy
    #    - Ensures Fourier-space energy matches real-space energy
    #
    # 2. Divide by dk (bin width):
    #    - Converts bin sum to spectral density E(k)
    #    - Allows integration: ∫ E(k)dk = Σ E_k * dk ≈ E_total
    #    - Without this, units would be wrong (energy vs energy/wavenumber)
    #
    # Safety: Maximum ensures no division by zero for edge cases (n_bins=1)
    #
    N_perp = Nx * Ny
    dk = jnp.maximum(k_bins[1] - k_bins[0], 1e-10)
    E_k = E_k / (N_perp * dk)

    return k_centers, E_k


@partial(jax.jit, static_argnames=('n_bins',))
def energy_spectrum_perpendicular(
    state: KRMHDState,
    n_bins: Optional[int] = None,
) -> Tuple[Array, Array]:
    """
    Compute perpendicular energy spectrum E(k⊥) vs k⊥ = √(kx² + ky²).

    Sums **total energy** (kinetic + magnetic) over all parallel (k∥ = kz) modes
    for each k⊥. This is the critical diagnostic for RMHD, where perpendicular
    cascade dominates.

    **Note:** This computes E_total(k⊥) = E_kin(k⊥) + E_mag(k⊥). For separate
    kinetic and magnetic contributions, use `energy_spectrum_perpendicular_kinetic()`
    and `energy_spectrum_perpendicular_magnetic()`.

    Now JIT-compiled directly thanks to KRMHDState pytree registration!

    Args:
        state: KRMHD state containing z_plus, z_minus fields
        n_bins: Number of k⊥ bins (default: Nx//2)

    Returns:
        Tuple of (k_perp_bins, E_perp) where:
        - k_perp_bins: Array of k⊥ values [n_bins]
        - E_perp: Energy per k⊥ bin [n_bins]

    Algorithm:
        1. Compute k⊥ = √(kx² + ky²) for each mode
        2. Bin modes by k⊥
        3. Sum energy over all kz for each k⊥ (vectorized with segment_sum)
        4. Account for rfft doubling

    Properties:
        - Integral ∑E(k⊥)Δk⊥ ≈ E_total
        - E(k⊥) shows perpendicular cascade rate
        - Typically steeper than E(k) for anisotropic turbulence

    Example:
        >>> k_perp, E_perp = energy_spectrum_perpendicular(state)
        >>> plt.loglog(k_perp, E_perp)
        >>> plt.xlabel('k_perp')
        >>> plt.ylabel('E(k_perp)')

    Physics:
        RMHD turbulence exhibits anisotropic cascade with k⊥ >> k∥.
        The perpendicular spectrum E(k⊥) captures this dominant cascade.
        Critical balance predicts k∥ ~ k⊥^(2/3) in inertial range.

    Performance:
        JIT-compiled with KRMHDState as pytree (eliminates wrapper overhead).
    """
    grid = state.grid
    if n_bins is None:
        n_bins = grid.Nx // 2

    # Validate n_bins to prevent degenerate bin spacing (dk_perp = 0)
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2 to create valid bins, got {n_bins}")

    # Extract fields
    z_plus = state.z_plus
    z_minus = state.z_minus
    kx = grid.kx
    ky = grid.ky
    Nx, Ny, Nz = grid.Nx, grid.Ny, grid.Nz

    # Create 3D perpendicular wavenumber arrays (need 3D to match state shape)
    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]  # [1, 1, Nx//2+1]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]  # [1, Ny, 1]

    # Compute perpendicular wavenumber k⊥ (will broadcast to [Nz, Ny, Nx//2+1])
    k_perp = jnp.sqrt(kx_3d**2 + ky_3d**2)
    
    # Compute energy density (perpendicular gradients)
    #
    # Energy formula derivation:
    #   Real-space energy: E = (1/2) ∫ |∇⊥φ|² + |∇⊥A∥|² dx
    #   Parseval's theorem: ∫ |∇⊥f|² dx = ∫ k⊥²|f̂(k)|² dk (in Fourier space)
    #   Spectral energy: E(k) = (1/2) k⊥² (|φ̂(k)|² + |Â∥(k)|²)
    #
    # Why k⊥² only (not full k²):
    #   RMHD energy is in perpendicular gradients/flows only. Parallel gradients
    #   enter through Alfvén propagation but don't contribute to Elsasser energy.
    #   This is correct RMHD physics, not an approximation.
    #
    k_perp_squared = kx_3d**2 + ky_3d**2
    phi = (z_plus + z_minus) / 2.0
    A_parallel = (z_plus - z_minus) / 2.0
    energy_density = 0.5 * k_perp_squared * (jnp.abs(phi)**2 + jnp.abs(A_parallel)**2)
    
    # Handle rfft doubling
    kx_zero = (kx_3d == 0.0)
    kx_nyquist = (kx_3d == kx_3d[0, 0, -1]) if (Nx % 2 == 0) else jnp.zeros_like(kx_3d, dtype=bool)
    kx_middle = ~(kx_zero | kx_nyquist)
    doubling_factor = jnp.where(kx_middle, 2.0, 1.0)
    energy_density = energy_density * doubling_factor
    
    # Create bins for k⊥
    k_perp_max = jnp.sqrt(kx[-1]**2 + ky[Ny//2]**2)
    k_perp_bins = jnp.linspace(0, k_perp_max, n_bins + 1)
    k_perp_centers = 0.5 * (k_perp_bins[:-1] + k_perp_bins[1:])

    # Broadcast k_perp to full 3D shape to match energy_density
    k_perp = jnp.broadcast_to(k_perp, (Nz, Ny, Nx//2+1))

    # Bin and sum energy
    k_perp_indices = jnp.digitize(k_perp.flatten(), k_perp_bins) - 1
    k_perp_indices = jnp.clip(k_perp_indices, 0, n_bins - 1)
    energy_flat = energy_density.flatten()
    E_perp = segment_sum(energy_flat, k_perp_indices, num_segments=n_bins)

    # Normalize to satisfy Parseval's theorem: ∫ E(k⊥)dk⊥ = E_total
    #
    # Two normalization factors:
    # 1. Divide by N_perp = Nx * Ny (NOT Nz * Ny * Nx):
    #    - DFT normalization to match real-space energy
    #    - energy() function uses same N_perp for perpendicular energy
    #    - Ensures Fourier-space energy matches real-space energy
    #
    # 2. Divide by dk⊥ (bin width):
    #    - Converts bin sum to spectral density E(k⊥)
    #    - Allows integration: ∫ E(k⊥)dk⊥ = Σ E_k * dk⊥ ≈ E_total
    #    - Without this, units would be wrong (energy vs energy/wavenumber)
    #
    # Safety: Maximum ensures no division by zero for edge cases (n_bins=1)
    #
    N_perp = Nx * Ny
    dk = jnp.maximum(k_perp_bins[1] - k_perp_bins[0], 1e-10)
    E_perp = E_perp / (N_perp * dk)
    
    return k_perp_centers, E_perp


@partial(jax.jit, static_argnames=('n_bins',))
def energy_spectrum_perpendicular_kinetic(
    state: KRMHDState,
    n_bins: Optional[int] = None,
) -> Tuple[Array, Array]:
    """
    Compute perpendicular kinetic energy spectrum E_kin(k⊥).

    This function isolates the kinetic energy contribution from the perpendicular
    flow φ = (z⁺ + z⁻)/2, summing over all parallel (k∥ = kz) modes for each k⊥.

    Now JIT-compiled directly thanks to KRMHDState pytree registration!

    Args:
        state: KRMHD state containing z_plus, z_minus fields
        n_bins: Number of k⊥ bins (default: Nx//2)

    Returns:
        Tuple of (k_perp_bins, E_kin_perp) where:
        - k_perp_bins: Array of k⊥ values [n_bins]
        - E_kin_perp: Kinetic energy per k⊥ bin [n_bins]

    Raises:
        ValueError: If n_bins < 2 (would create degenerate bins with zero spacing)

    Physics:
        E_kin(k⊥) = (1/2) ∫ k⊥²|φ(k⊥, k∥)|² dk∥

        In Alfvénic turbulence, kinetic and magnetic energies should be
        approximately equal (equipartition) in the inertial range.

    Example:
        >>> k_perp, E_kin = energy_spectrum_perpendicular_kinetic(state)
        >>> k_perp, E_mag = energy_spectrum_perpendicular_magnetic(state)
        >>> plt.loglog(k_perp, E_kin, label='Kinetic')
        >>> plt.loglog(k_perp, E_mag, label='Magnetic')
        >>> plt.loglog(k_perp, k_perp**(-5/3), 'k--', label='k⊥^(-5/3)')

    Performance:
        JIT-compiled with KRMHDState as pytree for ~2-5× speedup.

    See Also:
        - energy_spectrum_perpendicular_magnetic: Magnetic energy spectrum
        - energy_spectrum_perpendicular: Total energy spectrum
    """
    grid = state.grid
    if n_bins is None:
        n_bins = grid.Nx // 2

    # Validate n_bins to prevent degenerate bin spacing (dk_perp = 0)
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2 to create valid bins, got {n_bins}")

    # Extract fields
    z_plus = state.z_plus
    z_minus = state.z_minus
    kx = grid.kx
    ky = grid.ky
    Nx, Ny, Nz = grid.Nx, grid.Ny, grid.Nz

    # Create 3D wavenumber arrays
    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]  # [1, 1, Nx//2+1]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]  # [1, Ny, 1]

    # Compute perpendicular wavenumber k⊥
    k_perp = jnp.sqrt(kx_3d**2 + ky_3d**2)
    k_perp_squared = kx_3d**2 + ky_3d**2

    # Compute kinetic energy density from stream function φ = (z⁺ + z⁻)/2
    #
    # Energy formula derivation:
    #   Real-space kinetic energy: E_kin = (1/2) ∫ |∇⊥φ|² dx
    #   Parseval's theorem: ∫ |∇⊥f|² dx = ∫ k⊥²|f̂(k)|² dk (in Fourier space)
    #   Spectral energy: E(k⊥) = (1/2) k⊥² |φ̂(k)|²
    #
    # Why k⊥² only (not full k²):
    #   RMHD energy is in perpendicular gradients/flows only. Parallel gradients
    #   enter through Alfvén propagation but don't contribute to Elsasser energy.
    #   This is correct RMHD physics, not an approximation.
    #
    phi = (z_plus + z_minus) / 2.0
    energy_density = 0.5 * k_perp_squared * jnp.abs(phi)**2

    # Handle rfft doubling for reality condition
    kx_zero = (kx_3d == 0.0)
    kx_nyquist = (kx_3d == kx_3d[0, 0, -1]) if (Nx % 2 == 0) else jnp.zeros_like(kx_3d, dtype=bool)
    kx_middle = ~(kx_zero | kx_nyquist)
    doubling_factor = jnp.where(kx_middle, 2.0, 1.0)
    energy_density = energy_density * doubling_factor

    # Create bins for k⊥
    k_perp_max = jnp.sqrt(kx[-1]**2 + ky[Ny//2]**2)
    k_perp_bins = jnp.linspace(0, k_perp_max, n_bins + 1)
    k_perp_centers = 0.5 * (k_perp_bins[:-1] + k_perp_bins[1:])

    # Broadcast k_perp to full 3D shape to match energy_density
    k_perp = jnp.broadcast_to(k_perp, (Nz, Ny, Nx//2+1))

    # Bin and sum energy
    k_perp_indices = jnp.digitize(k_perp.flatten(), k_perp_bins) - 1
    k_perp_indices = jnp.clip(k_perp_indices, 0, n_bins - 1)
    energy_flat = energy_density.flatten()
    E_kin_perp = segment_sum(energy_flat, k_perp_indices, num_segments=n_bins)

    # Normalize to satisfy Parseval's theorem: ∫ E_kin(k⊥)dk⊥ = E_kin_total
    #
    # Two normalization factors:
    # 1. Divide by N_perp = Nx * Ny (NOT Nz * Ny * Nx):
    #    - DFT normalization to match real-space energy
    #    - energy() function uses same N_perp for perpendicular energy
    #    - Ensures Fourier-space energy matches real-space energy
    #
    # 2. Divide by dk⊥ (bin width):
    #    - Converts bin sum to spectral density E(k⊥)
    #    - Allows integration: ∫ E(k⊥)dk⊥ = Σ E_k * dk⊥ ≈ E_kin
    #    - Without this, units would be wrong (energy vs energy/wavenumber)
    #
    # Safety: Maximum ensures no division by zero for edge cases (n_bins=1)
    #
    N_perp = Nx * Ny
    dk_perp = jnp.maximum(k_perp_bins[1] - k_perp_bins[0], 1e-10)
    E_kin_perp = E_kin_perp / (N_perp * dk_perp)

    return k_perp_centers, E_kin_perp


@partial(jax.jit, static_argnames=('n_bins',))
def energy_spectrum_perpendicular_magnetic(
    state: KRMHDState,
    n_bins: Optional[int] = None,
) -> Tuple[Array, Array]:
    """
    Compute perpendicular magnetic energy spectrum E_mag(k⊥).

    This function isolates the magnetic energy contribution from the parallel
    vector potential A∥ = (z⁺ - z⁻)/2, summing over all parallel (k∥ = kz)
    modes for each k⊥.

    Now JIT-compiled directly thanks to KRMHDState pytree registration!

    Args:
        state: KRMHD state containing z_plus, z_minus fields
        n_bins: Number of k⊥ bins (default: Nx//2)

    Returns:
        Tuple of (k_perp_bins, E_mag_perp) where:
        - k_perp_bins: Array of k⊥ values [n_bins]
        - E_mag_perp: Magnetic energy per k⊥ bin [n_bins]

    Raises:
        ValueError: If n_bins < 2 (would create degenerate bins with zero spacing)

    Physics:
        E_mag(k⊥) = (1/2) ∫ k⊥²|A∥(k⊥, k∥)|² dk∥

        In Alfvénic turbulence, kinetic and magnetic energies should be
        approximately equal (equipartition) in the inertial range.

    Example:
        >>> k_perp, E_kin = energy_spectrum_perpendicular_kinetic(state)
        >>> k_perp, E_mag = energy_spectrum_perpendicular_magnetic(state)
        >>> ratio = E_mag / E_kin
        >>> print(f"Magnetic/Kinetic ratio: {ratio.mean():.3f}")  # Should be ~1

    Performance:
        JIT-compiled with KRMHDState as pytree for ~2-5× speedup.

    See Also:
        - energy_spectrum_perpendicular_kinetic: Kinetic energy spectrum
        - energy_spectrum_perpendicular: Total energy spectrum
    """
    grid = state.grid
    if n_bins is None:
        n_bins = grid.Nx // 2

    # Validate n_bins to prevent degenerate bin spacing (dk_perp = 0)
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2 to create valid bins, got {n_bins}")

    # Extract fields
    z_plus = state.z_plus
    z_minus = state.z_minus
    kx = grid.kx
    ky = grid.ky
    Nx, Ny, Nz = grid.Nx, grid.Ny, grid.Nz

    # Create 3D wavenumber arrays
    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]  # [1, 1, Nx//2+1]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]  # [1, Ny, 1]

    # Compute perpendicular wavenumber k⊥
    k_perp = jnp.sqrt(kx_3d**2 + ky_3d**2)
    k_perp_squared = kx_3d**2 + ky_3d**2

    # Compute magnetic energy density from vector potential A∥ = (z⁺ - z⁻)/2
    #
    # Energy formula derivation:
    #   Real-space magnetic energy: E_mag = (1/2) ∫ |∇⊥A∥|² dx
    #   Parseval's theorem: ∫ |∇⊥f|² dx = ∫ k⊥²|f̂(k)|² dk (in Fourier space)
    #   Spectral energy: E(k⊥) = (1/2) k⊥² |Â∥(k)|²
    #
    # Why k⊥² only (not full k²):
    #   RMHD energy is in perpendicular gradients/flows only. Parallel gradients
    #   enter through Alfvén propagation but don't contribute to Elsasser energy.
    #   This is correct RMHD physics, not an approximation.
    #
    A_parallel = (z_plus - z_minus) / 2.0
    energy_density = 0.5 * k_perp_squared * jnp.abs(A_parallel)**2

    # Handle rfft doubling for reality condition
    kx_zero = (kx_3d == 0.0)
    kx_nyquist = (kx_3d == kx_3d[0, 0, -1]) if (Nx % 2 == 0) else jnp.zeros_like(kx_3d, dtype=bool)
    kx_middle = ~(kx_zero | kx_nyquist)
    doubling_factor = jnp.where(kx_middle, 2.0, 1.0)
    energy_density = energy_density * doubling_factor

    # Create bins for k⊥
    k_perp_max = jnp.sqrt(kx[-1]**2 + ky[Ny//2]**2)
    k_perp_bins = jnp.linspace(0, k_perp_max, n_bins + 1)
    k_perp_centers = 0.5 * (k_perp_bins[:-1] + k_perp_bins[1:])

    # Broadcast k_perp to full 3D shape to match energy_density
    k_perp = jnp.broadcast_to(k_perp, (Nz, Ny, Nx//2+1))

    # Bin and sum energy
    k_perp_indices = jnp.digitize(k_perp.flatten(), k_perp_bins) - 1
    k_perp_indices = jnp.clip(k_perp_indices, 0, n_bins - 1)
    energy_flat = energy_density.flatten()
    E_mag_perp = segment_sum(energy_flat, k_perp_indices, num_segments=n_bins)

    # Normalize to satisfy Parseval's theorem: ∫ E_mag(k⊥)dk⊥ = E_mag_total
    #
    # Two normalization factors:
    # 1. Divide by N_perp = Nx * Ny (NOT Nz * Ny * Nx):
    #    - DFT normalization to match real-space energy
    #    - energy() function uses same N_perp for perpendicular energy
    #    - Ensures Fourier-space energy matches real-space energy
    #
    # 2. Divide by dk⊥ (bin width):
    #    - Converts bin sum to spectral density E(k⊥)
    #    - Allows integration: ∫ E(k⊥)dk⊥ = Σ E_k * dk⊥ ≈ E_mag
    #    - Without this, units would be wrong (energy vs energy/wavenumber)
    #
    # Safety: Maximum ensures no division by zero for edge cases (n_bins=1)
    #
    N_perp = Nx * Ny
    dk_perp = jnp.maximum(k_perp_bins[1] - k_perp_bins[0], 1e-10)
    E_mag_perp = E_mag_perp / (N_perp * dk_perp)

    return k_perp_centers, E_mag_perp


@partial(jax.jit, static_argnames=('n_perp_bins',))
def energy_spectrum_2d(
    state: KRMHDState,
    n_perp_bins: Optional[int] = None,
) -> Tuple[Array, Array, Array]:
    """
    Compute 2D anisotropic energy spectrum E(k⊥, k∥).

    Bins energy into a 2D grid of (k⊥, |k∥|) to reveal the anisotropic
    turbulent cascade. Critical balance predicts energy concentrated along
    k∥ ~ k⊥^(2/3) in the inertial range.

    Args:
        state: KRMHD state containing z_plus, z_minus fields.
        n_perp_bins: Number of k⊥ bins (default: Nx // 2).

    Returns:
        Tuple of (k_perp_centers, k_par_values, E_2d) where:
        - k_perp_centers: Bin centers for k⊥ axis [n_perp_bins]
        - k_par_values: Discrete |kz| values (folded) [Nz//2 + 1]
        - E_2d: Energy spectral density [n_perp_bins, Nz//2 + 1]

    Normalization:
        - Spectral density in k⊥ (divided by dk⊥), discrete in k∥.
        - Parseval: sum(E_2d) * dk⊥ ≈ E_total.
        - Marginal over k∥: sum(E_2d, axis=1) ≈ energy_spectrum_perpendicular.
        - Marginal over k⊥: sum(E_2d, axis=0) * dk⊥ ≈ folded parallel spectrum.

    Physics:
        RMHD turbulence is anisotropic with k⊥ >> k∥. The 2D spectrum
        reveals critical balance (Goldreich & Sridhar 1995): energy
        concentrates along k∥ ~ k⊥^(2/3) in the inertial range.
    """
    grid = state.grid
    if n_perp_bins is None:
        n_perp_bins = grid.Nx // 2

    if n_perp_bins < 2:
        raise ValueError(f"n_perp_bins must be >= 2, got {n_perp_bins}")

    z_plus = state.z_plus
    z_minus = state.z_minus
    kx = grid.kx
    ky = grid.ky
    kz = grid.kz
    Nx, Ny, Nz = grid.Nx, grid.Ny, grid.Nz

    # Wavenumber arrays
    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]  # [1, 1, Nx//2+1]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]  # [1, Ny, 1]

    # Energy density: E(k) = (1/2) k⊥² (|φ̂|² + |Â∥|²)
    k_perp_squared = kx_3d**2 + ky_3d**2
    phi = (z_plus + z_minus) / 2.0
    A_parallel = (z_plus - z_minus) / 2.0
    energy_density = 0.5 * k_perp_squared * (jnp.abs(phi)**2 + jnp.abs(A_parallel)**2)

    # rfft doubling: kx=0 and kx=Nyquist count once, others twice
    kx_zero = (kx_3d == 0.0)
    kx_nyquist = (kx_3d == kx_3d[0, 0, -1]) if (Nx % 2 == 0) else jnp.zeros_like(kx_3d, dtype=bool)
    kx_middle = ~(kx_zero | kx_nyquist)
    doubling_factor = jnp.where(kx_middle, 2.0, 1.0)
    energy_density = energy_density * doubling_factor

    # k⊥ bins (same as energy_spectrum_perpendicular)
    k_perp = jnp.sqrt(kx_3d**2 + ky_3d**2)
    k_perp_max = jnp.sqrt(kx[-1]**2 + ky[Ny // 2]**2)
    k_perp_bins = jnp.linspace(0, k_perp_max, n_perp_bins + 1)
    k_perp_centers = 0.5 * (k_perp_bins[:-1] + k_perp_bins[1:])

    # Folded |kz| axis: Nz//2 + 1 unique values [0, dkz, ..., (Nz//2)*dkz]
    n_kpar = Nz // 2 + 1
    k_par_values = jnp.abs(kz[:n_kpar])

    # Map each kz index to its folded |kz| index
    # Works for both even and odd Nz
    kz_indices = jnp.arange(Nz)
    kz_to_kpar = jnp.where(kz_indices <= Nz // 2, kz_indices, Nz - kz_indices)

    # 2D binning via flattened linear index
    k_perp_full = jnp.broadcast_to(k_perp, (Nz, Ny, Nx // 2 + 1))
    k_perp_idx = jnp.digitize(k_perp_full.flatten(), k_perp_bins) - 1
    k_perp_idx = jnp.clip(k_perp_idx, 0, n_perp_bins - 1)

    kpar_idx_3d = kz_to_kpar[:, jnp.newaxis, jnp.newaxis]  # [Nz, 1, 1]
    kpar_idx_3d = jnp.broadcast_to(kpar_idx_3d, (Nz, Ny, Nx // 2 + 1))
    kpar_idx = kpar_idx_3d.flatten()

    linear_idx = k_perp_idx * n_kpar + kpar_idx

    E_2d_flat = segment_sum(
        energy_density.flatten(),
        linear_idx,
        num_segments=n_perp_bins * n_kpar,
    )
    E_2d = E_2d_flat.reshape(n_perp_bins, n_kpar)

    # Normalize: divide by N_perp (DFT normalization) and dk⊥ (spectral density)
    N_perp = Nx * Ny
    dk_perp = jnp.maximum(k_perp_bins[1] - k_perp_bins[0], 1e-10)
    E_2d = E_2d / (N_perp * dk_perp)

    return k_perp_centers, k_par_values, E_2d


@partial(jax.jit)
def energy_spectrum_parallel(
    state: KRMHDState,
) -> Tuple[Array, Array]:
    """
    Compute parallel energy spectrum E(k∥) vs kz.

    Sums energy over all perpendicular (k⊥) modes for each kz. Shows
    energy distribution along field lines from Alfvén wave propagation.

    Now JIT-compiled directly thanks to KRMHDState pytree registration!

    Args:
        state: KRMHD state containing z_plus, z_minus fields

    Returns:
        Tuple of (kz, E_parallel) where:
        - kz: Parallel wavenumber array [Nz]
        - E_parallel: Energy per kz mode [Nz]

    Algorithm:
        1. For each kz slice
        2. Sum energy over all (kx, ky) modes (vectorized)
        3. Account for rfft doubling

    Properties:
        - Shows field-line structure
        - Typically flatter than k⊥ spectrum (weak parallel cascade)
        - Related to Alfvén wave spectrum

    Example:
        >>> kz, E_parallel = energy_spectrum_parallel(state)
        >>> plt.semilogy(kz, E_parallel)
        >>> plt.xlabel('k_parallel')
        >>> plt.ylabel('E(k_parallel)')

    Physics:
        Weak parallel cascade in RMHD leads to flatter E(k∥) compared
        to perpendicular spectrum. Energy transfer along field lines
        dominated by Alfvén wave propagation rather than cascade.

    Performance:
        JIT-compiled with KRMHDState as pytree for ~2-5× speedup.
    """
    # Extract fields
    z_plus = state.z_plus
    z_minus = state.z_minus
    grid = state.grid
    kx = grid.kx
    ky = grid.ky
    kz = grid.kz
    Nx, Ny = grid.Nx, grid.Ny
    
    # Compute energy density
    #
    # Energy formula derivation:
    #   Real-space energy: E = (1/2) ∫ |∇⊥φ|² + |∇⊥A∥|² dx
    #   Parseval's theorem: ∫ |∇⊥f|² dx = ∫ k⊥²|f̂(k)|² dk (in Fourier space)
    #   Spectral energy: E(k) = (1/2) k⊥² (|φ̂(k)|² + |Â∥(k)|²)
    #
    # Why k⊥² only (not full k²):
    #   RMHD energy is in perpendicular gradients/flows only. Parallel gradients
    #   enter through Alfvén propagation but don't contribute to Elsasser energy.
    #   This is correct RMHD physics, not an approximation.
    #
    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]  # [1, 1, Nx//2+1]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]  # [1, Ny, 1]
    k_perp_squared = kx_3d**2 + ky_3d**2

    phi = (z_plus + z_minus) / 2.0
    A_parallel = (z_plus - z_minus) / 2.0
    energy_density = 0.5 * k_perp_squared * (jnp.abs(phi)**2 + jnp.abs(A_parallel)**2)
    
    # Handle rfft doubling
    kx_zero = (kx_3d == 0.0)
    kx_nyquist = (kx_3d == kx_3d[0, 0, -1]) if (Nx % 2 == 0) else jnp.zeros_like(kx_3d, dtype=bool)
    kx_middle = ~(kx_zero | kx_nyquist)
    doubling_factor = jnp.where(kx_middle, 2.0, 1.0)
    energy_density = energy_density * doubling_factor
    
    # Sum over perpendicular modes for each kz
    E_parallel = jnp.sum(energy_density, axis=(1, 2))  # Sum over ky, kx

    # Normalize by N_perp only (NO division by dkz like other spectrum functions)
    #
    # Why different normalization from 1D/perpendicular spectra?
    # - This function returns energy PER kz MODE, not spectral density
    # - Integration is: Σ E(kz) (discrete sum), NOT ∫ E(kz)dkz (continuous integral)
    # - Other spectra divide by dk to get density E(k)/dk for continuous-like integration
    # - Here we keep E(kz) as discrete mode energy, matching original GANDALF convention
    #
    # DFT normalization still required:
    # - Divide by N_perp = Nx * Ny to match real-space energy
    # - Same as energy() function for perpendicular energy
    # - Ensures Fourier-space energy matches real-space energy
    #
    # To verify Parseval: np.sum(E_parallel) ≈ E_total (within binning error)
    #
    N_perp = Nx * Ny
    E_parallel = E_parallel / N_perp

    return kz, E_parallel


# =============================================================================
# Turbulence Diagnostics for Instability Investigation (Issue #82)
# =============================================================================


@dataclass
class TurbulenceDiagnostics:
    """
    Container for turbulence diagnostics at a single timestep.

    Designed for Issue #82 investigation: tracks key metrics to identify
    WHEN and WHERE numerical instabilities develop in forced turbulence.

    Attributes:
        time: Simulation time in Alfvén units (τ_A)
        max_velocity: Maximum perpendicular velocity |v⊥| = |(z⁺ + z⁻)/2|
        cfl_number: Courant-Friedrichs-Lewy number = max_vel × dt / dx
        max_nonlinear: Maximum nonlinear term |{z∓, ∇²z±}|
        energy_highk: Fraction of energy at high-k (k > k_threshold × k_max)
        critical_balance_ratio: Mean τ_nl/τ_A in inertial range (k ~ 5-10)
        energy_total: Total energy for normalization

    Usage:
        >>> diag = compute_turbulence_diagnostics(state, dt=0.005, v_A=1.0)
        >>> print(f"CFL = {diag.cfl_number:.3f}, max_vel = {diag.max_velocity:.2f}")
        >>> if diag.cfl_number > 1.0:
        ...     print("WARNING: CFL condition violated!")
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
    """
    Compute comprehensive turbulence diagnostics for instability investigation.

    Note: This function is NOT JIT-compiled because it returns a Python dataclass
    with float fields, which requires converting JAX arrays to Python floats outside
    of a tracing context.

    Designed for Issue #82: identifies WHEN and WHERE numerical instabilities
    develop in forced Alfvénic turbulence. Tracks key metrics:

    1. **Max velocity**: Detects field amplitude blow-up
    2. **CFL number**: Checks timestep stability constraint
    3. **Max nonlinear term**: Identifies cascade rate extremes
    4. **High-k energy fraction**: Fraction (0-1) of energy at high-k, detects
       spectral pile-up near dealiasing boundary
    5. **Critical balance**: Validates RMHD cascade assumptions τ_nl ~ τ_A

    Args:
        state: Current KRMHD state with Elsasser variables z±
        dt: Timestep in Alfvén times
        v_A: Alfvén velocity (default: 1.0)
        k_threshold: Fraction of k_max for high-k energy (default: 0.9)

    Returns:
        TurbulenceDiagnostics: Container with all diagnostic metrics

    Example:
        >>> # Track diagnostics during evolution
        >>> diagnostics_list = []
        >>> for i in range(n_steps):
        ...     diag = compute_turbulence_diagnostics(state, dt=0.005)
        ...     diagnostics_list.append(diag)
        ...     if diag.cfl_number > 1.0:
        ...         print(f"WARNING: CFL violation at t={diag.time:.2f}")
        ...     state = gandalf_step(state, dt=0.005, eta=1.0, v_A=1.0)

    Physics:
        - **CFL condition**: CFL = max(|v|) × dt / dx < 0.5 for stability
        - **Critical balance**: τ_nl/τ_A ~ 1 in inertial range (Goldreich-Sridhar).
          Returns 0.0 if ratio > 1e10 (indicates insufficient modes in inertial range
          or near-zero k_parallel/velocity). Most reliable for fully developed turbulence.
        - **High-k pile-up**: Energy accumulation at k ~ k_max indicates
          insufficient dissipation or dealiasing failure
        - **k_threshold**: Fraction of k_max (default 0.9 = 90%) for high-k definition,
          detects pile-up before reaching dealiasing boundary at k_max ≈ (2/3)k_nyquist

    References:
        - Issue #82: 64³ resolution instability investigation
        - PR #81: Parameter search history for 64³ forced turbulence
        - Goldreich & Sridhar (1995): Critical balance in MHD turbulence
    """
    # Extract grid dimensions from state
    Nz, Ny, Nx_h = state.z_plus.shape
    Nx = 2 * (Nx_h - 1)  # Real space x-dimension for rfft

    # Grid spacing from state.grid
    Lx = state.grid.Lx
    Ly = state.grid.Ly
    Lz = state.grid.Lz
    dx = Lx / Nx
    dy = Ly / Ny
    dz = Lz / Nz
    min_dx = jnp.min(jnp.array([dx, dy, dz]))

    # Get wavenumbers from state.grid
    kx = state.grid.kx  # Shape: [Nx//2+1]
    ky = state.grid.ky  # Shape: [Ny]
    kz = state.grid.kz  # Shape: [Nz]

    # 1. Max velocity: |v⊥| = |(z⁺ + z⁻)/2|
    # Convert to real space and compute magnitude
    velocity_fourier = (state.z_plus + state.z_minus) / 2.0
    velocity_real = rfftn_inverse(velocity_fourier, Nz, Ny, Nx)
    max_velocity = jnp.max(jnp.abs(velocity_real))

    # 2. CFL number
    cfl_number = max_velocity * dt / min_dx

    # 3. Max nonlinear term: |{z∓, ∇²z±}|
    # Import needed: we'll need poisson_bracket_3d and laplacian
    # For now, compute Laplacian here inline
    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]  # [1, 1, Nx//2+1]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]  # [1, Ny, 1]
    kz_3d = kz[:, jnp.newaxis, jnp.newaxis]  # [Nz, 1, 1]
    k_perp_sq = kx_3d**2 + ky_3d**2

    lap_z_plus = -(k_perp_sq + kz_3d**2) * state.z_plus
    lap_z_minus = -(k_perp_sq + kz_3d**2) * state.z_minus

    # Poisson bracket in real space: {f, g} = ∂ₓf ∂ᵧg - ∂ᵧf ∂ₓg
    # We need {z⁻, ∇²z⁺} and {z⁺, ∇²z⁻}
    # For simplicity, compute an approximation using field magnitudes
    # Full implementation would use poisson_bracket_3d
    z_plus_real = rfftn_inverse(state.z_plus, Nz, Ny, Nx)
    z_minus_real = rfftn_inverse(state.z_minus, Nz, Ny, Nx)
    lap_z_plus_real = rfftn_inverse(lap_z_plus, Nz, Ny, Nx)
    lap_z_minus_real = rfftn_inverse(lap_z_minus, Nz, Ny, Nx)

    # Compute derivatives for Poisson bracket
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

    # 4. High-k energy: E(k > k_threshold × k_max)
    # Compute k_perp for each mode
    k_perp = jnp.sqrt(k_perp_sq)

    # k_max at 2/3 dealiasing boundary
    idx_max_x = (Nx - 1) // 3
    idx_max_y = (Ny - 1) // 3
    k_max_x = (2 * jnp.pi / Lx) * idx_max_x
    k_max_y = (2 * jnp.pi / Ly) * idx_max_y
    k_max = jnp.sqrt(k_max_x**2 + k_max_y**2)

    # 4. High-k energy fraction and total energy
    # Use physics.energy() for consistent calculation with gradient energy |∇φ|² + |∇A∥|²
    from krmhd.physics import energy as compute_energy_components

    energy_dict = compute_energy_components(state)
    energy_total_physical = energy_dict["total"]

    # For high-k pile-up detection, compute energy density WITH gradient factor
    # E ~ k_perp^2 * |z±|^2 (gradient energy)
    kx_3d = state.grid.kx[jnp.newaxis, jnp.newaxis, :]
    ky_3d = state.grid.ky[jnp.newaxis, :, jnp.newaxis]
    k_perp_squared = kx_3d**2 + ky_3d**2

    # Elsasser → φ, A∥ gradient energy
    phi_3d = 0.5 * (state.z_plus + state.z_minus)
    A_par_3d = 0.5 * (state.z_plus - state.z_minus)
    energy_density = 0.5 * k_perp_squared * (jnp.abs(phi_3d)**2 + jnp.abs(A_par_3d)**2)

    # rfft symmetry factors
    kx_zero = (kx_3d == 0.0)
    kx_nyquist = (kx_3d == kx_3d[0, 0, -1]) if (Nx % 2 == 0) else jnp.zeros_like(kx_3d, dtype=bool)
    kx_middle = ~(kx_zero | kx_nyquist)
    rfft_factor = jnp.where(kx_middle, 2.0, 1.0)

    # High-k mask
    high_k_mask = k_perp > (k_threshold * k_max)

    # Sum with rfft symmetry
    # Normalize both energies consistently before taking fraction
    energy_highk_normalized = jnp.sum(jnp.where(high_k_mask, rfft_factor * energy_density, 0.0)) / (Nx * Ny)
    energy_total_from_gradient = jnp.sum(rfft_factor * energy_density) / (Nx * Ny)

    # Fraction of energy at high-k (should be between 0 and 1)
    energy_highk_fraction = energy_highk_normalized / (energy_total_from_gradient + 1e-30)

    # 5. Critical balance ratio: τ_nl/τ_A in inertial range (k ~ 5-10)
    # τ_nl = 1 / (k_perp * v_perp) - nonlinear time
    # τ_A = 1 / (k_parallel * v_A) - Alfvén time
    # Critical balance: τ_nl ~ τ_A

    # Define inertial range: resolution-dependent (10-30% of k_nyquist)
    # k_nyquist = π * Nx / Lx, k_max (dealiased) = (2/3) * k_nyquist
    k_nyquist = jnp.pi * Nx / Lx
    k_inertial_min = 0.1 * k_nyquist  # 10% of Nyquist (avoids large-scale forcing)
    k_inertial_max = 0.3 * k_nyquist  # 30% of Nyquist (avoids dissipation range)

    # Exclude nearly-2D modes (kz ≈ 0) which have infinite τ_A
    # Strengthen threshold to avoid division by near-zero k_parallel
    k_parallel_min = jnp.maximum(0.5 * k_inertial_min, 0.01 * k_nyquist)
    inertial_mask = (
        (k_perp >= k_inertial_min) &
        (k_perp <= k_inertial_max) &
        (k_perp > 0) &
        (jnp.abs(kz_3d) > k_parallel_min)  # Exclude kz ≈ 0
    )

    # Velocity amplitude at each k: v_k ~ |z±_k|
    v_perp_k = jnp.sqrt(jnp.abs(state.z_plus)**2 + jnp.abs(state.z_minus)**2) / 2.0

    # Nonlinear time at each k
    tau_nl = 1.0 / (k_perp * v_perp_k + 1e-30)

    # Alfvén time at each k (using k_parallel = kz)
    k_parallel = jnp.abs(kz_3d)
    tau_A_k = 1.0 / (k_parallel * v_A + 1e-30)

    # Critical balance ratio
    cb_ratio = tau_nl / tau_A_k

    # Median over inertial range (more robust to outliers than mean)
    cb_ratio_inertial_values = jnp.where(inertial_mask, cb_ratio, jnp.nan)
    # Use nanmedian equivalent: median of finite values
    valid_cb = cb_ratio_inertial_values[jnp.isfinite(cb_ratio_inertial_values)]
    cb_ratio_median = jnp.median(valid_cb) if valid_cb.size > 0 else 0.0

    # Validate critical balance is physically reasonable
    # Values > 1e10 indicate numerical issues (division by near-zero k_parallel or v_perp)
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


# =============================================================================
# Dissipation Rate Diagnostics
# =============================================================================


def compute_dissipation_rate(
    state: KRMHDState,
    eta: float,
    nu: float,
    hyper_r: int = 1,
    hyper_n: int = 1,
    closure: str = "zero",
) -> Dict[str, float]:
    """
    Compute instantaneous collisional and resistive dissipation rates.

    Returns the rate of energy dissipation from resistive (eta) and collisional (nu)
    operators, matching the exact formulas in timestepping.py.

    Args:
        state: KRMHD state with Elsasser fields and Hermite moments
        eta: Resistivity (hyper-resistivity coefficient)
        nu: Collision frequency (hyper-collision coefficient)
        hyper_r: Resistive hyper-dissipation order (default: 1)
        hyper_n: Collisional hyper-dissipation order (default: 1)
        closure: Hermite truncation closure the state is evolved with,
            "zero" (default) or "symmetric". It sets the weight of the m = M
            term, so that 'collisional' is the collisional loss rate of
            hermite_free_energy(state, closure=closure).

    Returns:
        Dictionary with keys:
        - 'resistive': Elsasser (z±) energy dissipation rate from eta operator
        - 'collisional': Hermite free-energy dissipation rate from nu operator (m>=2),
          Σₘ wₘ·2νₘ·Eₘ / (Nx·Ny) with νₘ = ν(m/M)^n and the weights wₘ of
          hermite.free_energy_weights (wₘ = 1 for 2 ≤ m < M; w_M = 1 under the
          zero closure, √M/(√M + √(M+1)) under the symmetric closure)
        - 'total': resistive + collisional (Elsasser + Hermite collisional only)

    Note:
        The eta operator also damps g moments (timestepping.py:486), but this
        function separates resistive (Elsasser) from collisional (Hermite) for
        clean decomposition in collisionality scan studies. The 'total' key
        therefore excludes eta damping of g moments — it represents the sum of
        Elsasser resistive dissipation and Hermite collisional dissipation only.
    """
    grid = state.grid
    Nx, Ny = grid.Nx, grid.Ny
    M = state.M
    N_perp = Nx * Ny

    # --- Resistive dissipation on Elsasser fields ---

    kx_3d = grid.kx[jnp.newaxis, jnp.newaxis, :]
    ky_3d = grid.ky[jnp.newaxis, :, jnp.newaxis]
    k_perp_squared = kx_3d**2 + ky_3d**2

    # Match timestepping.py:367-372 exactly
    idx_max = (Nx - 1) // 3
    idy_max = (Ny - 1) // 3
    k_perp_max_squared = grid.kx[idx_max]**2 + grid.ky[idy_max]**2

    # Normalized dissipation rate per mode: eta * (k_perp^2 / k_max^2)^r
    k_perp_2r_normalized = (k_perp_squared / k_perp_max_squared) ** hyper_r
    gamma_k = eta * k_perp_2r_normalized

    # Elsasser energy per mode (same pattern as energy() in physics.py)
    phi = 0.5 * (state.z_plus + state.z_minus)
    A_par = 0.5 * (state.z_plus - state.z_minus)
    energy_per_mode = k_perp_squared * (jnp.abs(phi)**2 + jnp.abs(A_par)**2)

    # dE/dt = -2*gamma_k*E_k where E_k = (1/2)*k_perp^2*(|phi|^2+|A_par|^2)/N_perp
    # energy_per_mode already carries the k_perp^2*|field|^2 factor (without the 1/2),
    # so we multiply by 0.5/N_perp below to get properly normalized energy units.
    dissipation_per_mode = 2.0 * gamma_k * energy_per_mode

    # rfft weighting (matching physics.py:1500-1502)
    kx_zero = (kx_3d == 0.0)
    kx_nyquist = (kx_3d == kx_3d[0, 0, -1]) if (Nx % 2 == 0) else jnp.zeros_like(kx_3d, dtype=bool)
    kx_middle = ~(kx_zero | kx_nyquist)

    resistive = float(
        (0.5 / N_perp) * jnp.sum(
            jnp.where(kx_middle, 2.0 * dissipation_per_mode, dissipation_per_mode)
        ).real
    )

    # --- Collisional dissipation on Hermite moments ---

    # hermite_moment_energy returns E_m = sum_k |g_m,k|^2 with rfft weighting
    # but without the 1/N_perp Parseval normalization (unlike energy() in physics.py
    # which includes 0.5/N_perp). We divide by N_perp below for consistent units.
    E_m = hermite_moment_energy(state)  # Shape: [M+1]

    # Collision rate per moment (matching timestepping.py:474-481)
    moment_indices = jnp.arange(M + 1)
    collision_rate = nu * ((moment_indices / M) ** hyper_n)
    collision_rate = jnp.where(moment_indices >= 2, collision_rate, 0.0)

    # Free-energy weights: 1 for 2 <= m < M, and p_M on g_M under the
    # symmetric closure (all 1 for m >= 1 under the zero closure, which keeps
    # that result bit-identical). The m = 0 weight 1 - 1/Λ meets a zero rate.
    weights = jnp.asarray(free_energy_weights(M, state.Lambda, closure), dtype=E_m.dtype)

    collisional = float(jnp.sum(2.0 * collision_rate * weights * E_m).real / N_perp)

    return {
        'collisional': collisional,
        'resistive': resistive,
        'total': collisional + resistive,
    }


# =============================================================================
# Field Line Following and Spectral Interpolation
# =============================================================================


@partial(jax.jit, static_argnames=['padding_factor'])
def spectral_pad_and_ifft(
    field_fourier: Array,
    padding_factor: int = 2,
) -> Array:
    """
    Pad Fourier modes and inverse FFT to get high-resolution real-space field.

    Uses spectral interpolation via zero-padding in Fourier space to achieve
    high-resolution representation of band-limited fields. The resulting fine
    grid has spectral accuracy at grid points. When combined with trilinear
    interpolation (see interpolate_on_fine_grid), achieves O(h²/padding_factor²)
    sub-grid accuracy - not pure spectral accuracy, but much better than
    direct trilinear interpolation on the coarse grid.

    Args:
        field_fourier: Field in Fourier space, shape [Nz, Ny, Nx//2+1]
        padding_factor: Factor to increase resolution (default: 2 for 2× resolution)

    Returns:
        field_real_fine: Real-space field on fine grid
                        Shape: [Nz*padding_factor, Ny*padding_factor, Nx*padding_factor]

    Algorithm:
        1. Pad Fourier modes with zeros to simulate higher resolution
        2. Inverse FFT to get fine real-space grid
        3. Result is band-limited to original k_max but on finer grid

    Example:
        >>> B_fine = spectral_pad_and_ifft(B_fourier, padding_factor=2)
        >>> # B_fine is now 2× resolution in each dimension

    Physics:
        Zero-padding in Fourier space is equivalent to ideal sinc interpolation
        in real space. For band-limited functions, this is exact interpolation
        (Shannon sampling theorem).

    Performance:
        - Memory: padding_factor³ × original size
        - Compute: O(N log N) FFT cost on padded grid
        - For padding_factor=2: 8× memory, 8× FFT cost
    """
    Nz, Ny, Nx_half = field_fourier.shape
    Nx = (Nx_half - 1) * 2  # Original Nx from rfft format

    # Validate grid size (must be large enough for spectral padding)
    if Nx < 4 or Ny < 4 or Nz < 4:
        raise ValueError(
            f"Grid too small for spectral padding: Nx={Nx}, Ny={Ny}, Nz={Nz}. "
            f"Minimum size is 4 in each dimension."
        )

    # Calculate padded dimensions
    Nz_pad = Nz * padding_factor
    Ny_pad = Ny * padding_factor
    Nx_pad = Nx * padding_factor
    Nx_pad_half = Nx_pad // 2 + 1

    # Create padded array in Fourier space
    # For 3D rfft: shape is [Nz, Ny, Nx//2+1]
    # We need to pad in all three k-dimensions carefully

    # Initialize padded array with zeros
    field_padded = jnp.zeros((Nz_pad, Ny_pad, Nx_pad_half), dtype=complex)

    # Copy original modes to padded array
    # kx: 0 to Nx//2 (already in rfft format)
    # ky: 0 to Ny//2, then -Ny//2 to -1 (need to handle wraparound)
    # kz: 0 to Nz//2, then -Nz//2 to -1 (need to handle wraparound)

    # Handle ky: positive frequencies [0, Ny//2], negative [-Ny//2, -1]
    ky_pos = Ny // 2 + 1  # Number of positive ky frequencies
    ky_neg = Ny - ky_pos  # Number of negative ky frequencies

    # Handle kz: positive frequencies [0, Nz//2], negative [-Nz//2, -1]
    kz_pos = Nz // 2 + 1  # Number of positive kz frequencies
    kz_neg = Nz - kz_pos  # Number of negative kz frequencies

    # Copy positive kz, positive ky
    field_padded = field_padded.at[:kz_pos, :ky_pos, :Nx_half].set(
        field_fourier[:kz_pos, :ky_pos, :]
    )

    # Copy positive kz, negative ky
    if ky_neg > 0:
        field_padded = field_padded.at[:kz_pos, -ky_neg:, :Nx_half].set(
            field_fourier[:kz_pos, -ky_neg:, :]
        )

    # Copy negative kz, positive ky
    if kz_neg > 0:
        field_padded = field_padded.at[-kz_neg:, :ky_pos, :Nx_half].set(
            field_fourier[-kz_neg:, :ky_pos, :]
        )

    # Copy negative kz, negative ky
    if kz_neg > 0 and ky_neg > 0:
        field_padded = field_padded.at[-kz_neg:, -ky_neg:, :Nx_half].set(
            field_fourier[-kz_neg:, -ky_neg:, :]
        )

    # Inverse FFT to real space
    # JAX's irfftn normalizes by 1/(Nz_pad * Ny_pad * Nx_pad)
    # But the original forward FFT normalized by 1/(Nz * Ny * Nx)
    # So we need to rescale by (N_pad/N)³ = padding_factor³ to preserve field values
    #
    # Note: Hermitian symmetry is automatically preserved by irfftn, which
    # enforces the conjugate relationship f(-kx,-ky,-kz) = f*(kx,ky,kz).
    # Since we only copy modes (no modification), and the input has correct
    # Hermitian symmetry from rfftn, the output is guaranteed to be real.
    #
    # Note: Nyquist frequencies (kx=Nx//2, ky=Ny//2, kz=Nz//2) are automatically
    # handled correctly by JAX's irfftn. For even grid sizes, the Nyquist mode
    # is real-valued and irfftn enforces this constraint internally.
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
    """
    Interpolate field value at arbitrary position using fine grid.

    Uses trilinear interpolation on the spectrally-padded grid. This achieves
    O(h²/padding_factor²) sub-grid accuracy, where h is the coarse grid spacing.
    Not pure spectral accuracy (which would be O(machine precision)), but
    significantly better than trilinear on the coarse grid (O(h²)).

    Args:
        field_fine: Fine grid field from spectral_pad_and_ifft()
                   Shape: [Nz*padding_factor, Ny*padding_factor, Nx*padding_factor]
        position: Physical position [x, y, z] to interpolate at
        Lx, Ly, Lz: Domain sizes in physical units
        padding_factor: Padding factor used (must match field_fine)

    Returns:
        Interpolated field value at position (scalar)

    Algorithm:
        1. Convert physical position to fine grid indices
        2. Find 8 surrounding grid points
        3. Trilinear interpolation using weighted average
        4. Handle periodic boundaries

    Example:
        >>> value = interpolate_on_fine_grid(B_fine, jnp.array([1.2, 3.4, 5.6]),
        ...                                   Lx=2*np.pi, Ly=2*np.pi, Lz=2*np.pi)

    Notes:
        - Handles periodic boundaries automatically
        - Position should be in physical units [0, Lx] × [0, Ly] × [0, Lz]
        - Returns 0 if position is exactly on the boundary (shouldn't happen)
    """
    Nz_fine, Ny_fine, Nx_fine = field_fine.shape

    # Convert physical position to grid indices (periodic)
    ix_float = (position[0] % Lx) / Lx * Nx_fine
    iy_float = (position[1] % Ly) / Ly * Ny_fine
    iz_float = (position[2] % Lz) / Lz * Nz_fine

    # Get integer indices and fractional parts
    ix0 = jnp.floor(ix_float).astype(int) % Nx_fine
    iy0 = jnp.floor(iy_float).astype(int) % Ny_fine
    iz0 = jnp.floor(iz_float).astype(int) % Nz_fine

    ix1 = (ix0 + 1) % Nx_fine
    iy1 = (iy0 + 1) % Ny_fine
    iz1 = (iz0 + 1) % Nz_fine

    # Fractional distances
    dx = ix_float - jnp.floor(ix_float)
    dy = iy_float - jnp.floor(iy_float)
    dz = iz_float - jnp.floor(iz_float)

    # Trilinear interpolation
    # c000 = (1-dx)(1-dy)(1-dz), etc.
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
    """
    Compute magnetic field components B = (Bx, By, Bz) on fine grid.

    Computes the full 3D magnetic field including:
    - Perpendicular components from the flux function: B⊥ = ẑ × ∇Ψ
    - Parallel component: Bz = B₀ (uniform guide field)

    All components are computed on a spectrally-padded fine grid for
    accurate field line following.

    Args:
        state: KRMHD state with z_plus, z_minus
        padding_factor: Resolution increase factor (default: 2)

    Returns:
        Dictionary with keys 'Bx', 'By', 'Bz', each containing fine-grid array
        Shape of each: [Nz*padding_factor, Ny*padding_factor, Nx*padding_factor]

    Physics:
        The magnetic field in RMHD:
        B = B₀ẑ + δB⊥

        where:
        - B⊥ = ẑ × ∇Ψ = (-∂yΨ, ∂xΨ, 0), so that B⊥·∇⊥f = {Ψ, f} and
          ∇∥ = ∂z + {Ψ, ·} as in the Elsasser and Hermite RHS
        - Bz = B₀ (the δB∥ fluctuation is taken to be zero)

        Here Ψ = (z⁺ - z⁻)/2 is the parallel vector potential (up to normalization).

        Note: δB∥ is not an evolved field in this formulation — it is a
        derived diagnostic of the Λ± Hermite hierarchies (thesis;
        dne_dbpar.cu in the original GANDALF), not yet implemented. Field
        line following therefore uses Bz = B₀ exactly. This is consistent
        with the RMHD ordering, where δB∥/B₀ = O(ε).

        Note: In the normalized equations, B₀ may not appear explicitly, but
        for field line following we need the full field direction.

    Example:
        >>> B = compute_magnetic_field_components(state, padding_factor=2)
        >>> Bx_fine, By_fine, Bz_fine = B['Bx'], B['By'], B['Bz']

    Performance:
        - Computes 3 derivative operations in Fourier space
        - Performs 3 padded IFFTs
        - Memory: 3 × padding_factor³ × base grid size
        - For 256³ with padding_factor=2: 3 × 8 × ~130 MB ≈ 3.1 GB
    """
    grid = state.grid

    # Compute Ψ = (z⁺ - z⁻)/2 (parallel vector potential)
    Psi = (state.z_plus - state.z_minus) / 2.0

    # Compute perpendicular B components: B⊥ = ẑ × ∇Ψ, matching the dynamics'
    # ∇∥ = ∂z + {Ψ, ·} = ∂z + B⊥·∇⊥ with {f, g} = ∂xf ∂yg - ∂yf ∂xg (Issue #159)
    # Bx = -∂yΨ
    # By = ∂xΨ
    Bx_fourier = -derivative_y(Psi, grid.ky)
    By_fourier = derivative_x(Psi, grid.kx)

    # Pad and transform perpendicular components to real space
    Bx_fine = spectral_pad_and_ifft(Bx_fourier, padding_factor)
    By_fine = spectral_pad_and_ifft(By_fourier, padding_factor)

    # Parallel component: Bz = B₀ (δB∥ is not an evolved field in this
    # formulation; the fluctuation is identically zero here)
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
    """
    Internal helper: Follow field line using precomputed B field components.

    This function performs the actual RK2 integration given precomputed B field
    components. Used internally by follow_field_line() and plot_field_lines().

    Args:
        B_components: Dict with 'Bx', 'By', 'Bz' arrays on fine grid
        grid: Spectral grid for domain parameters
        x0, y0: Starting position in perpendicular plane
        dz: Step size in z-direction (default: Lz / (10*Nz))
        padding_factor: Padding factor used for B_components

    Returns:
        trajectory: Array of shape [n_steps, 3] containing (x, y, z) positions
    """
    # Set default step size
    if dz is None:
        dz = grid.Lz / (10 * grid.Nz)

    Bx_fine = B_components['Bx']
    By_fine = B_components['By']
    Bz_fine = B_components['Bz']

    # Initialize trajectory storage
    trajectory_list = []

    # Starting position
    pos = jnp.array([x0, y0, -grid.Lz / 2])
    trajectory_list.append(pos.copy())

    # Integration loop
    # Note: Can't use jax.lax.while_loop easily because of trajectory accumulation
    # For now, use Python loop (can optimize later with fixed-step scan)
    #
    # CRITICAL: Safety margin must be multiplicative, not additive!
    # When Bz becomes locally small, field lines spiral in (x,y) with minimal z-progress.
    # Arc length can be >> Lz even in RMHD-valid regimes (ε << 1).
    n_steps_max = int(jnp.ceil(grid.Lz / dz)) * FIELD_LINE_SAFETY_FACTOR

    for step in range(n_steps_max):
        if pos[2] >= grid.Lz / 2:
            break

        # Interpolate B at current position
        Bx = interpolate_on_fine_grid(Bx_fine, pos, grid.Lx, grid.Ly, grid.Lz, padding_factor)
        By = interpolate_on_fine_grid(By_fine, pos, grid.Lx, grid.Ly, grid.Lz, padding_factor)
        Bz = interpolate_on_fine_grid(Bz_fine, pos, grid.Lx, grid.Ly, grid.Lz, padding_factor)

        B = jnp.array([Bx, By, Bz])
        B_magnitude = jnp.linalg.norm(B)

        # Avoid division by zero: if |B| is very small, use z-direction (mean field)
        # This handles magnetic null points gracefully
        b_hat = jnp.where(
            B_magnitude > B_MAGNITUDE_MIN,
            B / B_magnitude,
            jnp.array([0.0, 0.0, 1.0])  # Default to z-direction
        )

        # RK2 predictor: half-step
        pos_half = pos + 0.5 * dz * b_hat

        # Apply periodic boundaries
        pos_half = pos_half.at[0].set(pos_half[0] % grid.Lx)
        pos_half = pos_half.at[1].set(pos_half[1] % grid.Ly)

        # Interpolate B at half-step
        Bx_half = interpolate_on_fine_grid(Bx_fine, pos_half, grid.Lx, grid.Ly, grid.Lz, padding_factor)
        By_half = interpolate_on_fine_grid(By_fine, pos_half, grid.Lx, grid.Ly, grid.Lz, padding_factor)
        Bz_half = interpolate_on_fine_grid(Bz_fine, pos_half, grid.Lx, grid.Ly, grid.Lz, padding_factor)

        B_half = jnp.array([Bx_half, By_half, Bz_half])
        B_half_magnitude = jnp.linalg.norm(B_half)

        # Avoid division by zero at midpoint
        b_hat_half = jnp.where(
            B_half_magnitude > B_MAGNITUDE_MIN,
            B_half / B_half_magnitude,
            jnp.array([0.0, 0.0, 1.0])  # Default to z-direction
        )

        # RK2 corrector: full step with midpoint slope
        pos_new = pos + dz * b_hat_half

        # Apply periodic boundaries
        pos_new = pos_new.at[0].set(pos_new[0] % grid.Lx)
        pos_new = pos_new.at[1].set(pos_new[1] % grid.Ly)

        pos = pos_new
        trajectory_list.append(pos.copy())

    # Check for incomplete trajectory (hit step limit before reaching z_max)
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

    # Convert list to array
    trajectory = jnp.array(trajectory_list)

    return trajectory


def follow_field_line(
    state: KRMHDState,
    x0: float,
    y0: float,
    dz: Optional[float] = None,
    padding_factor: int = 2,
) -> Array:
    """
    Follow magnetic field line from (x0, y0, z_min) to (x0, y0, z_max).

    Uses RK2 (midpoint method) integration along field line direction b̂ = B/|B|.
    Interpolation uses spectrally-padded grid for high accuracy.

    Args:
        state: KRMHD state to compute field lines from
        x0, y0: Starting position in perpendicular plane
        dz: Step size in z-direction (default: Lz / (10*Nz))
        padding_factor: Fine grid resolution multiplier (default: 2)

    Returns:
        trajectory: Array of shape [n_steps, 3] containing (x, y, z) positions

    Algorithm:
        1. Compute B field components on fine grid (once)
        2. Initialize position at (x0, y0, -Lz/2)
        3. RK2 integration:
           - Predictor: pos_half = pos + 0.5 * ds * b̂(pos)
           - Corrector: pos_new = pos + ds * b̂(pos_half)
        4. Continue until z > Lz/2
        5. Apply periodic boundaries in (x, y)

    Example:
        >>> traj = follow_field_line(state, x0=np.pi, y0=np.pi)
        >>> x_traj, y_traj, z_traj = traj[:, 0], traj[:, 1], traj[:, 2]

    Physics:
        Field line equation: dr/ds = b̂ where b̂ = B/|B|

        In straight field limit (B = B₀ẑ), this gives straight vertical lines.
        With turbulent δB⊥, field lines wander in (x, y) plane.

        Wandering amplitude: δr⊥ ~ ε × Lz, where ε ~ δB⊥/B₀ is the RMHD
        expansion parameter (ε << 1 required for RMHD validity)

    Limitations:
        1. **Step size (numerical concern when Bz locally small):**
           - Uses fixed dz in z-direction, not adaptive arc-length ds
           - When Bz → 0 locally (due to δB∥ fluctuations), field lines become
             nearly horizontal (b̂_z ≈ 0), causing minimal z-progress and spiraling
           - This can occur even in RMHD-valid regimes (ε << 1)
           - Current safety factor (10×) handles typical cases
           - **Recommended for production:** Adaptive step size
             ds = dz / max(|b̂_z|, 0.1) to account for field line direction
           - Alternative: Smaller fixed dz (more steps but safer)

        2. **Performance:**
           - Uses Python loop (not JIT-compiled)
           - ~100× slower than JAX-native implementation
           - **For production:** Rewrite using jax.lax.scan (Issue #61)
           - Expected speedup: 10-100× with JIT compilation

    Performance:
        - One-time cost: Compute B_fine (3 × spectral_pad_and_ifft)
        - Per-step cost: 3 trilinear interpolations
        - Typical: 10*Nz steps per field line
        - For 256³ grid: ~2560 steps, ~7 ms per field line

    Note:
        For tracing multiple field lines from the same state, consider using
        plot_field_lines() which computes B once and reuses it for all traces.
    """
    # Compute B field components (expensive)
    B_components = compute_magnetic_field_components(state, padding_factor)

    # Call internal helper to perform integration
    return _follow_field_line_from_B(
        B_components, state.grid, x0, y0, dz, padding_factor
    )


# =============================================================================
# Energy History Tracking
# =============================================================================


@dataclass
class EnergyHistory:
    """
    Track energy evolution E(t) during KRMHD simulation.

    Stores time series of all energy components (magnetic, kinetic)
    for analyzing energy conservation, dissipation rates, and equilibration.

    Attributes:
        times: List of simulation times
        E_magnetic: List of magnetic energy values
        E_kinetic: List of kinetic energy values
        E_total: List of total energy values

    Example:
        >>> history = EnergyHistory()
        >>> for i in range(100):
        ...     history.append(state)
        ...     state = gandalf_step(state, dt=0.01, eta=0.01, v_A=1.0)
        >>>
        >>> # Analyze results
        >>> history.plot()
        >>> mag_frac = history.magnetic_fraction()
        >>> dissipation_rate = history.dissipation_rate()

    Physics:
        Energy conservation check:
        - Inviscid (η=0): E_total should be constant to machine precision
        - Viscous (η>0): E_total should decay exponentially
        - Selective decay: E_magnetic/E_kinetic increases (magnetic dominates)
    """
    times: List[float] = field(default_factory=list)
    E_magnetic: List[float] = field(default_factory=list)
    E_kinetic: List[float] = field(default_factory=list)
    E_total: List[float] = field(default_factory=list)

    def append(self, state: KRMHDState) -> None:
        """
        Record energy from current state.

        Args:
            state: Current KRMHD state to record

        Example:
            >>> history.append(state)
        """
        energies = compute_energy(state)
        self.times.append(state.time)
        self.E_magnetic.append(energies['magnetic'])
        self.E_kinetic.append(energies['kinetic'])
        self.E_total.append(energies['total'])

    def to_dict(self) -> Dict[str, List[float]]:
        """
        Convert to dictionary for serialization.

        Returns:
            Dictionary with all time series

        Example:
            >>> import json
            >>> data = history.to_dict()
            >>> with open('energy_history.json', 'w') as f:
            ...     json.dump(data, f)
        """
        return {
            'times': self.times,
            'E_magnetic': self.E_magnetic,
            'E_kinetic': self.E_kinetic,
            'E_total': self.E_total,
        }

    def magnetic_fraction(self) -> Array:
        """
        Compute magnetic energy fraction E_mag / E_total.

        Returns:
            Array of magnetic energy fractions over time

        Physics:
            In decaying MHD turbulence, magnetic energy dominates at late times
            (selective decay): E_mag/E_total → 1 as t → ∞.
        """
        E_mag = jnp.array(self.E_magnetic)
        E_tot = jnp.array(self.E_total)
        return jnp.where(E_tot > 0, E_mag / E_tot, 0.0)

    def dissipation_rate(self) -> Array:
        """
        Compute instantaneous dissipation rate dE/dt.

        Returns:
            Array of dissipation rates (negative for energy loss)

        Algorithm:
            Finite difference: dE/dt ≈ (E[i+1] - E[i]) / (t[i+1] - t[i])

        Physics:
            For resistive MHD with dissipation η:
            dE/dt = -η ∫ |∇×B|² dx < 0
        """
        times = jnp.array(self.times)
        E_total = jnp.array(self.E_total)

        if len(times) < 2:
            return jnp.array([])

        dt = jnp.diff(times)
        dE = jnp.diff(E_total)
        return dE / jnp.where(dt > 0, dt, 1.0)


# =============================================================================
# Visualization Functions
# =============================================================================


def plot_state(
    state: KRMHDState,
    z_slice: int = 0,
    figsize: Tuple[float, float] = (12, 5),
    filename: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Visualize current KRMHD state with 2D slices of φ and A∥.

    Creates two side-by-side color plots showing spatial structure at a
    given z-plane. Useful for quick inspection of turbulent structures.

    Args:
        state: KRMHD state to visualize
        z_slice: Which z-plane to plot (default: 0)
        figsize: Figure size in inches (width, height)
        filename: If provided, save figure to this path
        show: If True, display figure interactively

    Example:
        >>> plot_state(state, z_slice=0)
        >>> plot_state(state, filename='state_t100.png', show=False)

    Physics:
        - φ (stream function): Shows vortex structures, v⊥ = ẑ × ∇φ
        - A∥ (parallel vector potential): Shows current sheets, B⊥ = ẑ × ∇A∥
        - Turbulent structures appear as coherent vortices and current filaments
    """
    grid = state.grid

    # Convert to physical variables for visualization
    phi = (state.z_plus + state.z_minus) / 2.0
    A_parallel = (state.z_plus - state.z_minus) / 2.0

    # Extract z-slice and convert to real space
    phi_slice_fourier = phi[z_slice, :, :]
    A_slice_fourier = A_parallel[z_slice, :, :]

    # Convert to real space using inverse FFT
    # Note: rfftn handles 3D, need to add dummy z dimension
    phi_slice_3d = phi_slice_fourier[jnp.newaxis, :, :]
    A_slice_3d = A_slice_fourier[jnp.newaxis, :, :]

    phi_real = rfftn_inverse(phi_slice_3d, 1, grid.Ny, grid.Nx)[0, :, :]
    A_real = rfftn_inverse(A_slice_3d, 1, grid.Ny, grid.Nx)[0, :, :]

    # Create coordinate arrays for plotting
    x = np.linspace(0, grid.Lx, grid.Nx, endpoint=False)
    y = np.linspace(0, grid.Ly, grid.Ny, endpoint=False)
    X, Y = np.meshgrid(x, y)

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Plot φ
    im1 = axes[0].pcolormesh(X, Y, phi_real, shading='auto', cmap='RdBu_r')
    axes[0].set_xlabel('x / Lx')
    axes[0].set_ylabel('y / Ly')
    axes[0].set_title(f'φ (stream function) at z={z_slice}')
    axes[0].set_aspect('equal')
    plt.colorbar(im1, ax=axes[0], label='φ')

    # Plot A∥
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
    """
    Plot energy evolution E(t) from EnergyHistory.

    Shows time series of all energy components (magnetic, kinetic, total)
    on same axes for comparison.

    Args:
        history: EnergyHistory object with recorded time series
        figsize: Figure size in inches (width, height)
        log_scale: If True, use log scale for y-axis
        filename: If provided, save figure to this path
        show: If True, display figure interactively

    Example:
        >>> plot_energy_history(history)
        >>> plot_energy_history(history, log_scale=True, filename='energy.png')

    Physics:
        Key features to look for:
        - Conservation: E_total constant (inviscid) or exponential decay (viscous)
        - Selective decay: E_magnetic/E_kinetic increases over time
        - Equilibration: E_kinetic → E_magnetic for Alfvén waves
    """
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
    """
    Plot energy spectrum E(k) on log-log axes.

    Shows power-law scaling and compares with theoretical predictions
    (e.g., Kolmogorov k^(-5/3), Kraichnan k^(-3/2)).

    Args:
        k: Wavenumber array
        E_k: Energy spectrum array
        spectrum_type: Type label ('1D', 'perpendicular', 'parallel')
        reference_slope: If provided, plot k^reference_slope line for comparison
        figsize: Figure size in inches (width, height)
        filename: If provided, save figure to this path
        show: If True, display figure interactively

    Example:
        >>> k, E_k = energy_spectrum_1d(state)
        >>> plot_energy_spectrum(k, E_k, reference_slope=-5/3)
        >>>
        >>> k_perp, E_perp = energy_spectrum_perpendicular(state)
        >>> plot_energy_spectrum(k_perp, E_perp, spectrum_type='perpendicular',
        ...                      reference_slope=-3/2)

    Physics:
        Theoretical power laws:
        - k^(-5/3): Kolmogorov (isotropic 3D turbulence)
        - k^(-3/2): Kraichnan (2D turbulence, RMHD perpendicular cascade)
        - k^(-2): Steep dissipation range
        - k^(-1): Shallow injection range

        Deviations from power law indicate:
        - Bottleneck effect (pile-up before dissipation)
        - Intermittency (non-Gaussian statistics)
        - Anisotropy (different scalings for k⊥ vs k∥)
    """
    # Convert to numpy for matplotlib
    k = np.array(k)
    E_k = np.array(E_k)

    # Filter out zero/negative values for log scale
    valid = (k > 0) & (E_k > 0)
    k = k[valid]
    E_k = E_k[valid]

    fig, ax = plt.subplots(figsize=figsize)

    # Plot spectrum
    ax.loglog(k, E_k, 'b-', linewidth=2, label=f'E({spectrum_type})')

    # Add reference slope if requested
    if reference_slope is not None:
        # Choose reference point in middle of spectrum
        k_ref = k[len(k) // 2]
        E_ref = E_k[len(E_k) // 2]

        # Create reference line over visible range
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


def plot_energy_spectrum_2d(
    k_perp: Array,
    k_par: Array,
    E_2d: Array,
    critical_balance: bool = True,
    figsize: Tuple[float, float] = (10, 8),
    filename: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Plot 2D anisotropic energy spectrum E(k⊥, k∥) as a colormap.

    Shows energy distribution in the (k⊥, k∥) plane on log-log axes
    with optional critical balance reference line k∥ ~ k⊥^(2/3).

    Args:
        k_perp: Perpendicular wavenumber bin centers [n_perp_bins]
        k_par: Parallel wavenumber values [n_kpar]
        E_2d: 2D energy spectrum [n_perp_bins, n_kpar]
        critical_balance: If True, overlay k∥ ~ k⊥^(2/3) reference line
        figsize: Figure size in inches
        filename: If provided, save figure to this path
        show: If True, display figure interactively
    """
    k_perp = np.array(k_perp)
    k_par = np.array(k_par)
    E_2d = np.array(E_2d)

    # Skip k∥=0 for log scale (keep in returned data but don't plot)
    if k_par[0] == 0.0 and len(k_par) > 1:
        k_par_plot = k_par[1:]
        E_2d_plot = E_2d[:, 1:]
    else:
        k_par_plot = k_par
        E_2d_plot = E_2d

    # Filter positive k⊥ for log scale
    kp_mask = k_perp > 0
    k_perp_plot = k_perp[kp_mask]
    E_2d_plot = E_2d_plot[kp_mask, :]

    # Mask zeros for LogNorm
    E_plot = np.where(E_2d_plot > 0, E_2d_plot, np.nan)
    finite = E_plot[np.isfinite(E_plot)]
    if len(finite) == 0:
        warnings.warn("No positive energy values to plot")
        return

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.pcolormesh(
        k_perp_plot, k_par_plot, E_plot.T,
        norm=LogNorm(vmin=finite.min(), vmax=finite.max()),
        cmap='viridis', shading='auto',
    )
    plt.colorbar(im, ax=ax, label='E(k⊥, k∥)')

    if critical_balance and len(k_perp_plot) > 1 and len(k_par_plot) > 1:
        kp_line = np.logspace(
            np.log10(k_perp_plot[0]),
            np.log10(k_perp_plot[-1]),
            50,
        )
        # Normalize so line passes through middle of plot
        kp_ref = k_perp_plot[len(k_perp_plot) // 2]
        kpar_ref = k_par_plot[len(k_par_plot) // 3]
        kpar_line = kpar_ref * (kp_line / kp_ref) ** (2.0 / 3.0)
        ax.plot(kp_line, kpar_line, 'w--', linewidth=2,
                label='k∥ ~ k⊥^(2/3)')
        ax.legend(fontsize=10)

    ax.set_xlabel('k⊥', fontsize=12)
    ax.set_ylabel('k∥', fontsize=12)
    ax.set_title('2D Energy Spectrum E(k⊥, k∥)', fontsize=14)
    ax.set_xscale('log')
    ax.set_yscale('log')

    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')

    if show:
        plt.show()
        plt.close()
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
    """
    Visualize magnetic field line trajectories in 3D.

    Traces multiple field lines and shows their wandering in (x, y) plane
    as a function of z. Creates side-by-side 3D and 2D projections.

    Args:
        state: KRMHD state to trace field lines from
        n_lines: Number of field lines to trace (default: 10)
        padding_factor: Fine grid resolution (default: 2)
        figsize: Figure size in inches (width, height)
        filename: If provided, save figure to this path
        show: If True, display figure interactively

    Example:
        >>> plot_field_lines(state, n_lines=20)
        >>> plot_field_lines(state, filename='field_lines.png', show=False)

    Physics:
        Field line wandering amplitude δr⊥ ~ (δB⊥/B₀) × Lz shows:
        - Straight lines: Weak turbulence (δB⊥ << B₀)
        - Strong wandering: Strong turbulence (δB⊥ ~ B₀)
        - Random walk statistics: Field line diffusion

    Performance:
        Optimized to compute B field components once for all field lines.
        For n_lines=20: 3 expensive operations instead of 60 (~20× speedup).
        Uses internal _follow_field_line_from_B() helper with precomputed B.
    """
    grid = state.grid

    # Sample starting points uniformly
    x_starts = np.linspace(0, grid.Lx, n_lines, endpoint=False)
    y_starts = np.linspace(0, grid.Ly, n_lines, endpoint=False)

    # Create figure with 3D and 2D views
    fig = plt.figure(figsize=figsize)
    ax3d = fig.add_subplot(121, projection='3d')
    ax2d = fig.add_subplot(122)

    # Compute B field components ONCE for all field lines (major performance optimization)
    B_components = compute_magnetic_field_components(state, padding_factor)

    # Trace field lines using precomputed B components
    for i in range(n_lines):
        x0 = x_starts[i]
        y0 = y_starts[i]

        # Use internal helper with precomputed B (n_lines× faster than follow_field_line)
        trajectory = _follow_field_line_from_B(
            B_components, state.grid, x0, y0, padding_factor=padding_factor
        )

        # Convert to numpy for plotting
        traj_np = np.array(trajectory)
        x_traj = traj_np[:, 0]
        y_traj = traj_np[:, 1]
        z_traj = traj_np[:, 2]

        # 3D plot
        ax3d.plot(x_traj, y_traj, z_traj, alpha=0.7, linewidth=1)

        # 2D projection (x-y plane)
        ax2d.plot(x_traj, y_traj, alpha=0.7, linewidth=1)

    # Format 3D plot
    ax3d.set_xlabel('x')
    ax3d.set_ylabel('y')
    ax3d.set_zlabel('z')
    ax3d.set_title('Field Line Trajectories (3D)')
    ax3d.set_xlim(0, grid.Lx)
    ax3d.set_ylim(0, grid.Ly)
    ax3d.set_zlim(-grid.Lz/2, grid.Lz/2)

    # Format 2D plot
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
    """
    Compare E(k∥) vs E(kz) spectra side-by-side.

    Shows the difference between true field-line-following k∥ and simple kz.
    In turbulent plasmas with δB⊥ ~ B₀, these can differ significantly.

    Args:
        state: KRMHD state to analyze
        padding_factor: Fine grid resolution (default: 2)
        figsize: Figure size in inches (width, height)
        filename: If provided, save figure to this path
        show: If True, display figure interactively

    Example:
        >>> plot_parallel_spectrum_comparison(state)

    Physics:
        - E(kz): Energy vs wavenumber in z-direction
        - E(k∥): Energy vs wavenumber along curved field lines
        - Difference: Measures effect of field line curvature
        - Expected: E(k∥) < E(kz) for passive scalars (no parallel cascade)

    Note:
        This function requires the true k∥ spectrum diagnostic, which needs
        to be implemented. For now, we'll just plot the kz spectrum twice
        as a placeholder.
    """
    grid = state.grid

    # Compute kz spectrum (simple)
    kz, E_kz = energy_spectrum_parallel(state)  # This is actually E(kz)

    # TODO: Implement true field-line k∥ spectrum
    # For now, use placeholder
    k_parallel = kz
    E_parallel = E_kz

    # Create side-by-side plots
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Convert to numpy
    kz = np.array(kz)
    E_kz = np.array(E_kz)
    k_parallel = np.array(k_parallel)
    E_parallel = np.array(E_parallel)

    # Filter positive values for log scale
    valid_kz = (kz > 0) & (E_kz > 0)
    valid_kpar = (k_parallel > 0) & (E_parallel > 0)

    # Plot E(kz)
    axes[0].semilogy(kz[valid_kz], E_kz[valid_kz], 'b-', linewidth=2)
    axes[0].set_xlabel('kz', fontsize=12)
    axes[0].set_ylabel('E(kz)', fontsize=12)
    axes[0].set_title('Simple kz Spectrum', fontsize=13)
    axes[0].grid(True, alpha=0.3)

    # Plot E(k∥)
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


# =============================================================================
# Phase Mixing Diagnostics (Hermite Moment Flux)
# =============================================================================

# Note on JIT Compilation Architecture:
# With KRMHDState and SpectralGrid registered as JAX pytrees, diagnostic functions
# can be JIT-compiled directly while accepting these Pydantic models as inputs.
#
# This provides:
# - Clean API: Functions directly accept KRMHDState objects
# - Performance: Eliminates wrapper function overhead
# - Simplicity: No need for separate JIT helper functions
# - Compatibility: Works seamlessly with jax.jit, jax.vmap, and jax.tree_map


def hermite_flux(state: KRMHDState) -> Array:
    """
    Compute the per-mode Hermite free-energy flux from moment m to m+1.

        F_{m+½,k} = √βᵢ · pₘ · √((m+1)/2) · Re[gₘ*(k) · (∇∥gₘ₊₁)(k)]

    with the full field-line derivative ∇∥ = ∂z + {Ψ, ·} and Ψ = (z⁺ - z⁻)/2.
    The weights are p₀ = 1 - 1/Λ and pₘ = 1 for m ≥ 1.

    Args:
        state: KRMHD state with Hermite moments g[Nz, Ny, Nx//2+1, M+1]

    Returns:
        flux: Hermite flux array, shape [Nz, Ny, Nx//2+1, M]
              flux[:,:,:,m] is the free-energy flux from moment m to m+1
              Positive flux → phase mixing (energy flows to higher m)
              Negative flux → phase unmixing (energy flows back to lower m)

    Physics:
        The hierarchy evolved by physics.g_rhs couples
        moments m and m+1 through √βᵢ·√((m+1)/2)·∇∥ (with the (1 - 1/Λ)
        factor on the g₁ ← g₀ link). The free energy
        W = ½[(1 - 1/Λ)|g₀|² + Σ_{m≥1} |gₘ|²] then obeys, per moment,

            d/dt ½pₘ⟨|gₘ|²⟩ = F_{m-½} - F_{m+½} + (advection, dissipation)

        with F_{m+½} = Σₖ w_k F_{m+½,k} (w_k the rfft mode weights). The
        {Φ, ·} advection term integrates to zero over the box.

        The flux does not depend on the truncation closure. Under
        closure="symmetric" the budget of the last moment holds with the
        weight p_M = √M/(√M + √(M+1)) of hermite_free_energy(closure=
        "symmetric"): d/dt ½p_M⟨|g_M|²⟩ = F_{M-½}, because p_M times the
        g_M ← g_(M-1) coupling √(M/2) + √((M+1)/2) equals √(M/2). No link
        coefficient involves p_M, so the expression below is unchanged.

        Both parts of ∇∥ are needed. The ∂z part alone, ik_z gₘ₊₁, gives
        -k_z·Im[gₘ₊₁·gₘ*]. The {Ψ, ·} part carries the transfer along the
        perturbed field and is comparable to the backward flux once the
        turbulence is not weak (Issue #159).

        Phase mixing cascade:
        - Positive F: Energy flows from m → m+1 (fine-scale generation)
        - Negative F: Energy flows from m+1 → m (coarse-graining)

    Example:
        >>> flux = hermite_flux(state)
        >>> # Net flux through each moment transition
        >>> flux_net = jnp.sum(flux, axis=(0, 1, 2))  # [M]

    References:
        - Thesis §2.5.3, Eq 2.30 - Hermite moment flux definition
        - Schekochihin et al. (2016) J. Plasma Phys. 82:905820212
          "Phase mixing versus nonlinear advection in drift-kinetic turbulence"
        - Adkins & Schekochihin (2018) J. Plasma Phys. 84:905840107
          "A solvable model of Vlasov-kinetic plasma turbulence"

    Note:
        - The per-mode values are not rfft-weighted. Weight kx>0 modes by 2
          (kx=0 and Nyquist by 1) when summing over k.
        - Flux is real-valued.
        - Shape: [Nz, Ny, Nx//2+1, M] for M moment transitions.
        - Cost: one Poisson bracket per moment transition.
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
    """
    Helper function to compute energy with proper rfft mode weighting.

    Handles the correct accounting for rfft format where:
    - kx=0 plane: counted once (real modes)
    - kx=Nyquist plane: counted once (for even Nx, it's real)
    - kx>0 (non-Nyquist): counted twice (complex conjugate pairs)

    Args:
        field_squared: |field|² array, shape [..., Nx//2+1, ...]
        mask: Optional boolean mask to select subset of modes
        grid: Spectral grid for Nx information
        sum_axes: Axes to sum over (e.g., (0, 1) for z, y)
                  IMPORTANT: Must NOT include kx axis (axis 2). This function
                  handles the kx summation separately to properly weight rfft modes.
                  Typical usage: sum_axes=(0, 1) to sum over z and y dimensions,
                  leaving the moment dimension (if present) and handling kx internally.

    Returns:
        Properly weighted energy sum

    Note:
        This helper reduces code duplication across hermite_moment_energy(),
        phase_mixing_energy(), and phase_unmixing_energy().
    """
    # Apply mask if provided
    if mask is not None:
        field_squared = field_squared * mask

    # Determine which axis corresponds to kx
    # Assume kx is axis 2 for shapes like [Nz, Ny, Nx//2+1, ...]
    # This assumption relies on the rfft convention: rfft(x-axis) → kx
    kx_axis = 2

    # Validate dimensionality assumption
    assert field_squared.ndim >= 3, \
        f"Expected at least 3D array for rfft weighting, got {field_squared.ndim}D"

    # Energy from kx=0 plane (always counted once)
    energy_kx0 = jnp.sum(
        jnp.take(field_squared, 0, axis=kx_axis),
        axis=sum_axes
    )

    if grid.Nx % 2 == 0:
        # Even Nx: Nyquist mode at kx=Nx/2 (last index), counted once
        energy_kx_nyquist = jnp.sum(
            jnp.take(field_squared, -1, axis=kx_axis),
            axis=sum_axes
        )

        # kx>0 (excluding Nyquist): counted twice
        # Need to slice along kx axis and sum over it plus other axes
        slices = [slice(None)] * field_squared.ndim
        slices[kx_axis] = slice(1, -1)
        field_squared_middle = field_squared[tuple(slices)]

        # Sum over kx and other specified axes
        sum_axes_with_kx = tuple(ax if ax < kx_axis else ax for ax in sum_axes) + (kx_axis,)
        energy_kx_pos = jnp.sum(field_squared_middle, axis=sum_axes_with_kx)

        energy = energy_kx0 + 2.0 * energy_kx_pos + energy_kx_nyquist
    else:
        # Odd Nx: No Nyquist mode, kx>0 all counted twice
        slices = [slice(None)] * field_squared.ndim
        slices[kx_axis] = slice(1, None)
        field_squared_pos = field_squared[tuple(slices)]

        sum_axes_with_kx = tuple(ax if ax < kx_axis else ax for ax in sum_axes) + (kx_axis,)
        energy_kx_pos = jnp.sum(field_squared_pos, axis=sum_axes_with_kx)

        energy = energy_kx0 + 2.0 * energy_kx_pos

    return energy


def hermite_moment_energy(state: KRMHDState, account_for_rfft: bool = True) -> Array:
    """
    Compute the per-moment Hermite spectrum: Eₘ = ∑ₖ |gₘ,ₖ|².

    Returns the distribution of |gₘ|² across Hermite moments, showing how
    fluctuation amplitude is distributed in velocity space.

    IMPORTANT: This is the per-moment SPECTRUM ∑ₖ|gₘ,ₖ|², NOT the conserved
    free energy. For Λ ≠ ∞ the parallel streaming matrix T is asymmetric in
    its (0,1) block (T[1,0] carries the (1 - 1/Λ) kinetic correction), so the
    unweighted total ∑ₘ Eₘ is NOT conserved by the streaming dynamics. The
    conserved quadratic invariant weights the m=0 moment by w₀ = 1 - 1/Λ —
    use hermite_free_energy() for free-energy budgets.

    Args:
        state: KRMHD state with Hermite moments g[Nz, Ny, Nx//2+1, M+1]
        account_for_rfft: If True, properly weight rfft modes (default: True)

    Returns:
        energy: Array of shape [M+1] containing energy in each moment
                energy[m] = ∑ₖ |gₘ,ₖ|² (summed over all k-space)

    Physics:
        The energy in each Hermite moment represents the amplitude of
        velocity-space structure at scale m:
        - m=0: Density fluctuations (v-independent)
        - m=1: Parallel velocity fluctuations
        - m≥2: Higher-order velocity-space structure

        In kinetic turbulence:
        - Phase mixing cascade: Energy flows to high m
        - Collision damping: High m are exponentially damped
        - Convergence: E_M << E_0 ensures valid truncation

    Example:
        >>> E_m = hermite_moment_energy(state)
        >>> # Plot energy vs moment
        >>> plt.semilogy(range(state.M+1), E_m)
        >>> plt.xlabel('Hermite moment m')
        >>> plt.ylabel('Energy E_m')

    Note:
        Uses proper rfft accounting:
        - kx=0 plane counted once (real modes)
        - kx=Nyquist plane counted once (for even Nx, it's real)
        - kx>0 (non-Nyquist) planes counted twice (complex conjugate pairs)
        - Ensures proper Parseval's theorem: ∑Eₘ = E_total
    """
    M = state.M
    g = state.g  # Shape: [Nz, Ny, Nx//2+1, M+1]
    grid = state.grid

    # Compute |gₘ|² for all moments
    g_squared = jnp.abs(g) ** 2  # Shape: [Nz, Ny, Nx//2+1, M+1]

    if account_for_rfft:
        # Use helper function for proper rfft mode weighting
        energy = _compute_rfft_weighted_energy(
            g_squared,
            mask=None,  # No mask - sum all modes
            grid=grid,
            sum_axes=(0, 1),  # Sum over z, y (keep moment axis)
        )
    else:
        # Simple sum without rfft correction (for testing/debugging)
        energy = jnp.sum(g_squared, axis=(0, 1, 2))  # Shape: [M+1]

    return energy


def hermite_free_energy(
    state: KRMHDState,
    account_for_rfft: bool = True,
    closure: str = "zero",
) -> float:
    """
    Compute the Λ-weighted Hermite free energy W = ∑ₘ wₘ ∑ₖ |gₘ,ₖ|².

    This is the quadratic invariant of the Hermite hierarchy, with weights
    (hermite.free_energy_weights)

        w₀ = 1 - 1/Λ,    wₘ = 1  for 1 ≤ m < M,
        w_M = 1                          closure = "zero"
        w_M = √M / (√M + √(M+1))         closure = "symmetric"

    Unlike the unweighted sum of hermite_moment_energy() (which is the
    per-moment spectrum, not an invariant), W is exactly conserved by the
    inviscid, collisionless dynamics, provided `closure` matches the closure
    the state is evolved with (the `closure` argument of gandalf_step /
    krmhd_rhs, or config.physics.closure).

    Derivation (detailed balance):
        The linear parallel streaming term is

            dgₘ/dt = -i·√βᵢ·k∥·∑ₙ T[m,n]·gₙ

        with the tridiagonal coupling matrix T from
        hermite.compute_streaming_matrix(M, Λ, closure):

            T[0,1] = √(1/2),  T[1,0] = (1 - 1/Λ)/√2,  T[1,2] = 1,
            T[m,m+1] = √((m+1)/2),  T[m,m-1] = √(m/2)   (m ≥ 2),

        and, for closure = "symmetric" (g_(M+1) = g_(M-1)),
        T[M,M-1] = √(M/2) + √((M+1)/2).

        Requiring d/dt ∑ₘ wₘ|gₘ|² = 0 for ALL g and k∥ gives the
        detailed-balance condition wₘ·T[m,n] = wₙ·T[n,m] for every pair.
        Under the zero closure all m ≥ 1 pairs are already symmetric, so
        wₘ = wₙ there, and the only asymmetric pair is (0,1):

            w₀·√(1/2) = w₁·(1 - 1/Λ)/√2   ⇒   w₀ = (1 - 1/Λ)·w₁

        i.e. (up to an overall constant) w₀ = 1 - 1/Λ and wₘ≥₁ = 1. The
        symmetric closure also makes the (M-1, M) pair asymmetric:

            w_(M-1)·√(M/2) = w_M·[√(M/2) + √((M+1)/2)]
                ⇒   w_M = √M / (√M + √(M+1))  ≈ 1/2.

        The perpendicular advection terms {Φ, gₘ} conserve each moment's
        ∑ₖ|gₘ|² individually, and the field-line term {Ψ, ·} carries the
        same moment couplings as ∂z (including the closure), so W is an
        invariant of the full nonlinear hierarchy (absent collisions and
        dissipation). Collisions and resistive damping only remove free
        energy: dW/dt ≤ 0.

    Special cases:
        - Λ → ∞:  w₀ → 1, recovering the unweighted sum ∑ₘ Eₘ (zero closure)
        - Λ = 1:  w₀ = 0, g₀ decouples from the invariant (T[1,0] = 0)
        - Λ = -1: w₀ = 2 — the thesis-standard α = 1 case (the code's Λ
          relates to the thesis kinetic parameter via α = -1/Λ, see
          docs/HERMITE_CASCADE_INVESTIGATION.md). Free-energy budgets at
          α = 1 must weight the m = 0 moment by 2.

    Positivity:
        For 0 < Λ < 1 the weight w₀ is negative and W is not positive
        definite. That range lies outside the physical regime —
        hermite.compute_streaming_eigensystem() already rejects those Λ
        values via its complex-eigenvalue check — so for all usable Λ
        (Λ ≥ 1 or Λ < 0) the form is positive (semi-)definite, with the
        semi-definite boundary at Λ = 1 where g₀ carries zero weight.
        w_M > 0 for both closures.

    Args:
        state: KRMHD state with Hermite moments g[Nz, Ny, Nx//2+1, M+1]
        account_for_rfft: If True, properly weight rfft modes (default: True)
        closure: Hermite truncation closure the state is evolved with,
            "zero" (default, g_(M+1) = 0) or "symmetric" (g_(M+1) = g_(M-1)).
            The state does not record its closure, so pass the same value
            given to gandalf_step.

    Returns:
        W: Scalar free energy w₀·E₀ + ∑ₘ₌₁ᴹ wₘ·Eₘ

    Raises:
        ValueError: If closure is unknown, or closure = "symmetric" with
            M < 2 (the code defines the symmetric closure only for M ≥ 2;
            see hermite.validate_closure).

    Note:
        For M = 0 the sum degenerates to w₀·E₀ (defined, but the streaming
        hierarchy itself is trivial in that fluid-only limit). For M = 1
        only the zero closure exists, and W = w₀·E₀ + E₁.

    Example:
        >>> W = hermite_free_energy(state, closure="symmetric")
        >>> # Track free-energy budget during inviscid evolution
        >>> # (constant for eta = nu = 0 when closure matches gandalf_step)
    """
    weights = free_energy_weights(state.M, state.Lambda, closure)
    E_m = hermite_moment_energy(state, account_for_rfft)
    # Under the zero closure every tail weight is exactly 1 and w₀ is a Python
    # float, so the result is bit-identical to w₀·E₀ + ∑ₘ≥₁ Eₘ (pre-#164).
    # E_m[1:] is empty for M=0, so this degenerates cleanly to w₀·E₀.
    w0 = float(weights[0])
    w_tail = jnp.asarray(weights[1:], dtype=E_m.dtype)
    return float(w0 * E_m[0] + jnp.sum(w_tail * E_m[1:]))


def phase_mixing_energy(state: KRMHDState, m: int, account_for_rfft: bool = True) -> float:
    """
    Compute energy in phase-mixing modes at moment m.

    Phase-mixing modes are k-space modes where Γₘ,ₖ > 0, indicating
    energy flow from moment m to m+1 (fine-scale generation in v∥).

    Args:
        state: KRMHD state with Hermite moments
        m: Hermite moment index (0 ≤ m < M)
        account_for_rfft: If True, properly weight rfft modes (default: True)

    Returns:
        E_mixing: Total energy in modes where Γₘ,ₖ > 0

    Physics:
        Phase mixing occurs when:
        - Landau resonance: particles at v∥ ~ ω/k∥ resonate with waves
        - Free streaming: particles with different v∥ dephase
        - Result: Energy cascades to higher m (finer velocity scales)

        Positive flux Γₘ,ₖ > 0 identifies modes undergoing phase mixing.

    Example:
        >>> E_mix = [phase_mixing_energy(state, m) for m in range(state.M)]
        >>> E_unmix = [phase_unmixing_energy(state, m) for m in range(state.M)]
        >>> # Total energy should equal sum
        >>> E_total = hermite_moment_energy(state)
        >>> assert jnp.allclose(E_mix + E_unmix, E_total[:-1])

    Note:
        - Returns energy at moment m, not the flux itself
        - Complementary to phase_unmixing_energy()
        - Together they partition E_m into mixing/unmixing components

    Performance:
        If computing both phase_mixing_energy() and phase_unmixing_energy()
        for the same moment, consider computing hermite_flux() once and
        implementing a custom function that uses the cached flux to avoid
        redundant computation.
    """
    # Validate moment index
    if m >= state.M:
        raise ValueError(f"Moment index m={m} must be < M={state.M}")

    # Compute flux at moment transition m → m+1
    flux = hermite_flux(state)  # Shape: [Nz, Ny, Nx//2+1, M]
    flux_m = flux[:, :, :, m]   # Shape: [Nz, Ny, Nx//2+1]

    # Identify phase-mixing modes: Γₘ,ₖ > 0
    mixing_mask = flux_m > 0.0  # Boolean mask: [Nz, Ny, Nx//2+1]

    # Extract energy at moment m for these modes
    g_m = state.g[:, :, :, m]  # Shape: [Nz, Ny, Nx//2+1]
    g_m_squared = jnp.abs(g_m) ** 2

    if account_for_rfft:
        # Add a dummy axis to make it 4D for the helper: [Nz, Ny, Nx//2+1, 1]
        g_m_squared_4d = g_m_squared[:, :, :, jnp.newaxis]
        mixing_mask_4d = mixing_mask[:, :, :, jnp.newaxis]

        # Use helper function for proper rfft mode weighting
        energy_array = _compute_rfft_weighted_energy(
            g_m_squared_4d,
            mask=mixing_mask_4d,
            grid=state.grid,
            sum_axes=(0, 1),  # Sum over z, y (keep dummy moment axis)
        )
        # Extract scalar from [1] array
        E_mixing = float(energy_array[0])
    else:
        # Simple sum
        E_mixing = float(jnp.sum(g_m_squared * mixing_mask))

    return E_mixing


def phase_unmixing_energy(state: KRMHDState, m: int, account_for_rfft: bool = True) -> float:
    """
    Compute energy in phase-unmixing modes at moment m.

    Phase-unmixing modes are k-space modes where Γₘ,ₖ < 0, indicating
    energy flow from moment m+1 back to m (coarse-graining in v∥).

    Args:
        state: KRMHD state with Hermite moments
        m: Hermite moment index (0 ≤ m < M)
        account_for_rfft: If True, properly weight rfft modes (default: True)

    Returns:
        E_unmixing: Total energy in modes where Γₘ,ₖ < 0

    Physics:
        Phase unmixing (or "anti-phase-mixing") occurs when:
        - Nonlinear advection: E×B drifts couple velocity moments
        - Plasma echo: coherent particle response to stochastic forcing
        - Result: Energy returns to lower m (coarser velocity scales)

        Negative flux Γₘ,ₖ < 0 identifies modes undergoing phase unmixing.

        Competition: In steady-state turbulence, phase mixing and unmixing
        balance, creating a stationary spectrum |gₘ|² vs m.

    Example:
        >>> # Analyze phase mixing vs unmixing
        >>> for m in range(state.M):
        ...     E_mix = phase_mixing_energy(state, m)
        ...     E_unmix = phase_unmixing_energy(state, m)
        ...     ratio = E_mix / (E_mix + E_unmix)
        ...     print(f"m={m}: {ratio:.2%} mixing, {1-ratio:.2%} unmixing")

    References:
        - Schekochihin et al. (2016) - "Anti-phase-mixing" and plasma echo
        - Adkins & Schekochihin (2018) - Flux suppression in solvable model

    Note:
        - Complementary to phase_mixing_energy()
        - Together: E_m = E_mixing(m) + E_unmixing(m)
        - Sign convention: Γₘ,ₖ < 0 means flux from m+1 → m

    Performance:
        If computing both phase_mixing_energy() and phase_unmixing_energy()
        for the same moment, consider computing hermite_flux() once and
        implementing a custom function that uses the cached flux to avoid
        redundant computation.
    """
    # Validate moment index
    if m >= state.M:
        raise ValueError(f"Moment index m={m} must be < M={state.M}")

    # Compute flux at moment transition m → m+1
    flux = hermite_flux(state)  # Shape: [Nz, Ny, Nx//2+1, M]
    flux_m = flux[:, :, :, m]   # Shape: [Nz, Ny, Nx//2+1]

    # Identify phase-unmixing modes: Γₘ,ₖ < 0
    unmixing_mask = flux_m < 0.0  # Boolean mask: [Nz, Ny, Nx//2+1]

    # Extract energy at moment m for these modes
    g_m = state.g[:, :, :, m]  # Shape: [Nz, Ny, Nx//2+1]
    g_m_squared = jnp.abs(g_m) ** 2

    if account_for_rfft:
        # Add a dummy axis to make it 4D for the helper: [Nz, Ny, Nx//2+1, 1]
        g_m_squared_4d = g_m_squared[:, :, :, jnp.newaxis]
        unmixing_mask_4d = unmixing_mask[:, :, :, jnp.newaxis]

        # Use helper function for proper rfft mode weighting
        energy_array = _compute_rfft_weighted_energy(
            g_m_squared_4d,
            mask=unmixing_mask_4d,
            grid=state.grid,
            sum_axes=(0, 1),  # Sum over z, y (keep dummy moment axis)
        )
        # Extract scalar from [1] array
        E_unmixing = float(energy_array[0])
    else:
        # Simple sum
        E_unmixing = float(jnp.sum(g_m_squared * unmixing_mask))

    return E_unmixing


# =============================================================================
# Phase Mixing Visualization Functions
# =============================================================================


def plot_hermite_flux_spectrum(
    state: KRMHDState,
    figsize: Tuple[float, float] = (10, 6),
    filename: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Plot total Hermite flux vs moment transition m → m+1.

    Shows the net energy flux through each moment transition, summed over
    all k-space modes. Positive flux indicates net phase mixing (energy
    flows to higher m), negative indicates net phase unmixing.

    Args:
        state: KRMHD state with Hermite moments
        figsize: Figure size in inches (width, height)
        filename: If provided, save figure to this path
        show: If True, display figure interactively

    Example:
        >>> plot_hermite_flux_spectrum(state)
        >>> # Should show flux pattern characteristic of kinetic cascade

    Physics:
        The total flux Γ_total(m) = ∑ₖ |Γₘ,ₖ| shows the strength of
        phase mixing at each moment transition:
        - Large positive: Strong phase mixing (cascade to high m)
        - Near zero: Balance between mixing and unmixing
        - Large negative: Strong phase unmixing (return to low m)

        In steady-state turbulence, flux may show:
        - Positive at low m (energy injection)
        - Negative at high m (collision damping)
        - Oscillations (competition between physics)
    """
    # Compute flux
    flux = hermite_flux(state)  # Shape: [Nz, Ny, Nx//2+1, M]
    M = state.M

    # Sum flux over k-space for each moment transition
    # Note: Flux can be positive or negative, so we sum (not abs)
    flux_total = jnp.sum(flux, axis=(0, 1, 2))  # Shape: [M]

    # Convert to numpy for plotting
    flux_total = np.array(flux_total)
    moments = np.arange(M)

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Plot total flux
    ax.plot(moments, flux_total, 'b-o', linewidth=2, markersize=6, label='Total flux')
    ax.axhline(0, color='k', linestyle='--', linewidth=1, alpha=0.5)

    ax.set_xlabel('Moment transition (m → m+1)', fontsize=12)
    ax.set_ylabel('Total flux Γₘ', fontsize=12)
    ax.set_title(f'Hermite Moment Flux at t = {state.time:.3f}', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Add annotation explaining sign
    ax.text(0.02, 0.98, 'Positive: phase mixing (m → m+1)\nNegative: phase unmixing (m+1 → m)',
            transform=ax.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')

    if show:
        plt.show()
        plt.close()
    else:
        plt.close()


def plot_hermite_moment_energy(
    state: KRMHDState,
    figsize: Tuple[float, float] = (10, 6),
    filename: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Plot energy distribution across Hermite moments.

    Shows how energy is distributed in velocity space, decomposed into
    phase-mixing and phase-unmixing components.

    Args:
        state: KRMHD state with Hermite moments
        figsize: Figure size in inches (width, height)
        filename: If provided, save figure to this path
        show: If True, display figure interactively

    Example:
        >>> plot_hermite_moment_energy(state)
        >>> # Should show exponential decay at high m (collision damping)

    Physics:
        The energy spectrum E_m vs m characterizes velocity-space structure:
        - E_0: Density fluctuations (v-independent)
        - E_1: Parallel velocity fluctuations
        - E_m (m≥2): Higher-order velocity structure

        Expected features:
        - Power-law at low m: E_m ∝ m^(-α) (kinetic cascade)
        - Exponential decay at high m: collision damping
        - Convergence: E_M << E_0 (valid truncation)

        Decomposition:
        - E_mixing: Energy in modes with positive flux
        - E_unmixing: Energy in modes with negative flux
        - E_total = E_mixing + E_unmixing
    """
    M = state.M
    moments = np.arange(M + 1)

    # Compute total energy per moment
    E_total = hermite_moment_energy(state)
    E_total = np.array(E_total)

    # Compute flux once for efficiency (avoid 2M redundant computations)
    flux = hermite_flux(state)  # Shape: [Nz, Ny, Nx//2+1, M]

    # Compute mixing/unmixing energies using cached flux
    E_mixing = np.zeros(M)
    E_unmixing = np.zeros(M)
    for m in range(M):
        flux_m = flux[:, :, :, m]
        g_m = state.g[:, :, :, m]
        g_m_squared = jnp.abs(g_m) ** 2

        # Mixing: flux > 0
        mixing_mask = flux_m > 0.0
        g_m_squared_4d = g_m_squared[:, :, :, jnp.newaxis]
        mixing_mask_4d = mixing_mask[:, :, :, jnp.newaxis]
        energy_array = _compute_rfft_weighted_energy(
            g_m_squared_4d,
            mask=mixing_mask_4d,
            grid=state.grid,
            sum_axes=(0, 1),
        )
        E_mixing[m] = float(energy_array[0])

        # Unmixing: flux < 0
        unmixing_mask = flux_m < 0.0
        unmixing_mask_4d = unmixing_mask[:, :, :, jnp.newaxis]
        energy_array = _compute_rfft_weighted_energy(
            g_m_squared_4d,
            mask=unmixing_mask_4d,
            grid=state.grid,
            sum_axes=(0, 1),
        )
        E_unmixing[m] = float(energy_array[0])

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Plot energy spectra on log scale
    ax.semilogy(moments, E_total, 'k-o', linewidth=2, markersize=6, label='Total E_m')
    ax.semilogy(moments[:-1], E_mixing, 'b-s', linewidth=1.5, markersize=5,
                alpha=0.7, label='Mixing modes')
    ax.semilogy(moments[:-1], E_unmixing, 'r-^', linewidth=1.5, markersize=5,
                alpha=0.7, label='Unmixing modes')

    ax.set_xlabel('Hermite moment m', fontsize=12)
    ax.set_ylabel('Energy E_m', fontsize=12)
    ax.set_title(f'Hermite Moment Energy Spectrum at t = {state.time:.3f}', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which='both')

    # Add convergence check
    if M >= 2 and E_total[0] > 0:
        convergence_ratio = E_total[M] / E_total[0]
        ax.text(0.98, 0.02, f'Convergence: E_{M}/E_0 = {convergence_ratio:.2e}',
                transform=ax.transAxes, fontsize=9, ha='right',
                bbox=dict(boxstyle='round', facecolor='lightgreen' if convergence_ratio < 1e-3 else 'yellow', alpha=0.5))

    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')

    if show:
        plt.show()
        plt.close()
    else:
        plt.close()


def plot_phase_mixing_2d(
    state: KRMHDState,
    m: int,
    kz_index: int = 0,
    figsize: Tuple[float, float] = (10, 8),
    filename: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Plot 2D map of Hermite flux in (kx, ky) plane at fixed kz and moment m.

    Visualizes the spatial structure of phase mixing in perpendicular
    wavenumber space. Shows which k⊥ modes are undergoing phase mixing
    (positive flux) vs phase unmixing (negative flux).

    Args:
        state: KRMHD state with Hermite moments
        m: Moment transition to visualize (0 ≤ m < M)
        kz_index: Index of kz plane to plot (default: 0, which is kz=0 if centered)
        figsize: Figure size in inches (width, height)
        filename: If provided, save figure to this path
        show: If True, display figure interactively

    Example:
        >>> # Plot flux at first moment transition, kz=0 plane
        >>> plot_phase_mixing_2d(state, m=0, kz_index=state.grid.Nz//2)

    Physics:
        The 2D flux map Γₘ(kx, ky) at fixed kz shows:
        - Red/positive: Modes with phase mixing (energy to higher m)
        - Blue/negative: Modes with phase unmixing (energy to lower m)
        - Spatial patterns: May show anisotropy, resonances, or structures

        Physical interpretation:
        - Uniform sign: Coherent phase mixing/unmixing
        - Checkerboard: Competition between processes
        - Radial dependence: Scale-dependent cascade
    """
    if m >= state.M:
        raise ValueError(f"Moment index m={m} must be < M={state.M}")

    grid = state.grid

    # Compute flux
    flux = hermite_flux(state)  # Shape: [Nz, Ny, Nx//2+1, M]
    flux_2d = flux[kz_index, :, :, m]  # Shape: [Ny, Nx//2+1]

    # Convert to numpy for plotting
    flux_2d = np.array(flux_2d)

    # Create kx, ky meshgrid for plotting
    # Note: rfft format means kx only goes to Nx//2+1
    kx = np.array(grid.kx)
    ky = np.array(grid.ky)
    KX, KY = np.meshgrid(kx, ky)

    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Plot 2D flux map
    vmax = np.max(np.abs(flux_2d))
    im1 = ax1.pcolormesh(KX, KY, flux_2d, cmap='RdBu_r', shading='auto',
                         vmin=-vmax, vmax=vmax)
    ax1.set_xlabel('kx', fontsize=12)
    ax1.set_ylabel('ky', fontsize=12)
    ax1.set_title(f'Flux Γ_{m}(kx, ky) at kz={grid.kz[kz_index]:.2f}', fontsize=13)
    ax1.set_aspect('equal')
    plt.colorbar(im1, ax=ax1, label='Flux Γₘ')

    # Plot 1D radial profile: Γ(k⊥) averaged in shells
    # Compute k⊥ = √(kx² + ky²)
    k_perp = np.sqrt(KX**2 + KY**2)
    k_perp_max = np.max(k_perp)
    n_bins = min(32, grid.Nx // 4)
    k_perp_bins = np.linspace(0, k_perp_max, n_bins + 1)
    k_perp_centers = 0.5 * (k_perp_bins[:-1] + k_perp_bins[1:])

    # Bin flux by k⊥
    flux_radial = np.zeros(n_bins)
    for i in range(n_bins):
        mask = (k_perp >= k_perp_bins[i]) & (k_perp < k_perp_bins[i + 1])
        if np.any(mask):
            flux_radial[i] = np.mean(flux_2d[mask])

    ax2.plot(k_perp_centers, flux_radial, 'b-o', linewidth=2, markersize=5)
    ax2.axhline(0, color='k', linestyle='--', linewidth=1, alpha=0.5)
    ax2.set_xlabel('k⊥', fontsize=12)
    ax2.set_ylabel('Radially averaged Γₘ', fontsize=12)
    ax2.set_title(f'Radial Profile at kz={grid.kz[kz_index]:.2f}', fontsize=13)
    ax2.grid(True, alpha=0.3)

    plt.suptitle(f'Phase Mixing Flux: Moment {m} → {m+1} at t = {state.time:.3f}',
                 fontsize=14)
    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')

    if show:
        plt.show()
        plt.close()
    else:
        plt.close()
