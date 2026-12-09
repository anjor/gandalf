"""Multirate Lawson-RK4 over the phase-velocity slices (Issue #191, item 1).

Slice j of the Hermite hierarchy is a passive scalar advected by
Φ + √β_i λ_j Ψ (_slice_advection_rhs), and max|λ_j| grows like √(2M), so under
lawson_rk4 most slices move much slower than the one that sets dt. One macro
step H of scheme="lawson_rk4_multirate":

- z± advance by H with lawson_rk4's Lawson midpoint RK2 (_elsasser_midpoint),
  giving z± at t, t + H/2 (the Euler predictor) and t + H.
- Slice j takes n_j Lawson-RK4 substeps of H/n_j, with
      n_j = ceil(H·v_j / (C·Δ)),  v_j = max over space of |∇⊥(Φ + √β_i λ_j Ψ)|
  at time t, Δ = min(Δx, Δy, Δz) and C the substep Courant number:
  compute_cfl_timestep's Courant rule slice by slice. Slices with the same n_j
  form one rate class.
- Φ and Ψ at the substep stage times come from the quadratic in time through
  the three z± states, applied to their real-space gradients (no FFTs).
- Collisions, resistive and k_z damping act once per macro step, as in lawson_rk4.

docs/multirate_slices_study.md ("The scheme") derives the following and
measures stability, order, conservation and cost. The scheme is second order,
like z±, and at n_j = 1 it is lawson_rk4's step to round-off. Interpolating z±
also interpolates the Alfvén phase exp(±i k_z t), with relative error below
0.008·(k_z H)³: at most 0.2% at C = 0.3.
C ≤ 0.955 keeps every substep inside RK4's limit h_j·ρ_j ≤ 2√2 for a frozen
flow. H must still satisfy the Elsasser and v_A terms of
compute_cfl_timestep(mode="multirate"): z± use midpoint RK2, which needs
dissipation at its own Courant limit, as in imex_rk222.

The Courant rule is loose: in developed turbulence every ρ_j is about
1.5·v_j/Δ, half the worst case k⊥,max·v_j. exact_substep_cfl turns each
slice's own radius into a Courant number C_j, the multirate form of
compute_cfl_timestep(mode="exact").

The step itself is timestepping._gandalf_step_lawson_rk4_multirate_jit, next
to the other schemes' kernels.
"""

import math
import warnings
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from krmhd.hermite import compute_streaming_eigensystem
from krmhd.physics import KRMHDState, phi_psi_gradients
from krmhd.timestepping import (
    RK4_IMAGINARY_AXIS_LIMIT,
    _slice_courant_speeds,
    _substep_counts,
    slice_advection_radius,
)

@partial(jax.jit, static_argnames=["Nz", "Ny", "Nx"])
def multirate_substeps(
    z_plus: Array,
    z_minus: Array,
    slice_speeds: Array,
    dt: float,
    substep_courant: float,
    kx: Array,
    ky: Array,
    Nz: int,
    Ny: int,
    Nx: int,
) -> Array:
    """Substeps n_j ([S], int32) that lawson_rk4_multirate gives each slice in a step of dt.

    z± are at the start of the step, slice_speeds = √β_i λ_j ([S]) and
    substep_courant = C·min(Δx, Δy, Δz), the largest h_j·v_j of a substep. Σ_j n_j
    is the step's count of slice updates; lawson_rk4 at the same dt makes S.
    """
    grads = phi_psi_gradients(z_plus, z_minus, kx, ky, Nz, Ny, Nx)
    return _substep_counts(_slice_courant_speeds(grads, slice_speeds), dt, substep_courant)


def exact_substep_cfl(
    state: KRMHDState, cfl_safety: float = 0.8, closure: str = "zero", tol: float = 1e-3
) -> np.ndarray:
    """Per-slice Courant numbers C_j from the exact radius of every slice.

    C_j = cfl_safety·2√2·v_j / (ρ_j·Δ), with ρ_j from slice_advection_radius and
    v_j = max|∇⊥(Φ + √β_i λ_j Ψ)| on `state`. Passed as gandalf_step(substep_cfl=C)
    or StepParams(substep_cfl=tuple(C)), it gives h_j·ρ_j ≤ cfl_safety·2√2 for
    every slice on `state`: the multirate form of compute_cfl_timestep(mode="exact").
    The entries follow the eigenvalues of
    compute_streaming_eigensystem(state.M, state.Lambda, closure).

    A slice whose Lanczos iteration does not converge (with a warning), or whose ρ_j
    or v_j is zero, gets the rigorous Courant number cfl_safety·2√2/(k⊥,max·Δ).
    Between calls n_j follows v_j, and C_j keeps the ρ_j/v_j of `state`.

    Cost: one Lanczos run over all M + 1 slices, about 20-40 steps of 6 FFTs per
    slice. Call it every few hundred steps, as P1 (docs/multirate_slices_study.md)
    recomputes its dt.

    Raises:
        ValueError: If cfl_safety is outside (0, 1], or T's eigenvalues are complex.
    """
    if not 0 < cfl_safety <= 1:
        raise ValueError(f"cfl_safety must be in (0, 1], got {cfl_safety}")
    _, lam, _, _ = compute_streaming_eigensystem(state.M, state.Lambda, closure)
    grid = state.grid
    c = math.sqrt(state.beta_i) * np.asarray(lam, np.float64)
    spacing = min(grid.Lx / grid.Nx, grid.Ly / grid.Ny, grid.Lz / grid.Nz)
    kx_max = float(grid.kx[(grid.Nx - 1) // 3])
    ky_max = float(grid.ky[(grid.Ny - 1) // 3])
    courant = cfl_safety * RK4_IMAGINARY_AXIS_LIMIT / (math.hypot(kx_max, ky_max) * spacing)
    grads = phi_psi_gradients(state.z_plus, state.z_minus, grid.kx, grid.ky,
                              grid.Nz, grid.Ny, grid.Nx)
    v = np.asarray(_slice_courant_speeds(grads, jnp.asarray(c, jnp.real(state.z_plus).dtype)))
    radius = slice_advection_radius(
        state.z_plus, state.z_minus, jnp.asarray(c), grid.kx, grid.ky, grid.dealias_mask,
        grid.Nz, grid.Ny, grid.Nx, tol=tol,
    )
    rho = np.asarray(radius.rho, np.float64)
    converged = np.asarray(radius.converged)
    if not converged.all():
        warnings.warn(
            f"slice_advection_radius did not converge for {int((~converged).sum())} slices; "
            "they keep the Courant bound.", RuntimeWarning, stacklevel=2,
        )
    ok = converged & (rho > 0) & (v > 0)
    return np.where(
        ok, cfl_safety * RK4_IMAGINARY_AXIS_LIMIT * v / (np.where(ok, rho, 1.0) * spacing), courant
    )
