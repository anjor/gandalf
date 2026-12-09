"""Time stepping for KRMHD: gandalf_step, its schemes, and the CFL timestep.

Elsasser equations (thesis Eq. 2.12, physics.elsasser_rhs):
    ∂ξ±/∂t = NL± ± ikz·ξ± + η∇²ξ±
The integrating factor e^(±ikz·t) integrates the linear term exactly (thesis
§2.4, Eqs. 2.13-2.25). v_A never enters a step: in the thesis normalization
τ_A = L_z/v_A = 1. The Hermite moments g (physics.g_rhs) are passive: they
sample Φ and Ψ and do not feed back on ξ±.

Every scheme applies _damping_factor (resistive and k_z) after the step;
hyper-collisions sit in the IMEX operator L (hermite.imex_factor) or in
_collision_factors.
"""

import functools
import math
import warnings
from functools import partial
from typing import Literal, Tuple, NamedTuple, get_args

import jax
import jax.numpy as jnp
from jax import Array
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from krmhd.physics import (
    KRMHDState,
    PhiPsiGradients,
    _phi_psi,
    _real_gradient,
    elsasser_nonlinear,
    elsasser_rhs,
    g_rhs,
    phi_psi_gradients,
    streaming_coefficients,
)
from krmhd.hermite import (
    advance_in_place,
    compute_streaming_matrix,
    compute_streaming_eigensystem,
    apply_implicit_operator,
    imex_factor,
    imex_solve,
    validate_closure,
)
from krmhd.spectral import SpectralGrid3D, irfftn_batched


# Closure for the unretained g_(M+1) (see hermite.compute_streaming_matrix).
HermiteClosure = Literal["zero", "symmetric"]

MAX_DAMPING_RATE_THRESHOLD = 50.0
DAMPING_RATE_WARNING_THRESHOLD = 20.0

# The allowed exponents of (k⊥²/k⊥²_max)^r, (kz²/kz²_max)^rz and (m/M)^n.
HYPER_ORDERS = {"hyper_r": (1, 2, 4, 8), "hyper_n": (1, 2, 3, 4, 6), "hyper_rz": (1, 2, 4, 8)}


def check_hyper_order(name: str, order: int) -> int:
    """order, or ValueError unless HYPER_ORDERS[name] allows it."""
    allowed = HYPER_ORDERS[name]
    if order not in allowed:
        listed = ", ".join(map(str, allowed[:-1]))
        raise ValueError(f"{name} must be {listed}, or {allowed[-1]} (got {order})")
    return order


class KRMHDFields(NamedTuple):
    """JAX pytree of the Fourier-space fields for the jitted hot path; convert to and from KRMHDState at the boundary.

    z± are [Nz, Ny, Nx//2+1]. g is moment-major, [M+1, Nz, Ny, Nx//2+1];
    KRMHDState.g keeps the moment last. time is a Python float at the public API
    and a traced scalar inside jit.
    """
    z_plus: Array
    z_minus: Array
    g: Array
    time: float


def _fields_from_state(state: KRMHDState) -> KRMHDFields:
    """Extract JAX-compatible fields from KRMHDState for hot path (g moment-major)."""
    return KRMHDFields(
        z_plus=state.z_plus,
        z_minus=state.z_minus,
        g=jnp.moveaxis(state.g, -1, 0),
        time=state.time,
    )


# shard_map is jax.shard_map from JAX 0.6 and jax.experimental.shard_map before.
# Both take mesh, in_specs and out_specs as keywords.
_shard_map = getattr(jax, "shard_map", None)
if _shard_map is None:
    from jax.experimental.shard_map import shard_map as _shard_map


def _mesh_specs(mesh: Mesh) -> KRMHDFields:
    """How the fields lie on a mesh (Issue #191): g split along k_z, z± and time whole."""
    whole = PartitionSpec()
    return KRMHDFields(
        z_plus=whole, z_minus=whole, g=PartitionSpec(None, mesh.axis_names[0]), time=whole
    )


def place_on_mesh(fields: KRMHDFields, mesh: Mesh) -> KRMHDFields:
    """fields with z± replicated on every device of mesh and g split along k_z."""
    specs = _mesh_specs(mesh)
    return fields._replace(
        z_plus=jax.device_put(fields.z_plus, NamedSharding(mesh, specs.z_plus)),
        z_minus=jax.device_put(fields.z_minus, NamedSharding(mesh, specs.z_minus)),
        g=jax.device_put(fields.g, NamedSharding(mesh, specs.g)),
    )


MESH_SCHEMES = ("lawson_rk4", "imex_rk222", "imex_ars343")


def validate_mesh(mesh: Mesh | None, scheme: str, M: int, Nz: int) -> None:
    """Raise ValueError unless a step can shard g over mesh."""
    if mesh is None:
        return
    if scheme not in MESH_SCHEMES:
        raise ValueError(f"mesh needs scheme in {MESH_SCHEMES} (got {scheme!r})")
    if len(mesh.axis_names) != 1:
        raise ValueError(f"mesh must have one axis (got {mesh.axis_names})")
    if M < 1:
        raise ValueError(f"mesh shards the M + 1 Hermite moments, so it needs M >= 1 (got M={M})")
    if Nz % mesh.size:
        raise ValueError(f"mesh needs Nz divisible by its {mesh.size} devices (got Nz={Nz})")


def _on_mesh(step, mesh: Mesh | None, fields: KRMHDFields, *args) -> KRMHDFields:
    """step(fields, *args) on one device, or inside shard_map over mesh with
    fields laid out as _mesh_specs and every other argument whole."""
    if mesh is None:
        return step(fields, *args)
    specs = _mesh_specs(mesh)
    return _shard_map(
        step, mesh=mesh, in_specs=(specs,) + (PartitionSpec(),) * len(args), out_specs=specs
    )(fields, *args)


def _own_planes(x: Array, mesh: Mesh | None) -> Array:
    """This device's k_z planes (axis 0) of a whole array: x itself on one device."""
    if mesh is None:
        return x
    n = x.shape[0] // mesh.size
    return jax.lax.dynamic_slice_in_dim(x, jax.lax.axis_index(mesh.axis_names[0]) * n, n)


def _state_from_fields(fields: KRMHDFields, state_template: KRMHDState) -> KRMHDState:
    """Rebuild a KRMHDState from fields (Pydantic validation at the boundary).

    Must stay outside jit: float(fields.time) materializes a traced scalar.
    """
    return KRMHDState(
        z_plus=fields.z_plus,
        z_minus=fields.z_minus,
        g=jnp.moveaxis(fields.g, 0, -1),
        M=state_template.M,
        beta_i=state_template.beta_i,
        v_th=state_template.v_th,
        nu=state_template.nu,
        Lambda=state_template.Lambda,
        time=float(fields.time),
        grid=state_template.grid,
    )


@partial(jax.jit, static_argnames=["Nz", "Ny", "Nx", "M", "closure"])
def _krmhd_rhs_jit(
    fields: KRMHDFields,
    kx: Array,
    ky: Array,
    kz: Array,
    dealias_mask: Array,
    eta: float,
    beta_i: float,
    Lambda: float,
    M: int,
    Nz: int,
    Ny: int,
    Nx: int,
    closure: str = "zero",
) -> KRMHDFields:
    """Jitted body of krmhd_rhs on KRMHDFields."""
    dz_plus_dt, dz_minus_dt, grads = elsasser_rhs(
        fields.z_plus, fields.z_minus, kx, ky, kz, dealias_mask, eta, Nz, Ny, Nx
    )
    if M == 0:
        dg_dt = jnp.zeros_like(fields.g)
    else:
        dg_dt = g_rhs(
            fields.g, fields.z_plus, fields.z_minus, kx, ky, kz, dealias_mask, beta_i, Lambda,
            Nz, Ny, Nx, closure=closure, grads=grads,
        )

    return KRMHDFields(
        z_plus=dz_plus_dt,
        z_minus=dz_minus_dt,
        g=dg_dt,
        time=0.0,  # Not a derivative
    )


def krmhd_rhs(
    state: KRMHDState,
    eta: float,
    v_A: float,
    closure: HermiteClosure = "zero",
) -> KRMHDState:
    """Time derivatives of z± and g at state, as a KRMHDState with time 0.

    z±: physics.elsasser_rhs, with plain resistivity η∇²ξ± (the full 3D
    Laplacian, not the normalized hyper-resistivity of the steppers). g:
    physics.g_rhs, without collisions (state.nu is not read). v_A is unused
    (τ_A = 1). closure: "zero" or "symmetric" for g_(M+1).
    """
    grid = state.grid
    fields = _fields_from_state(state)

    deriv_fields = _krmhd_rhs_jit(
        fields,
        grid.kx,
        grid.ky,
        grid.kz,
        grid.dealias_mask,
        eta,
        state.beta_i,
        state.Lambda,
        state.M,
        grid.Nz,
        grid.Ny,
        grid.Nx,
        closure=closure,
    )

    return _state_from_fields(deriv_fields, state)


def _apply_moment_matrix(g: Array, A: Array) -> Array:
    """g_m → Σ_n A[m, n]·g_n at every Fourier point, for moment-major g [M+1, ...].

    A must be real: it acts on Re g and Im g separately. Precision.HIGHEST keeps
    float32 off reduced-precision (TF32) matmuls on GPUs.
    """
    hi = jax.lax.Precision.HIGHEST
    return jax.lax.complex(
        jnp.einsum("mn,n...->m...", A, jnp.real(g), precision=hi),
        jnp.einsum("mn,n...->m...", A, jnp.imag(g), precision=hi),
    )


def _apply_moment_matrix_in_place(g: Array, A: Array) -> Array:
    """_apply_moment_matrix one k_z plane at a time, in place, for large g (Issue #186).

    The matmul then needs one plane of workspace instead of a second g.
    """

    def plane(iz: Array, g: Array) -> Array:
        p = jax.lax.dynamic_slice_in_dim(g, iz, 1, axis=1)
        return jax.lax.dynamic_update_slice_in_dim(g, _apply_moment_matrix(p, A), iz, axis=1)

    return jax.lax.fori_loop(0, g.shape[1], plane, g)


def _slice_advection_rhs(
    grads: PhiPsiGradients,
    h: Array,
    slice_speeds: Array,
    kx: Array,
    ky: Array,
    dealias_mask: Array,
    Nz: int,
    Ny: int,
    Nx: int,
) -> Array:
    """Explicit Hermite right-hand side in the slice basis, for a group of slices.

    physics.g_rhs reads ∂g/∂t = -{Φ, g} - √β_i (∂z + {Ψ, ·})(T g), with T the
    streaming matrix (hermite.compute_streaming_matrix, with Λ and the closure).
    T acts on m and the bracket on space, so they commute, and in the eigenbasis
    h = P⁻¹g of T the perpendicular part is diagonal: slice j is a passive scalar
    advected by Φ + √β_i λ_j Ψ,
        N_j(h) = -{Φ + √β_i λ_j Ψ, h_j}.
    The streaming part -i√β_i k_z λ_j h_j is diagonal too;
    _gandalf_step_lawson_rk4_jit integrates it exactly.

    grads: real-space ∇Φ, ∇Ψ (physics.PhiPsiGradients), shared by all slices.
    h: [C, Nz, Ny, Nx//2+1]. slice_speeds: √β_i λ_j [C], real. Each slice costs
    2 inverse FFTs and 1 forward, batched over the group, as a moment of
    physics.g_rhs does.

    Returns ∂h/∂t, dealiased, with the k = 0 mode of every slice zero.
    """
    dphi_dx, dphi_dy, dpsi_dx, dpsi_dy = grads
    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]

    dh_dx = irfftn_batched(1j * kx_3d * h, Nz, Ny, Nx)
    dh_dy = irfftn_batched(1j * ky_3d * h, Nz, Ny, Nx)

    # {Φ + c_j Ψ, h_j} = ∂x(Φ + c_j Ψ)·∂y h_j - ∂y(Φ + c_j Ψ)·∂x h_j
    c = slice_speeds[:, jnp.newaxis, jnp.newaxis, jnp.newaxis]
    bracket = (dphi_dx + c * dpsi_dx) * dh_dy - (dphi_dy + c * dpsi_dy) * dh_dx

    rhs = -jnp.fft.rfftn(bracket, axes=(-3, -2, -1)) * dealias_mask
    return rhs.at[:, 0, 0, 0].set(0.0)


@partial(
    jax.jit,
    static_argnames=[
        "Nz", "Ny", "Nx", "M", "hyper_r", "hyper_n", "hyper_rz", "hermite_chunk", "mesh",
    ],
)
def _gandalf_step_lawson_rk4_jit(
    fields: KRMHDFields,
    dt: float,
    kx: Array,
    ky: Array,
    kz: Array,
    dealias_mask: Array,
    eta: float,
    beta_i: float,
    nu: float,
    M: int,
    Nz: int,
    Ny: int,
    Nx: int,
    hyper_r: int = 1,
    hyper_n: int = 1,
    eta_z: float = 0.0,
    hyper_rz: int = 1,
    *,
    eigenvalues: Array,
    P: Array,
    P_inv: Array,
    hermite_chunk: int | None = None,
    mesh: Mesh | None = None,
) -> KRMHDFields:
    """Jitted scheme="lawson_rk4": integrating factor, midpoint RK2 for z±, Lawson-RK4 for g.

    Thesis Eqs. 2.13-2.25. z± take _elsasser_midpoint. g takes classical RK4 in
    the interaction picture, since the midpoint update amplifies every advected
    mode (|R(iy)|² = 1 + y⁴/4). Resistive and k_z damping (_damping_factor) and
    hyper-collisions (_collision_factors) are exact exponential factors applied
    after the stages.

    Slice basis (Issue #184): g is advanced in the eigenbasis of the streaming
    matrix, T = P·diag(λ)·P⁻¹, where both the streaming factor
    exp(-i√β_i k_z λ_j t) and the advection (_slice_advection_rhs) are diagonal.
    The step projects g onto the slices once, runs the four stages there
    (_lawson_rk4_step), and projects back once with the hyper-collision factors
    folded into P. Per step: two Elsasser evaluations (physics.elsasser_nonlinear,
    which also give ∇Φ and ∇Ψ at t and t + dt/2), ∇Φ and ∇Ψ at t + dt, 3 FFTs per
    slice per stage batched over the slices, and 2 dense (M+1)² matmuls. The
    compile time does not grow with M. At M = 0 (pure fluid) g is only damped
    and dealiased.

    Memory (Issue #186): all at once, the step holds about six g-sized
    temporaries. With hermite_chunk None and hermite.advance_in_place(g), or
    with hermite_chunk < M+1, it runs in place: the projections go one k_z plane
    at a time, and each group of hermite_chunk slices (default one) runs all four
    stages and is written back to the moment slots it came from. One g-sized array then holds g, the slices
    and g^(n+1) in turn, and the other temporaries do not grow with M: about
    twenty real-space fields, ∇Φ and ∇Ψ at the three stage times, and one
    group's stage arrays.

    The eigensystem must be
    - real, so that each slice is the transform of a real field (the real FFTs
      of _slice_advection_rhs). T has complex eigenvalues at some 0 < Λ < 1,
      where compute_streaming_eigensystem raises.
    - well conditioned: the step loses about cond(P)·eps. cond(P) ≈ 1.4 at
      Λ = √5 for every M ≤ 768. For odd M it grows like (Λ - 1)^(-1/2) as Λ → 1
      (about 10 at Λ = 1.01, 100 at Λ = 1.0001). At Λ = 1 with odd M, T is
      defective (λ = 0 is a double root with one eigenvector), cond(P) ≥ 4e14,
      and compute_streaming_eigensystem raises for cond(P) > 1e3 (Issue #192).
      Use an IMEX scheme there, or Λ ≠ 1.

    eigenvalues, P and P_inv: λ, P and P⁻¹ from compute_streaming_eigensystem.
    hermite_chunk (static): slices advanced together in place. None: one at a
    time when hermite.advance_in_place(g), all at once otherwise. Results agree
    to round-off.
    mesh (static; Issue #191): one-axis Mesh to shard the slices over, with g
    split along k_z and z± replicated, in and out (see _lawson_rk4_step;
    validate_mesh checks M ≥ 1 and Nz divisible by its size). hermite_chunk and
    the in-place test then apply to each device's share.
    """
    step = partial(
        _lawson_rk4_step, M=M, Nz=Nz, Ny=Ny, Nx=Nx, hyper_r=hyper_r, hyper_n=hyper_n,
        hyper_rz=hyper_rz, hermite_chunk=hermite_chunk, mesh=mesh,
    )
    return _on_mesh(
        step, mesh, fields, dt, kx, ky, kz, dealias_mask, eta, beta_i, nu, eta_z, eigenvalues, P, P_inv
    )


def _collision_factors(M: int, nu: float, hyper_n: int, dt: float, dtype) -> Array:
    """Hyper-collision factors exp(-ν·(m/M)^n·dt) for m ≥ 2 and 1 for m = 0, 1; shape [M+1], needs M ≥ 2.

    Thesis Eqs. 2.24-2.25 (Lenard-Bernstein operator, Eq. 2.5), normalized by M
    as the original GANDALF's alpha_m (timestep.cu:111): the rate at m = M is
    ν·dt for any M and n. The exponent is n, not 2n. m = 0 and 1 are exempt
    (particle number and momentum).
    """
    moment_indices = jnp.arange(M + 1, dtype=dtype)
    collision_damping_rate = nu * ((moment_indices / M) ** hyper_n)
    return jnp.where(
        moment_indices >= 2,
        jnp.exp(-collision_damping_rate * dt),
        1.0,
    )


def _damping_factor(
    dt: float,
    kx: Array,
    ky: Array,
    kz: Array,
    eta: float,
    Nz: int,
    Ny: int,
    Nx: int,
    hyper_r: int,
    eta_z: float,
    hyper_rz: int,
) -> Array:
    """The post-step damping of z± and of every g_m, one factor [Nz, Ny, Nx//2+1].

    Hyper-resistivity exp(-η·(k⊥²/k⊥²_max)^r·dt) (thesis Eqs. 2.23-2.24) times
    its parallel analogue exp(-η_z·(kz²/kz²_max)^rz·dt), the original GANDALF's
    dampz (damping_kernel.cu:4-33, applied every step in timestep.cu:94-108).
    The maxima sit at the 2/3 boundary: k⊥²_max = kx[idx_max]² + ky[idy_max]²
    and kz_max = kz[idz_max], with id_max = (N-1)//3 per axis, as
    damping_kernel.cu:47-50 normalizes. The rates there are η·dt and η_z·dt at
    any resolution; gandalf_step bounds them before tracing. For Nz < 4 (the
    2D-style Nz = 2 tests) idz_max = 0 and kz_max = 0, where 0·inf would give
    NaN even at η_z = 0, so the k_z factor is skipped (static branch), as the
    original guards dampz with Nz > 1.
    """
    k_perp_squared = kx[jnp.newaxis, jnp.newaxis, :] ** 2 + ky[jnp.newaxis, :, jnp.newaxis] ** 2
    k_perp_max_squared = kx[(Nx - 1) // 3] ** 2 + ky[(Ny - 1) // 3] ** 2
    damping = jnp.exp(-eta * (k_perp_squared / k_perp_max_squared) ** hyper_r * dt)
    idz_max = (Nz - 1) // 3
    if idz_max >= 1:
        kz_3d = kz[:, jnp.newaxis, jnp.newaxis]
        damping = damping * jnp.exp(-eta_z * (kz_3d**2 / kz[idz_max] ** 2) ** hyper_rz * dt)
    return damping


def _post_step_dissipation(
    z_plus: Array,
    z_minus: Array,
    g: Array,
    dt: float,
    kx: Array,
    ky: Array,
    kz: Array,
    dealias_mask: Array,
    eta: float,
    Nz: int,
    Ny: int,
    Nx: int,
    hyper_r: int,
    eta_z: float,
    hyper_rz: int,
    mesh: Mesh | None = None,
) -> Tuple[Array, Array, Array]:
    """_damping_factor on z± and every g_m, and the defensive 2/3 mask on g.

    On a mesh, z± are whole and g is this device's k_z planes.
    """
    damping = _damping_factor(dt, kx, ky, kz, eta, Nz, Ny, Nx, hyper_r, eta_z, hyper_rz)
    return z_plus * damping, z_minus * damping, g * _own_planes(damping * dealias_mask, mesh)


def _lawson_euler(
    z_plus: Array, z_minus: Array, nl_plus: Array, nl_minus: Array, kz: Array, s: float
) -> Tuple[Array, Array]:
    """Forward Euler over a time s in the interaction picture: ξ± → e^(±ikz·s)·(ξ± + s·NL±).

    w(s) = e^(∓ikz·s)·ξ±(s) obeys dw/ds = e^(∓ikz·s)·NL(ξ±(s)), so the phase
    multiplies the whole bracket once, as the original GANDALF (timestep.cu,
    alf_adv) applies linstep to the NL term once. v_A is absent: in the thesis
    normalization τ_A = L_z/v_A = 1.
    """
    kz_3d = kz[:, jnp.newaxis, jnp.newaxis]
    return (
        jnp.exp(+1j * kz_3d * s) * (z_plus + s * nl_plus),
        jnp.exp(-1j * kz_3d * s) * (z_minus + s * nl_minus),
    )


def _elsasser_midpoint(
    z_plus: Array,
    z_minus: Array,
    nl_plus: Array,
    nl_minus: Array,
    dt: float,
    kx: Array,
    ky: Array,
    kz: Array,
    dealias_mask: Array,
    Nz: int,
    Ny: int,
    Nx: int,
) -> Tuple[PhiPsiGradients, Array, Array]:
    """
    The Elsasser step of the Lawson and IMEX-RK222 schemes: midpoint RK2 in the interaction picture.

    Given NL± at t (elsasser_nonlinear), returns the gradients of Φ and Ψ at
    the Euler predictor to t + dt/2 (_lawson_euler) and z± at t + dt, undamped:
        ξ±,n+1 = e^(±ikz·Δt)·ξ±,n + e^(±ikz·Δt/2)·Δt·NL±(ξ^(n+1/2))
    The half phase on the increment propagates the midpoint transfer over
    [Δt/2, Δt]. The original CUDA GANDALF applied the full phase e^(±ikz·Δt)
    to it; the two differ by O(kz·Δt²) locally and are both second order.
    """
    z_plus_half, z_minus_half = _lawson_euler(z_plus, z_minus, nl_plus, nl_minus, kz, dt / 2.0)
    nl_plus_half, nl_minus_half, grads_half = elsasser_nonlinear(
        z_plus_half, z_minus_half, kx, ky, dealias_mask, Nz, Ny, Nx
    )
    kz_3d = kz[:, jnp.newaxis, jnp.newaxis]
    phase_plus_half = jnp.exp(+1j * kz_3d * dt / 2.0)
    phase_minus_half = jnp.exp(-1j * kz_3d * dt / 2.0)
    z_plus_new = jnp.exp(+1j * kz_3d * dt) * z_plus + phase_plus_half * dt * nl_plus_half
    z_minus_new = jnp.exp(-1j * kz_3d * dt) * z_minus + phase_minus_half * dt * nl_minus_half
    return grads_half, z_plus_new, z_minus_new


def _lawson_rk4_step(
    fields: KRMHDFields,
    dt: float,
    kx: Array,
    ky: Array,
    kz: Array,
    dealias_mask: Array,
    eta: float,
    beta_i: float,
    nu: float,
    eta_z: float,
    lam: Array,
    P: Array,
    P_inv: Array,
    *,
    M: int,
    Nz: int,
    Ny: int,
    Nx: int,
    hyper_r: int,
    hyper_n: int,
    hyper_rz: int,
    hermite_chunk: int | None,
    mesh: Mesh | None,
) -> KRMHDFields:
    """The step of _gandalf_step_lawson_rk4_jit (see there), on one device or on one device of a mesh.

    With a mesh (Issue #191) it runs inside shard_map. fields.g is then this
    device's k_z planes, [M+1, Nz/D, Ny, Nx//2+1] for D devices, and every other
    input is whole. The device computes the Elsasser update and ∇Φ, ∇Ψ itself,
    since every slice needs them whole. It projects its planes onto all the
    slices, then one all-to-all gives it all k_z planes of its own ⌈(M+1)/D⌉
    slices (zero slices pad M + 1 to a multiple of D). It advances those slices,
    and a second all-to-all and the back-projection return its k_z planes of
    g^(n+1). These two all-to-alls are the step's only communication.
    """
    nl_plus, nl_minus, grads_n = elsasser_nonlinear(
        fields.z_plus, fields.z_minus, kx, ky, dealias_mask, Nz, Ny, Nx
    )
    grads_half, z_plus_undamped, z_minus_undamped = _elsasser_midpoint(
        fields.z_plus, fields.z_minus, nl_plus, nl_minus, dt, kx, ky, kz, dealias_mask, Nz, Ny, Nx
    )

    damping = _damping_factor(dt, kx, ky, kz, eta, Nz, Ny, Nx, hyper_r, eta_z, hyper_rz)
    uniform_damping = damping * dealias_mask

    if M == 0:
        g_new = fields.g * uniform_damping
    else:
        sqrt_beta = jnp.sqrt(beta_i)
        kz_4d = kz[jnp.newaxis, :, jnp.newaxis, jnp.newaxis]

        grads_new = phi_psi_gradients(z_plus_undamped, z_minus_undamped, kx, ky, Nz, Ny, Nx)

        def rk4(h: Array, lam_c: Array) -> Array:
            """One Lawson-RK4 step of the slices h [C, Nz, Ny, Nx//2+1] with
            eigenvalues lam_c [C]; returns h^(n+1) with the uniform damping."""
            slice_speeds = sqrt_beta * lam_c
            # Streaming integrating factor over half a step, diagonal in the
            # slices: exp(-i·√β_i·kz·λ_j·dt/2), shape [C, Nz, 1, 1].
            lam_4d = lam_c[:, jnp.newaxis, jnp.newaxis, jnp.newaxis]
            E_half = jnp.exp(-1j * sqrt_beta * kz_4d * lam_4d * dt / 2.0)

            def advect(grads: Tuple[Array, ...], h_stage: Array) -> Array:
                return _slice_advection_rhs(
                    grads, h_stage, slice_speeds, kx, ky, dealias_mask, Nz, Ny, Nx
                )

            # Lawson-form RK4 in the interaction picture, with E = E_half:
            #   k1 = N(h, z^n)
            #   k2 = N(E·(h + dt/2·k1),     z^(n+1/2))
            #   k3 = N(E·h + dt/2·k2,       z^(n+1/2))
            #   k4 = N(E·(E·h + dt·k3),     z^(n+1))
            #   h^(n+1) = E²·h + dt/6·(E²·k1 + 2E·k2 + 2E·k3 + k4)
            # Stages 2 and 3 share the Elsasser midpoint state because the
            # Hermite hierarchy is passive: g samples Φ and Ψ but does not feed
            # back on the Alfvénic sector.
            k = advect(grads_n, h)
            acc = E_half * E_half * (h + (dt / 6.0) * k)
            k = advect(grads_half, E_half * (h + (dt / 2.0) * k))
            acc = acc + (dt / 3.0) * E_half * k
            k = advect(grads_half, E_half * h + (dt / 2.0) * k)
            acc = acc + (dt / 3.0) * E_half * k
            k = advect(grads_new, E_half * (E_half * h + dt * k))
            acc = acc + (dt / 6.0) * k
            return acc * uniform_damping[jnp.newaxis, :, :, :]

        if M >= 2:
            P = P * _collision_factors(M, nu, hyper_n, dt, P.dtype)[:, jnp.newaxis]

        # The slices this device advances: all M + 1 on one device. On a mesh
        # of D devices (Issue #191), zero slices pad M + 1 to D·n_own and stay
        # zero, and device d advances slices d·n_own to (d + 1)·n_own - 1.
        g = fields.g
        n_own, lam_own, pad = M + 1, lam, 0
        if mesh is not None:
            n_own = -(-(M + 1) // mesh.size)
            pad = n_own * mesh.size - (M + 1)
            if pad:
                P_inv = jnp.pad(P_inv, ((0, pad), (0, pad)))
                P = jnp.pad(P, ((0, pad), (0, pad)))
                g = jnp.pad(g, ((0, pad), (0, 0), (0, 0), (0, 0)))
            lam_own = jax.lax.dynamic_slice_in_dim(
                jnp.pad(lam, (0, pad)), jax.lax.axis_index(mesh.axis_names[0]) * n_own, n_own
            )

        def exchange(h: Array, split_axis: int, concat_axis: int) -> Array:
            """On a mesh, the all-to-all that splits h's slice axis (0) over the
            devices and gathers its k_z axis (1), or the reverse; the identity
            on one device."""
            if mesh is None:
                return h
            return jax.lax.all_to_all(h, mesh.axis_names[0], split_axis, concat_axis, tiled=True)

        if hermite_chunk is None:
            in_place = advance_in_place(fields.g)
            chunk = 1
        else:
            chunk = min(hermite_chunk, n_own)
            in_place = chunk < n_own
        if not in_place:
            h = exchange(_apply_moment_matrix(g, P_inv), 0, 1)
            g_new = _apply_moment_matrix(exchange(rk4(h, lam_own), 1, 0), P)
        else:
            # One g-sized buffer holds g, then the slices, then g^(n+1)
            # (Issue #186); on a mesh each all-to-all needs a second one.

            def advance(g: Array, j0: Array | int, size: int) -> Array:
                h = jax.lax.dynamic_slice_in_dim(g, j0, size)
                acc = rk4(h, jax.lax.dynamic_slice_in_dim(lam_own, j0, size))
                return jax.lax.dynamic_update_slice_in_dim(g, acc, j0, axis=0)

            # The dtype the all-at-once path would give: g promoted with the
            # eigensystem, the Elsasser fields and the wavenumbers.
            dtype = jnp.result_type(fields.g, P, fields.z_plus, fields.z_minus, kx, ky, kz)
            g = exchange(_apply_moment_matrix_in_place(g.astype(dtype), P_inv), 0, 1)
            n_full, rem = divmod(n_own, chunk)
            g = jax.lax.fori_loop(0, n_full, lambda i, g: advance(g, i * chunk, chunk), g)
            if rem:
                g = advance(g, n_full * chunk, rem)
            g_new = _apply_moment_matrix_in_place(exchange(g, 1, 0), P)
        if pad:
            g_new = g_new[: M + 1]

    return KRMHDFields(
        z_plus=z_plus_undamped * damping,
        z_minus=z_minus_undamped * damping,
        g=g_new,
        time=fields.time + dt,
    )


MAX_SUBSTEPS = 4096

# Relative slack on the Courant rule, so that round-off in v_j does not add a
# substep: a dt from compute_cfl_timestep(mode="courant") gives every slice one.
COURANT_RTOL = 1e-5


def _slice_courant_speeds(grads: PhiPsiGradients, slice_speeds: Array) -> Array:
    """v_j = max over space of |∇⊥(Φ + c_j Ψ)| for each slice speed c_j.

    One reduction per slice, in sequence, so no [S, Nz, Ny, Nx] temporary.
    """
    dphi_dx, dphi_dy, dpsi_dx, dpsi_dy = grads

    def speed(c: Array) -> Array:
        return jnp.sqrt(jnp.max((dphi_dx + c * dpsi_dx) ** 2 + (dphi_dy + c * dpsi_dy) ** 2))

    return jax.lax.map(speed, slice_speeds)


def _substep_counts(speeds: Array, dt: Array, substep_courant: Array) -> Array:
    """n_j = ceil(dt·v_j / substep_courant), clipped to [1, MAX_SUBSTEPS] (int32).

    The ratio is first reduced by COURANT_RTOL. A non-finite ratio (NaN
    fields) takes one substep, so a blown-up run fails as fast as lawson_rk4
    would.
    """
    ratio = dt * speeds / substep_courant * (1.0 - COURANT_RTOL)
    n = jnp.ceil(jnp.where(jnp.isfinite(ratio), ratio, 1.0))
    return jnp.clip(n, 1, MAX_SUBSTEPS).astype(jnp.int32)


def _stage_gradients(
    grads: Tuple[PhiPsiGradients, PhiPsiGradients, PhiPsiGradients], theta: Array
) -> PhiPsiGradients:
    """Gradients of Φ and Ψ at t + θH from the quadratic through θ = 0, 1/2, 1.

    The Lagrange weights are exactly (1, 0, 0), (0, 1, 0) and (0, 0, 1) at
    the nodes, so a single substep sees lawson_rk4's stage values.
    """
    w0 = 2.0 * (theta - 0.5) * (theta - 1.0)
    w1 = 4.0 * theta * (1.0 - theta)
    w2 = 2.0 * theta * (theta - 0.5)
    return tuple(w0 * a + w1 * b + w2 * c for a, b, c in zip(*grads))


@partial(
    jax.jit,
    static_argnames=[
        "Nz", "Ny", "Nx", "M", "hyper_r", "hyper_n", "hyper_rz", "hermite_chunk"
    ],
)
def _gandalf_step_lawson_rk4_multirate_jit(
    fields: KRMHDFields,
    dt: float,
    kx: Array,
    ky: Array,
    kz: Array,
    dealias_mask: Array,
    eta: float,
    beta_i: float,
    nu: float,
    M: int,
    Nz: int,
    Ny: int,
    Nx: int,
    hyper_r: int = 1,
    hyper_n: int = 1,
    eta_z: float = 0.0,
    hyper_rz: int = 1,
    *,
    eigenvalues: Array,
    P: Array,
    P_inv: Array,
    substep_courant: float = float("inf"),
    hermite_chunk: int = 1,
) -> KRMHDFields:
    """Jitted multirate step (scheme="lawson_rk4_multirate"); krmhd.multirate's module docstring has the scheme.

    Takes _gandalf_step_lawson_rk4_jit's arguments, plus:
        substep_courant: C·min(Δx, Δy, Δz), a scalar or one value per slice in the
            order of eigenvalues; slice j takes
            n_j = ceil(dt·v_j / substep_courant_j) substeps (_substep_counts). The
            default, inf, gives one substep per slice: the lawson_rk4 step.
        hermite_chunk: Slices advanced together (static). The slices are sorted by
            substep count and a chunk takes the substeps of its fastest slice, so a
            chunk above one buys batching with extra substeps.

    The step always runs in place, like lawson_rk4's in-place path: one g-sized
    buffer holds g, then the slices, then g^(n+1). The eigensystem must be real
    and well conditioned, as for lawson_rk4 (compute_streaming_eigensystem).
    """
    nl_plus, nl_minus, grads_n = elsasser_nonlinear(
        fields.z_plus, fields.z_minus, kx, ky, dealias_mask, Nz, Ny, Nx
    )
    grads_half, z_plus_undamped, z_minus_undamped = _elsasser_midpoint(
        fields.z_plus, fields.z_minus, nl_plus, nl_minus, dt, kx, ky, kz, dealias_mask, Nz, Ny, Nx
    )

    if M == 0:
        g_new = fields.g
    else:
        lam = eigenvalues
        sqrt_beta = jnp.sqrt(beta_i)
        kz_4d = kz[jnp.newaxis, :, jnp.newaxis, jnp.newaxis]
        real = jnp.real(fields.z_plus).dtype

        grads_new = phi_psi_gradients(z_plus_undamped, z_minus_undamped, kx, ky, Nz, Ny, Nx)
        grads = (grads_n, grads_half, grads_new)
        counts = _substep_counts(
            _slice_courant_speeds(grads[0], sqrt_beta * lam), dt, substep_courant
        )

        order = jnp.argsort(counts)
        lam, counts = lam[order], counts[order]
        P, P_inv = P[:, order], P_inv[order, :]

        if M >= 2:
            # Hyper-collisions once per macro step, in the back-projection as in lawson_rk4
            P = P * _collision_factors(M, nu, hyper_n, dt, P.dtype)[:, jnp.newaxis]

        def substeps(h: Array, lam_c: Array, n: Array) -> Array:
            """n Lawson-RK4 substeps of dt/n for slices h [C, Nz, Ny, Nx//2+1]."""
            n_real = n.astype(real)
            step = dt / n_real
            slice_speeds = sqrt_beta * lam_c
            lam_4d = lam_c[:, jnp.newaxis, jnp.newaxis, jnp.newaxis]
            E_half = jnp.exp(-1j * sqrt_beta * kz_4d * lam_4d * step / 2.0)

            def advect(stage_grads: PhiPsiGradients, h_stage: Array) -> Array:
                return _slice_advection_rhs(
                    stage_grads, h_stage, slice_speeds, kx, ky, dealias_mask, Nz, Ny, Nx
                )

            def substep(i: Array, h: Array) -> Array:
                i_real = i.astype(real)
                grads_start = _stage_gradients(grads, i_real / n_real)
                grads_mid = _stage_gradients(grads, (i_real + 0.5) / n_real)
                grads_end = _stage_gradients(grads, (i_real + 1.0) / n_real)
                k = advect(grads_start, h)
                acc = E_half * E_half * (h + (step / 6.0) * k)
                k = advect(grads_mid, E_half * (h + (step / 2.0) * k))
                acc = acc + (step / 3.0) * E_half * k
                k = advect(grads_mid, E_half * h + (step / 2.0) * k)
                acc = acc + (step / 3.0) * E_half * k
                k = advect(grads_end, E_half * (E_half * h + step * k))
                return acc + (step / 6.0) * k

            return jax.lax.fori_loop(0, n, substep, h)

        chunk = min(hermite_chunk, M + 1)

        def advance(g: Array, j0: Array | int, size: int) -> Array:
            h = jax.lax.dynamic_slice_in_dim(g, j0, size)
            n = jax.lax.dynamic_index_in_dim(counts, j0 + size - 1, keepdims=False)
            h = substeps(h, jax.lax.dynamic_slice_in_dim(lam, j0, size), n)
            return jax.lax.dynamic_update_slice_in_dim(g, h, j0, axis=0)

        dtype = jnp.result_type(fields.g, P, fields.z_plus, fields.z_minus, kx, ky, kz)
        g = _apply_moment_matrix_in_place(fields.g.astype(dtype), P_inv)
        n_full, rem = divmod(M + 1, chunk)
        g = jax.lax.fori_loop(0, n_full, lambda i, g: advance(g, i * chunk, chunk), g)
        if rem:
            g = advance(g, n_full * chunk, rem)
        g_new = _apply_moment_matrix_in_place(g, P)

    z_plus_new, z_minus_new, g_new = _post_step_dissipation(
        z_plus_undamped, z_minus_undamped, g_new, dt, kx, ky, kz, dealias_mask, eta,
        Nz, Ny, Nx, hyper_r, eta_z, hyper_rz,
    )
    return KRMHDFields(
        z_plus=z_plus_new, z_minus=z_minus_new, g=g_new, time=fields.time + dt
    )


Scheme = Literal["imex_rk222", "imex_ars343", "lawson_rk4", "lawson_rk4_multirate"]
SUPPORTED_SCHEMES: frozenset[str] = frozenset(get_args(Scheme))
_LAWSON_SCHEMES = ("lawson_rk4", "lawson_rk4_multirate")

# ARS(2,2,2) γ and δ (Ascher-Ruuth-Spiteri 1997, Table IV).
_IMEX_GAMMA: float = (2.0 - math.sqrt(2.0)) / 2.0
_IMEX_DELTA: float = 1.0 - 1.0 / (2.0 * _IMEX_GAMMA)


def _hermite_advection(
    g: Array,
    z_plus: Array,
    z_minus: Array,
    kx: Array,
    ky: Array,
    kz: Array,
    dealias_mask: Array,
    beta_i: float,
    Lambda: float,
    M: int,
    Nz: int,
    Ny: int,
    Nx: int,
    closure: str,
    grads: PhiPsiGradients | None = None,
    mesh: Mesh | None = None,
    acc: Array | tuple[Array, ...] | None = None,
    scale: float | tuple[float, ...] = 1.0,
) -> Array | tuple[Array, ...]:
    """N(g) = -{Φ, g} - √β_i·{Ψ, T g}: the Hermite term the IMEX schemes treat explicitly.

    Given acc (and scale), acc + scale·N, as g_rhs makes it.

    g_rhs at k_z = 0: streaming is its only k_z term. A switch in g_rhs that skips
    streaming instead raised imex_ars343's compiled peak by two g-sized buffers.

    On a mesh of D devices, g is this device's k_z planes, but a bracket needs
    every k_z plane of a moment. One all-to-all gives device d all k_z planes of
    moments d·n - 1 to d·n + n, its own n = ⌈(M+1)/D⌉ and a neighbour on each
    side for T g (zero moments stand in for g_(-1) and g_(M+1) to g_(D·n)). It
    takes N of its own moments, and a second all-to-all returns N on its k_z
    planes.
    """
    def total(N: Array) -> Array | tuple[Array, ...]:
        if acc is None:
            return N
        if isinstance(acc, tuple):
            return tuple(a + s * N for a, s in zip(acc, scale))
        return acc + scale * N

    if M == 0:
        return total(jnp.zeros(g.shape, jnp.result_type(g, z_plus, z_minus, kx, ky, kz)))
    kz_zero = jnp.zeros_like(kz)
    if mesh is None:
        return g_rhs(
            g, z_plus, z_minus, kx, ky, kz_zero, dealias_mask, beta_i, Lambda,
            Nz, Ny, Nx, closure=closure, grads=grads, acc=acc, scale=scale,
        )
    axis, D = mesh.axis_names[0], mesh.size
    n = -(-(M + 1) // D)
    pad = ((1, n * D - M), (0, 0), (0, 0), (0, 0))
    window = jnp.arange(D)[:, jnp.newaxis] * n + jnp.arange(n + 2)
    sent = jnp.pad(g, pad)[window]  # [D, n + 2, Nz/D, Ny, Nx//2+1]
    moments = jax.lax.all_to_all(sent, axis, 0, 2, tiled=True)[0]
    first = jax.lax.axis_index(axis) * n
    rows = tuple(
        jax.lax.dynamic_slice_in_dim(jnp.pad(t, pad[0]), first, n + 2)
        for t in streaming_coefficients(M, Lambda, closure, jnp.finfo(g.dtype).dtype)
    )
    N = g_rhs(
        moments, z_plus, z_minus, kx, ky, kz_zero, dealias_mask, beta_i, Lambda,
        Nz, Ny, Nx, closure=closure, grads=grads, streaming_rows=rows,
    )[1:-1]
    return total(jax.lax.all_to_all(N, axis, 1, 0, tiled=True)[: M + 1])


# Compiled peak per device of the IMEX mesh step as (a, b): a shares of g, padded
# to the ⌈(M+1)/D⌉ moments a device regroups, plus b whole [Nz, Ny, Nx//2+1] fields,
# the replicated z± work. 2 to 24% above 138 compiled peaks (four grids,
# M = 1 to 63, 2, 4 and 8 devices).
_IMEX_MESH_PEAK = {"imex_rk222": (8, 32), "imex_ars343": (13, 28)}


def _imex_mesh_all_at_once(scheme: str, g: Array, z: Array, mesh: Mesh | None) -> None:
    """Raise ValueError at trace time if g, this device's share on a mesh, needs the in-place path.

    On a mesh the IMEX schemes run all at once. Their in-place path would save
    little there: the regrouping of g by moments needs its own g-sized buffers.
    At 64³, M = 31 on two CPU devices imex_rk222's compiled peak per device was
    8.5 shares of g with the solve and g_rhs in place against 9.1 all at once.
    """
    if mesh is None:
        return
    shares, fields = _IMEX_MESH_PEAK[scheme]
    padded = jax.ShapeDtypeStruct((-(-g.shape[0] // mesh.size) * mesh.size,) + g.shape[1:], g.dtype)
    extra = fields * z.size * jnp.dtype(z.dtype).itemsize
    if advance_in_place(padded, shares, extra_bytes=extra):
        raise ValueError(
            f"scheme={scheme!r} on a mesh runs all at once, but this device's share of g "
            f"{tuple(g.shape)} needs the in-place path (hermite.advance_in_place). Use more "
            f"devices, or scheme='lawson_rk4', whose mesh path runs each share in place."
        )


@partial(
    jax.jit,
    static_argnames=["Nz", "Ny", "Nx", "M", "hyper_r", "hyper_n", "hyper_rz", "closure", "mesh"],
)
def _gandalf_step_imex222_jit(
    fields: KRMHDFields,
    dt: float,
    kx: Array,
    ky: Array,
    kz: Array,
    dealias_mask: Array,
    eta: float,
    beta_i: float,
    nu: float,
    M: int,
    Nz: int,
    Ny: int,
    Nx: int,
    hyper_r: int,
    hyper_n: int,
    eta_z: float = 0.0,
    hyper_rz: int = 1,
    *,
    Lambda: float,
    closure: str = "zero",
    mesh: Mesh | None = None,
) -> KRMHDFields:
    """Jitted scheme="imex_rk222": ARS(2,2,2) for g (Ascher, Ruuth, Spiteri 1997; Issue #137), midpoint RK2 for z±.

    g: streaming and hyper-collisions, L, are implicit, a tridiagonal solve along
    m per Fourier point (Issue #187: hermite.imex_factor factors it in O(M·Nz)
    each step, hermite.imex_solve makes two O(M) sweeps). The advection N is
    explicit. z±: _elsasser_midpoint, as in lawson_rk4.

    Tableau (γ = (2-√2)/2 ≈ 0.2929, δ = 1 - 1/(2γ) ≈ -0.7071; ARS Table IV):

        Implicit A:          Explicit Ã:
          c  |                c  |
          0  | 0    0    0     0  | 0     0     0
          γ  | 0    γ    0     γ  | γ     0     0
          1  | 0   1-γ   γ     1  | δ    1-δ    0
          --------------------    --------------------
             | 0   1-γ   γ         | δ    1-δ    0

    Stage 1 is trivial (its value is g^n), so the kernel solves two stages:

        A (c = γ):  (I - dt·γ·L) g^(1)   = g^n + dt·γ·N(g^n, z±^n)
        B (c = 1):  (I - dt·γ·L) g^(n+1) = g^n + dt·(1-γ)·L·g^(1)
                        + dt·δ·N(g^n, z±^n) + dt·(1-δ)·N(g^(1), z±^(γ))

    Both share γ, so one factorization, built here so that dt may be traced,
    serves both solves. z±^(γ) = e^(±ikz·γ·dt)·[z±^n + γ·dt·NL±^n] (_lawson_euler)
    is the explicit tableau's stage-2 row applied to z±, so stage B samples z±
    at t + γ·dt, the time of g^(1), and its fields carry that time (Issue #158).

    Per step: the Elsasser terms at t and t + dt/2, ∇Φ and ∇Ψ at t + γ·dt, and
    the Hermite RHS twice at 3 FFTs per moment each (Issue #141).

    Stability: the explicit part has |R(iy)|² = 1 + y⁴/4, so it amplifies every
    advected mode at every dt; it stays bounded only when hyper-collisions and
    hyper-resistivity damp faster (Issue #166; see compute_cfl_timestep).

    Dissipation: _post_step_dissipation, the Lawson kernels' post-step factor, a
    first-order split.

    Memory (Issue #186): when hermite.advance_in_place(g), g_rhs takes the
    moments in groups of eight and imex_solve one k_z plane at a time, in place.
    The stage-B right-hand side absorbs N_1 before N_2 is computed, and g_rhs adds
    N_2 into it group by group, so N_2 never exists whole. On an A100 the step
    then holds 4.6 copies of g (arguments, output and temporaries) instead of 7.0.

    mesh (static): one-axis Mesh to split g over along k_z, z± replicated, in
    and out, as lawson_rk4 does (validate_mesh). The implicit solves and the
    damping are local to each device's k_z planes; each evaluation of N
    regroups g by moments and back (_hermite_advection), two all-to-alls.
    """
    step = partial(
        _imex222_step, M=M, Nz=Nz, Ny=Ny, Nx=Nx, hyper_r=hyper_r, hyper_n=hyper_n, hyper_rz=hyper_rz,
        closure=closure, mesh=mesh,
    )
    return _on_mesh(step, mesh, fields, dt, kx, ky, kz, dealias_mask, eta, beta_i, nu, Lambda, eta_z)


def _imex222_step(
    fields: KRMHDFields,
    dt: float,
    kx: Array,
    ky: Array,
    kz: Array,
    dealias_mask: Array,
    eta: float,
    beta_i: float,
    nu: float,
    Lambda: float,
    eta_z: float,
    *,
    M: int,
    Nz: int,
    Ny: int,
    Nx: int,
    hyper_r: int,
    hyper_n: int,
    hyper_rz: int,
    closure: str,
    mesh: Mesh | None,
) -> KRMHDFields:
    _imex_mesh_all_at_once("imex_rk222", fields.g, fields.z_plus, mesh)
    nl_plus, nl_minus, grads_n = elsasser_nonlinear(
        fields.z_plus, fields.z_minus, kx, ky, dealias_mask, Nz, Ny, Nx
    )
    N_1 = _hermite_advection(
        fields.g, fields.z_plus, fields.z_minus, kx, ky, kz, dealias_mask, beta_i, Lambda, M,
        Nz, Ny, Nx, closure, grads_n, mesh,
    )

    kz_g = _own_planes(kz, mesh)
    factor = imex_factor(kz_g, dt, _IMEX_GAMMA, beta_i, nu, Lambda, M, hyper_n, closure)
    rhs_1 = fields.g + (dt * _IMEX_GAMMA) * N_1
    # The g^n and N_1 terms of the stage-B right-hand side, formed now so
    # that N_1 is dead before N_2 exists (Issue #186).
    rhs_2 = fields.g + (dt * _IMEX_DELTA) * N_1
    g_1 = imex_solve(factor, rhs_1)

    _, z_plus_new, z_minus_new = _elsasser_midpoint(
        fields.z_plus, fields.z_minus, nl_plus, nl_minus, dt, kx, ky, kz,
        dealias_mask, Nz, Ny, Nx,
    )

    z_plus_gamma, z_minus_gamma = _lawson_euler(
        fields.z_plus, fields.z_minus, nl_plus, nl_minus, kz, dt * _IMEX_GAMMA
    )

    # Explicit L*g^(1): a three-point stencil in m
    L_g1 = apply_implicit_operator(g_1, kz_g, beta_i, nu, Lambda, M, hyper_n, closure)

    if mesh is None and advance_in_place(fields.g) and M > 0:
        rhs_2 = g_rhs(
            g_1, z_plus_gamma, z_minus_gamma, kx, ky, jnp.zeros_like(kz), dealias_mask,
            beta_i, Lambda, Nz, Ny, Nx, closure=closure,
            acc=rhs_2 + (dt * (1.0 - _IMEX_GAMMA)) * L_g1, scale=dt * (1.0 - _IMEX_DELTA),
        )
    else:
        N_2 = _hermite_advection(
            g_1, z_plus_gamma, z_minus_gamma, kx, ky, kz, dealias_mask, beta_i, Lambda, M,
            Nz, Ny, Nx, closure, mesh=mesh,
        )
        rhs_2 = rhs_2 + (dt * (1.0 - _IMEX_GAMMA)) * L_g1 + (dt * (1.0 - _IMEX_DELTA)) * N_2
    g_new = imex_solve(factor, rhs_2)

    z_plus_new, z_minus_new, g_new = _post_step_dissipation(
        z_plus_new, z_minus_new, g_new, dt, kx, ky, kz, dealias_mask,
        eta, Nz, Ny, Nx, hyper_r, eta_z, hyper_rz, mesh,
    )

    return KRMHDFields(
        z_plus=z_plus_new,
        z_minus=z_minus_new,
        g=g_new,
        time=fields.time + dt,
    )


def _by_moment(f, outs: Tuple[Array, ...], ins: Tuple[Array, ...]) -> Tuple[Array, ...]:
    """Write f(*outs, *ins), elementwise, over outs, one moment (axis 0) at a time.

    f returns a tuple of moments, one per out. Each moment f writes must be made
    from its own out and from ins only, else XLA copies an out whole per moment.
    """
    def moment(m: Array, outs: Tuple[Array, ...]) -> Tuple[Array, ...]:
        new = f(*(jax.lax.dynamic_slice_in_dim(a, m, 1) for a in outs + ins))
        return tuple(jax.lax.dynamic_update_slice_in_dim(out, x, m, 0) for out, x in zip(outs, new))

    return jax.lax.fori_loop(0, outs[0].shape[0], moment, outs)


def _ars343_gamma() -> float:
    """Diagonal coefficient γ of ARS(3,4,3).

    γ is the root in (1/3, 1/2) of 6γ³ - 18γ² + 9γ - 1 = 0. It makes the
    3-stage SDIRK implicit part third order and L-stable (Alexander 1977).
    Newton's method refines the 10-digit table value to double precision.
    """
    g = 0.4358665215
    for _ in range(3):
        g -= (6.0 * g**3 - 18.0 * g**2 + 9.0 * g - 1.0) / (18.0 * g**2 - 36.0 * g + 9.0)
    return g


_ARS343_GAMMA: float = _ars343_gamma()                       # ≈ 0.4358665215
_ARS343_C3: float = (1.0 + _ARS343_GAMMA) / 2.0              # stage-3 time ≈ 0.7179
_ARS343_B1: float = -1.5 * _ARS343_GAMMA**2 + 4.0 * _ARS343_GAMMA - 0.25
_ARS343_B2: float = 1.5 * _ARS343_GAMMA**2 - 5.0 * _ARS343_GAMMA + 1.25


def _ars343_explicit_a4() -> float:
    """Explicit coefficient â42 = â43 of ARS(3,4,3).

    ARS (1997, §2.7) leave â42 = â43 free and tabulate 0.5529291479. That
    value makes the explicit stability polynomial equal to RK4's,
    1 + z + z²/2 + z³/6 + z⁴/24, which is stable on the imaginary axis for
    |z| ≤ 2√2. The z⁴ coefficient is γ²·â43·â32, and â32 is linear in â43
    (â32 = p·â43 + q below), so the condition γ²·a·(p·a + q) = 1/24 is a
    quadratic in a. Its root near the table value is returned.
    """
    g = _ARS343_GAMMA
    p = -3.75 + 15.0 * g - 5.25 * g**2
    q = 4.0 - 12.5 * g + 4.5 * g**2
    c0 = -1.0 / (24.0 * g**2)
    disc = math.sqrt(q * q - 4.0 * p * c0)
    roots = ((-q + disc) / (2.0 * p), (-q - disc) / (2.0 * p))
    return min(roots, key=lambda a: abs(a - 0.5529291479))


_ARS343_A42: float = _ars343_explicit_a4()                   # ≈ 0.5529291479
_ARS343_A43: float = _ARS343_A42
_ARS343_A31: float = (
    (1.0 - 4.5 * _ARS343_GAMMA + 1.5 * _ARS343_GAMMA**2) * _ARS343_A42
    + (2.75 - 10.5 * _ARS343_GAMMA + 3.75 * _ARS343_GAMMA**2) * _ARS343_A43
    - 3.5 + 13.0 * _ARS343_GAMMA - 4.5 * _ARS343_GAMMA**2
)
_ARS343_A32: float = (
    (-1.0 + 4.5 * _ARS343_GAMMA - 1.5 * _ARS343_GAMMA**2) * _ARS343_A42
    + (-2.75 + 10.5 * _ARS343_GAMMA - 3.75 * _ARS343_GAMMA**2) * _ARS343_A43
    + 4.0 - 12.5 * _ARS343_GAMMA + 4.5 * _ARS343_GAMMA**2
)
_ARS343_A41: float = 1.0 - _ARS343_A42 - _ARS343_A43


@partial(
    jax.jit,
    static_argnames=["Nz", "Ny", "Nx", "M", "hyper_r", "hyper_n", "hyper_rz", "closure", "mesh"],
)
def _gandalf_step_imex343_jit(
    fields: KRMHDFields,
    dt: float,
    kx: Array,
    ky: Array,
    kz: Array,
    dealias_mask: Array,
    eta: float,
    beta_i: float,
    nu: float,
    M: int,
    Nz: int,
    Ny: int,
    Nx: int,
    hyper_r: int,
    hyper_n: int,
    eta_z: float = 0.0,
    hyper_rz: int = 1,
    *,
    Lambda: float,
    closure: str = "zero",
    mesh: Mesh | None = None,
) -> KRMHDFields:
    """Jitted scheme="imex_ars343": ARS(3,4,3) for g and, in Lawson form, for z± (Ascher, Ruuth, Spiteri 1997, §2.7; Issue #166).

    Tableau (γ ≈ 0.4358665215, c₃ = (1+γ)/2; b₁, b₂, âᵢⱼ are the _ARS343_*
    constants):

        Implicit A:                    Explicit Â:
          c  |                           c  |
          0  | 0   0        0   0        0  | 0    0    0    0
          γ  | 0   γ        0   0        γ  | γ    0    0    0
          c₃ | 0  (1-γ)/2   γ   0        c₃ | â31  â32  0    0
          1  | 0   b₁       b₂  γ        1  | â41  â42  â43  0
          -------------------------      -----------------------
             | 0   b₁       b₂  γ           | 0    b₁   b₂   γ

    g: streaming and hyper-collisions (L) implicit, the advection N explicit.
    The three implicit stages share γ, so one factorization of the tridiagonal
    (I - γ·dt·L) serves them all. The implicit part is stiffly accurate, so
    gⁿ⁺¹ = G₄ + dt·Σⱼ (b̂ⱼ - â₄ⱼ)·Nⱼ needs no fourth solve, and the dt·L·Gᵢ that
    later stages need come from the stage equation, dt·L·Gᵢ = (Gᵢ - rhsᵢ)/γ,
    without a mat-vec.

    z±: the same explicit tableau in the interaction picture,
        Zᵢ = e^(±ikz·cᵢ·dt)·zⁿ + dt·Σⱼ âᵢⱼ·e^(±ikz·(cᵢ-cⱼ)·dt)·NLⱼ
        zⁿ⁺¹ = e^(±ikz·dt)·zⁿ + dt·Σⱼ b̂ⱼ·e^(±ikz·(1-cⱼ)·dt)·NLⱼ
    so every g stage samples z± at its own stage time. The z± trajectory is not
    the midpoint RK2 one of the other schemes.

    Each stage evaluates NL± and N, sharing ∇Φ and ∇Ψ: four per step, with three
    solves.

    Stability: the explicit part has RK4's stability polynomial
    (_ars343_explicit_a4), so z± and g on the k_z = 0 plane advect stably for
    |dt·ρ| ≤ 2√2, ρ the spectral radius of the advection operator. Once g
    streams, implicit streaming and explicit advection together amplify some
    modes at every dt > 0 (Issue #200). Like imex_rk222, g then needs hyper-collisions and
    hyper-resistivity, though at the same dt 3 to 17 times less of them in the
    worst case; docs/numerical_methods.md has the numbers.

    Order: third for the coupled (z±, g) system with η = η_z = 0. The damping
    (_post_step_dissipation) is the first-order split of imex_rk222.

    Memory: when hermite.advance_in_place(g), g_rhs and imex_solve run in place
    as in imex_rk222. The stage-3 solve holds the most g-sized buffers: gⁿ, N_1,
    N_2, γ·dt·L·G_2, rhs_3 and G_3. N_1 and N_2 cannot go into rhs_4 sooner, as
    rhs_4 adds L·G_3 before them and another order changes the answers' last bits.

    mesh (static): as in _gandalf_step_imex222_jit.
    """
    step = partial(
        _imex343_step, M=M, Nz=Nz, Ny=Ny, Nx=Nx, hyper_r=hyper_r, hyper_n=hyper_n, hyper_rz=hyper_rz,
        closure=closure, mesh=mesh,
    )
    return _on_mesh(step, mesh, fields, dt, kx, ky, kz, dealias_mask, eta, beta_i, nu, Lambda, eta_z)


def _imex343_step(
    fields: KRMHDFields,
    dt: float,
    kx: Array,
    ky: Array,
    kz: Array,
    dealias_mask: Array,
    eta: float,
    beta_i: float,
    nu: float,
    Lambda: float,
    eta_z: float,
    *,
    M: int,
    Nz: int,
    Ny: int,
    Nx: int,
    hyper_r: int,
    hyper_n: int,
    hyper_rz: int,
    closure: str,
    mesh: Mesh | None,
) -> KRMHDFields:
    _imex_mesh_all_at_once("imex_ars343", fields.g, fields.z_plus, mesh)
    gam = _ARS343_GAMMA
    c3 = _ARS343_C3
    kz_3d = kz[:, jnp.newaxis, jnp.newaxis]

    def nonlinear(z_plus: Array, z_minus: Array, g: Array, acc=None, scale=1.0) -> Tuple:
        """(NL⁺, NL⁻, N) at one stage, or (NL⁺, NL⁻, acc + scale·N) given acc."""
        nl_plus, nl_minus, grads = elsasser_nonlinear(
            z_plus, z_minus, kx, ky, dealias_mask, Nz, Ny, Nx
        )
        return nl_plus, nl_minus, _hermite_advection(
            g, z_plus, z_minus, kx, ky, kz, dealias_mask, beta_i, Lambda, M, Nz, Ny, Nx,
            closure, grads, mesh, acc, scale,
        )

    def propagator(s: float) -> Tuple[Array, Array]:
        """Elsasser linear propagators e^(±ikz·s·dt) over the fraction s of the step."""
        theta = kz_3d * (s * dt)
        return jnp.exp(1j * theta), jnp.exp(-1j * theta)

    ep_c3, em_c3 = propagator(c3)
    ep_half, em_half = propagator((1.0 - gam) / 2.0)
    ep_1mg, em_1mg = propagator(1.0 - gam)
    ep_one, em_one = propagator(1.0)

    zp_n, zm_n, g_n = fields.z_plus, fields.z_minus, fields.g
    factor = imex_factor(_own_planes(kz, mesh), dt, gam, beta_i, nu, Lambda, M, hyper_n, closure)

    # Stage 1 (c = 0): Z₁ = zⁿ, G₁ = gⁿ.
    nlp_1, nlm_1, N_1 = nonlinear(zp_n, zm_n, g_n)

    # Stage 2 (c = γ).
    zp_2, zm_2 = _lawson_euler(zp_n, zm_n, nlp_1, nlm_1, kz, dt * gam)
    rhs_2 = g_n + (dt * gam) * N_1
    G_2, gam_dtLG_2 = imex_solve(factor, rhs_2, difference=True)
    nlp_2, nlm_2, N_2 = nonlinear(zp_2, zm_2, G_2)

    # Stage 3 (c = c₃).
    zp_3 = ep_c3 * (zp_n + (dt * _ARS343_A31) * nlp_1) + (dt * _ARS343_A32) * ep_half * nlp_2
    zm_3 = em_c3 * (zm_n + (dt * _ARS343_A31) * nlm_1) + (dt * _ARS343_A32) * em_half * nlm_2
    rhs_3 = (
        g_n
        + ((1.0 - gam) / 2.0) * (gam_dtLG_2 / gam)
        + (dt * _ARS343_A31) * N_1
        + (dt * _ARS343_A32) * N_2
    )
    G_3, gam_dtLG_3 = imex_solve(factor, rhs_3, difference=True)

    # rhs_4 and Σⱼ (b̂ⱼ - â₄ⱼ)·Nⱼ of the final update, but for their N_3 and N_4
    # terms, so that N_1, N_2 and the dt·L·Gᵢ are dead before N_3 exists.
    def rhs_4_to_N_1(gam_dtLG_3: Array, g_n: Array, gam_dtLG_2: Array, N_1: Array) -> Tuple:
        return (
            g_n
            + _ARS343_B1 * (gam_dtLG_2 / gam)
            + _ARS343_B2 * (gam_dtLG_3 / gam)
            + (dt * _ARS343_A41) * N_1
        ),

    def rhs_4_to_N_2_and_sum_N(rhs_4: Array, N_1: Array, N_2: Array) -> Tuple:
        return (
            rhs_4 + (dt * _ARS343_A42) * N_2,
            -_ARS343_A41 * N_1 + (_ARS343_B1 - _ARS343_A42) * N_2,
        )

    if mesh is None and advance_in_place(g_n):
        # XLA would fuse these sums into their later uses and keep their terms
        # alive. Loops over the moments make them now, into dying buffers; the
        # second loop needs the first's rhs_4, so it overwrites N_1 after.
        (rhs_4,) = _by_moment(rhs_4_to_N_1, (gam_dtLG_3,), (g_n, gam_dtLG_2, N_1))
        rhs_4, sum_N = _by_moment(rhs_4_to_N_2_and_sum_N, (rhs_4, N_1), (N_2,))
    else:
        (rhs_4,) = rhs_4_to_N_1(gam_dtLG_3, g_n, gam_dtLG_2, N_1)
        rhs_4, sum_N = rhs_4_to_N_2_and_sum_N(rhs_4, N_1, N_2)
    nlp_3, nlm_3, (rhs_4, sum_N) = nonlinear(
        zp_3, zm_3, G_3, (rhs_4, sum_N), (dt * _ARS343_A43, _ARS343_B2 - _ARS343_A43)
    )

    # Stage 4 (c = 1).
    zp_4 = (
        ep_one * (zp_n + (dt * _ARS343_A41) * nlp_1)
        + (dt * _ARS343_A42) * ep_1mg * nlp_2
        + (dt * _ARS343_A43) * ep_half * nlp_3
    )
    zm_4 = (
        em_one * (zm_n + (dt * _ARS343_A41) * nlm_1)
        + (dt * _ARS343_A42) * em_1mg * nlm_2
        + (dt * _ARS343_A43) * em_half * nlm_3
    )
    G_4 = imex_solve(factor, rhs_4)
    nlp_4, nlm_4, sum_N = nonlinear(zp_4, zm_4, G_4, sum_N, gam)

    # Final update with b̂ = (0, b₁, b₂, γ).
    z_plus_new = ep_one * zp_n + dt * (
        _ARS343_B1 * ep_1mg * nlp_2 + _ARS343_B2 * ep_half * nlp_3 + gam * nlp_4
    )
    z_minus_new = em_one * zm_n + dt * (
        _ARS343_B1 * em_1mg * nlm_2 + _ARS343_B2 * em_half * nlm_3 + gam * nlm_4
    )
    g_new = G_4 + dt * sum_N

    z_plus_new, z_minus_new, g_new = _post_step_dissipation(
        z_plus_new, z_minus_new, g_new, dt, kx, ky, kz, dealias_mask,
        eta, Nz, Ny, Nx, hyper_r, eta_z, hyper_rz, mesh,
    )

    return KRMHDFields(
        z_plus=z_plus_new,
        z_minus=z_minus_new,
        g=g_new,
        time=fields.time + dt,
    )


def _validate_step_args(
    state: KRMHDState,
    dt: float,
    eta: float,
    nu_effective: float,
    hyper_r: int,
    hyper_n: int,
    scheme: str,
    eta_z: float,
    hyper_rz: int,
    closure: str,
    substep_cfl: float | Tuple[float, ...] | Array = 0.3,
    mesh: Mesh | None = None,
) -> None:
    """Check gandalf_step's arguments; raises or warns as its docstring lists.

    Shared with the multi-step loop (krmhd.runloop), which checks once per run.
    """
    for name, order in (("hyper_r", hyper_r), ("hyper_n", hyper_n), ("hyper_rz", hyper_rz)):
        check_hyper_order(name, order)

    if scheme not in SUPPORTED_SCHEMES:
        raise ValueError(
            f"scheme must be one of {sorted(SUPPORTED_SCHEMES)} (got {scheme!r})"
        )

    validate_closure(closure, state.M)

    if scheme == "lawson_rk4_multirate":
        c = jnp.asarray(substep_cfl, dtype=float)
        if c.shape not in ((), (state.M + 1,)) or not bool(jnp.all(c > 0)):
            raise ValueError(
                f"substep_cfl must be positive, a scalar or one value per slice "
                f"(M + 1 = {state.M + 1}), got {substep_cfl}"
            )

    if state.M < 2 and nu_effective > 0:
        raise ValueError(
            f"M must be >= 2 when collisions are enabled (got M={state.M}, nu={nu_effective}). "
            "Collision damping uses (m/M)^n, requiring M >= 2 for meaningful rates. "
            "For pure fluid RMHD, set nu=0."
        )

    rates = [("Hyper-collision", "nu", nu_effective, "M or n")] if scheme in _LAWSON_SCHEMES else []
    rates += [
        ("Hyper-resistivity", "eta", eta, "resolution or r"),
        ("Parallel hyper-resistivity", "eta_z", eta_z, "resolution or rz"),
    ]
    for what, name, coefficient, independent_of in rates:
        rate = coefficient * dt
        if rate >= MAX_DAMPING_RATE_THRESHOLD:
            raise ValueError(
                f"{what} rate too high: {name}·dt = {coefficient}·{dt} = {rate:.2e}. The "
                f"guard is {name}·dt < {MAX_DAMPING_RATE_THRESHOLD}, the rate at the top mode, "
                f"independent of {independent_of}. Reduce {name} below "
                f"{MAX_DAMPING_RATE_THRESHOLD / dt:.2e} or reduce dt."
            )
        if rate >= DAMPING_RATE_WARNING_THRESHOLD:
            warnings.warn(
                f"{what} damping rate is high: {name}·dt = {rate:.2e}. "
                f"Consider reducing {name} or dt to improve numerical stability.",
                RuntimeWarning
            )

    if eta_z > 0 and (state.grid.Nz - 1) // 3 < 1:
        raise ValueError(
            f"eta_z > 0 requires a grid with (Nz-1)//3 >= 1 (got Nz={state.grid.Nz}). "
            f"Normalized parallel dissipation exp(-eta_z·(kz²/kz²_max)^rz·dt) needs "
            f"a nonzero kz_max at the 2/3 dealias boundary; use Nz >= 4 or set eta_z=0."
        )

    validate_mesh(mesh, scheme, state.M, state.grid.Nz)


class _LawsonConstants(NamedTuple):
    """Per-run arrays of a Lawson kernel: T's eigensystem and, for lawson_rk4_multirate,
    substep_courant."""

    eigenvalues: Array
    P: Array
    P_inv: Array
    substep_courant: Array | None


def _scheme_constants(
    state: KRMHDState, scheme: str, closure: str, substep_cfl: float | Tuple[float, ...] | Array
) -> _LawsonConstants | None:
    """Per-run constants of the scheme's step kernel, for _scheme_step; None for IMEX."""
    if scheme not in _LAWSON_SCHEMES:
        return None
    _, eigenvalues, P, P_inv = compute_streaming_eigensystem(state.M, state.Lambda, closure)
    substep_courant = None
    if scheme == "lawson_rk4_multirate":
        grid = state.grid
        spacing = min(grid.Lx / grid.Nx, grid.Ly / grid.Ny, grid.Lz / grid.Nz)
        substep_courant = jnp.asarray(substep_cfl, dtype=float) * spacing
    return _LawsonConstants(eigenvalues, P, P_inv, substep_courant)


def _scheme_step(
    scheme: str,
    fields: KRMHDFields,
    dt: float | Array,
    grid: SpectralGrid3D,
    consts: _LawsonConstants | None,
    eta: float,
    beta_i: float,
    nu: float,
    Lambda: float,
    M: int,
    hyper_r: int,
    hyper_n: int,
    eta_z: float,
    hyper_rz: int,
    closure: str,
    mesh: Mesh | None = None,
    hermite_chunk: int | None = None,
) -> KRMHDFields:
    """One step of the scheme's kernel, for gandalf_step and the DeviceLoop.

    consts: _scheme_constants(state, scheme, closure, substep_cfl).
    """
    args = (
        fields, dt, grid.kx, grid.ky, grid.kz, grid.dealias_mask, eta, beta_i, nu,
        M, grid.Nz, grid.Ny, grid.Nx, hyper_r, hyper_n, eta_z, hyper_rz,
    )
    if scheme == "imex_rk222":
        return _gandalf_step_imex222_jit(*args, Lambda=Lambda, closure=closure, mesh=mesh)
    if scheme == "imex_ars343":
        return _gandalf_step_imex343_jit(*args, Lambda=Lambda, closure=closure, mesh=mesh)
    eigensystem = dict(eigenvalues=consts.eigenvalues, P=consts.P, P_inv=consts.P_inv)
    if scheme == "lawson_rk4":
        return _gandalf_step_lawson_rk4_jit(
            *args, **eigensystem, hermite_chunk=hermite_chunk, mesh=mesh
        )
    return _gandalf_step_lawson_rk4_multirate_jit(
        *args, **eigensystem, substep_courant=consts.substep_courant,
        hermite_chunk=1 if hermite_chunk is None else hermite_chunk,
    )


def gandalf_step(
    state: KRMHDState,
    dt: float,
    eta: float,
    v_A: float,
    nu: float | None = None,
    hyper_r: int = 1,
    hyper_n: int = 1,
    scheme: Scheme = "imex_rk222",
    eta_z: float = 0.0,
    hyper_rz: int = 1,
    closure: HermiteClosure = "zero",
    hermite_chunk: int | None = None,
    mesh: Mesh | None = None,
    substep_cfl: float | Tuple[float, ...] | Array = 0.3,
) -> KRMHDState:
    """Advance state by dt with the chosen scheme; returns the KRMHDState at t + dt.

    Schemes (each kernel documents its algorithm, tableau and stability):
        "imex_rk222" (default): _gandalf_step_imex222_jit. ARS(2,2,2), streaming
            and hyper-collisions implicit, advection explicit; z± by midpoint RK2.
            Needs hyper-collisions and hyper-resistivity to stay bounded
            (Issue #166).
        "imex_ars343": _gandalf_step_imex343_jit. ARS(3,4,3), with z± in the same
            explicit tableau. Third order with η = η_z = 0. Stable without
            dissipation on k_z = 0 for |dt·ρ| ≤ 2√2; once g streams it needs
            3 to 17 times less damping than imex_rk222 (Issue #200).
        "lawson_rk4": _gandalf_step_lawson_rk4_jit. Integrating factor, midpoint
            RK2 for z±, Lawson-RK4 for g in the slice basis.
        "lawson_rk4_multirate": _gandalf_step_lawson_rk4_multirate_jit, described
            in krmhd.multirate (Issue #191). lawson_rk4 with
            ceil(dt·v_j / (substep_cfl·Δ)) Lawson-RK4 substeps for slice j, Φ and
            Ψ interpolated in time. With one substep per slice it is lawson_rk4.
            z± run at their own Courant limit with midpoint RK2, so it needs
            hyper-resistivity. Take dt from compute_cfl_timestep(mode="multirate").
            docs/multirate_slices_study.md has its stability, order and cost.
    imex_rk222 and lawson_rk4 are second order without dissipation. The
    post-step damping, and the Lawson schemes' collision factors, are a
    first-order split. The Lawson schemes need a real, well-conditioned
    eigensystem of T: not at some Λ < 1, nor at Λ = 1 with odd M (Issue #192).

    scheme and closure are per call and not stored on the state, so pin scheme
    in drivers.

    Args:
        dt: Should satisfy compute_cfl_timestep.
        v_A: Unused by every scheme, which propagate at τ_A = L_z/v_A = 1.
        eta, hyper_r: Hyper-resistivity exp(-η·(k⊥²/k⊥²_max)^r·dt) on z± and g,
            r in {1, 2, 4, 8} (_damping_factor; thesis §2.5.2).
        nu, hyper_n: Hyper-collisions exp(-ν·(m/M)^n·dt) on g_m, m ≥ 2, n in
            {1, 2, 3, 4, 6} (_collision_factors; n = 3 is GANDALF's alpha_m = 3,
            n = 6 the thesis Fig. 3.3 benchmark). nu overrides state.nu for this
            call only (default: state.nu).
        eta_z, hyper_rz: Parallel analogue exp(-η_z·(kz²/kz²_max)^rz·dt) on z±
            and every g_m, rz in {1, 2, 4, 8}; 0 (default) is off. The original
            GANDALF's dampz (damping_kernel.cu:4-33, every step in
            timestep.cu:94-108). It gives the k_z spectrum a dissipation channel
            (Issues #136, #137). Deliberate deviation: the original used a
            separate nu_kz_g, alpha_kz_g for g; here one eta_z and hyper_rz serve
            z± and g, as eta does.
        closure: g_(M+1) = 0 ("zero", the original GANDALF) or g_(M-1)
            ("symmetric", M ≥ 2), wherever T appears: the explicit {Ψ, T g}, the
            Lawson eigensystem and the IMEX operator.
        hermite_chunk: Slices lawson_rk4 advances together in place (Issue #186);
            its temporaries then scale with it, not with M. None: one at a time
            when hermite.advance_in_place(g) (the all-at-once step would not fit
            the device), all at once otherwise; lawson_rk4_multirate takes one at
            a time. Results agree to round-off.
        mesh: One-axis jax.sharding.Mesh, e.g. Mesh(jax.devices(), ("slices",)),
            over which lawson_rk4, imex_rk222 and imex_ars343 split g (Issue
            #191). The returned g is split along k_z and z± replicated; a
            one-device state is placed so first. Results match one device to
            round-off. lawson_rk4 makes two all-to-alls of g's size per step,
            and hermite_chunk and the in-place test apply to each device's
            share. The IMEX schemes make two per evaluation of the advection
            (four per step for imex_rk222, eight for imex_ars343) and run all
            at once. See docs/multi_gpu_slices.md.
        substep_cfl: Courant number C of the lawson_rk4_multirate slice substeps
            (ignored otherwise): slice j takes the fewest substeps whose length
            h_j satisfies h_j·max|∇⊥(Φ + √β_i λ_j Ψ)| ≤ C·min(Δx, Δy, Δz).
            C ≤ 0.95 keeps every substep within the RK4 limit for a frozen flow.
            One value per slice, in the order of compute_streaming_eigensystem's
            eigenvalues, sets C_j; multirate.exact_substep_cfl calibrates them to
            each slice's exact radius.

    Raises:
        ValueError: hyper_r or hyper_rz not in {1, 2, 4, 8}, or hyper_n not in
            {1, 2, 3, 4, 6}.
        ValueError: unknown scheme or closure, or closure="symmetric" with M < 2.
        ValueError: M < 2 with nu > 0, however small.
        ValueError: η·dt, η_z·dt, or (Lawson schemes only) ν·dt ≥ 50. These are
            the rates at k⊥_max, kz_max and m = M, independent of resolution, M,
            r and n. From 20 a RuntimeWarning is issued instead.
        ValueError: eta_z > 0 with (Nz-1)//3 < 1: no nonzero kz inside the 2/3
            boundary (the original guarded dampz with Nz > 1).
        ValueError: mesh with lawson_rk4_multirate, more than one axis, M = 0,
            or Nz not divisible by its size; an IMEX scheme on a mesh whose share
            of g would need the in-place path (hermite.advance_in_place).
        ValueError: a Lawson scheme where T has complex eigenvalues (some
            0 < Λ < 1) or cond(P) > 1e3 (compute_streaming_eigensystem).
        ValueError: lawson_rk4_multirate with substep_cfl not positive or not a
            scalar or [M+1].
        ValueError: hermite_chunk < 1.
    """
    nu_effective = nu if nu is not None else state.nu

    _validate_step_args(
        state, dt, eta, nu_effective, hyper_r, hyper_n, scheme, eta_z, hyper_rz, closure,
        substep_cfl, mesh,
    )

    fields = _fields_from_state(state)
    if mesh is not None:
        fields = place_on_mesh(fields, mesh)

    if hermite_chunk is not None and hermite_chunk < 1:
        raise ValueError(f"hermite_chunk must be >= 1 (got {hermite_chunk})")
    consts = _scheme_constants(state, scheme, closure, substep_cfl)
    new_fields = _scheme_step(
        scheme, fields, dt, state.grid, consts, eta, state.beta_i, nu_effective,
        state.Lambda, state.M, hyper_r, hyper_n, eta_z, hyper_rz, closure, mesh, hermite_chunk,
    )

    return _state_from_fields(new_fields, state)


@functools.lru_cache(maxsize=64)
def _streaming_eigenvalue_extremes(
    M: int, Lambda: float, closure: str
) -> Tuple[float, float, float]:
    """Extreme eigenvalues of the Hermite ladder matrix T (Issue #157).

    Returns (λ_lo, λ_hi, |λ|_complex): the smallest and largest real eigenvalues
    of compute_streaming_matrix(M, Λ, closure), and the largest modulus among
    complex eigenvalues (0.0 if all are real). Complex pairs appear only for Λ in
    (0, 1).
    """
    import numpy as np

    eigs = np.linalg.eigvals(compute_streaming_matrix(M, Lambda, closure))
    is_real = np.abs(eigs.imag) <= 1e-10 * max(1.0, np.abs(eigs).max())
    real_eigs = eigs.real[is_real]
    lam_lo = float(real_eigs.min()) if real_eigs.size else 0.0
    lam_hi = float(real_eigs.max()) if real_eigs.size else 0.0
    lam_complex = float(np.abs(eigs[~is_real]).max()) if (~is_real).any() else 0.0
    return lam_lo, lam_hi, lam_complex


CFLMode = Literal["courant", "exact", "multirate"]


def compute_cfl_timestep(
    state: KRMHDState,
    v_A: float,
    cfl_safety: float = 0.3,
    closure: HermiteClosure = "zero",
    mode: CFLMode = "courant",
) -> float:
    """Largest stable dt from the CFL condition, as a Python float.

        dt = C·min(Δx, Δy, Δz) / v_max,  v_max = max(v_A, max|∇⊥z⁺|, max|∇⊥z⁻|, v_g)
        v_g = max_j max|∇⊥(Φ + √β_i λ_j Ψ)|  (only when M > 0)

    with C = cfl_safety and λ_j the eigenvalues of the Hermite ladder matrix T
    (hermite.compute_streaming_matrix; closure changes them).

    - In the eigenbasis of T slice j is advected by Φ + √β_i λ_j Ψ. max|λ_j|
      grows like √(2M) (4.9 at M = 16, 15.4 at M = 128). |∇⊥(Φ + λΨ)|² is convex
      in λ, so only the extreme real λ_j are evaluated (Issue #157); complex λ
      (Λ < 1) use the triangle bound |∇⊥Φ| + √β_i|λ||∇⊥Ψ|.
    - Streaming sets no limit: the Lawson factor is exact and the IMEX schemes
      treat it implicitly. With a strong guide field v_A usually dominates, so
      dt ~ Δz/v_A.

    mode:
        "courant" (default): the bound above, 4 inverse FFTs
            (cfl_timestep_estimate).
        "exact" (Issue #189; for lawson_rk4 and imex_ars343): v_g is replaced by
            the exact limit of the explicit RK4 stages,
                dt = C·min(min(Δx, Δy, Δz) / max(v_A, max|∇⊥z±|), 2√2/ρ),
            ρ = max(ρ(√β_i λ_min), ρ(√β_i λ_max)) from slice_advection_radius
            (Lanczos on the device, about 20-40 steps of 6 FFTs of two fields).
            Falls back to the Courant term, with a RuntimeWarning, if Lanczos
            does not converge.
        "multirate" (for lawson_rk4_multirate; Issue #191): v_g is left out. dt
            is the macro step of z±, and the step gives each slice the substeps
            its own Courant limit needs.

    Why 2√2: for real band-limited Φ and Ψ the slice operator a ↦ P{Φ + cΨ, a}
    is skew-adjoint, with eigenvalues ±iω, |ω| ≤ ρ. The Hermite stages of
    lawson_rk4 are classical RK4 in the interaction picture, and imex_ars343's
    explicit tableau has the same R(z) = 1 + z + z²/2 + z³/6 + z⁴/24
    (_ars343_explicit_a4). |R(iy)|² = 1 - y⁶(8 - y²)/576 ≤ 1 exactly for
    |y| ≤ 2√2. The bound is sharp: with frozen fields, lawson_rk4 at
    dt = 1.05·2√2/ρ grows the top mode by 1.39 per step. The z± and v_A terms
    stay, since midpoint RK2 for z± has |R(iy)|² = 1 + y⁴/4 and no stability
    interval.

    dt_cfl alone does not guarantee a stable step (Issue #166):
    - imex_rk222's explicit stage grows an advected mode of rate ρ by a factor
      of about 1 + (dt·ρ)⁴/8 per step. It stays bounded only when
      hyper-collisions and hyper-resistivity damp it faster; without them it
      grows even at dt_cfl. lawson_rk4 is stable for |dt·ρ| ≤ 2√2 without
      dissipation.
    - imex_ars343 meets 2√2 only without streaming (Issue #200). With streaming,
      in a frozen shear flow without dissipation, the most amplified mode grows
      by 1.0011, 1.005 and 1.017 per step at dt·ρ = 0.54, 0.85 and 1.41 (the
      Courant and exact dt at cfl_safety=0.3, and half the RK4 limit), so the
      exact mode's larger dt raises the growth. There ν = η = 1 (r = n = 2) keep
      g bounded up to dt·ρ = 2.69; docs/numerical_methods.md has the worst case
      and the settings the scheme needs.

    Raises:
        ValueError: mode is not a CFL mode. mode="exact" where T has complex
            eigenvalues (at some Λ < 1). mode="multirate" where
            lawson_rk4_multirate cannot step: T has complex eigenvalues (at some
            Λ < 1, such as Λ = 0.5 with M = 8) or cond(P) > 1e3 (Λ = 1 with odd M,
            Issue #192). mode="courant" still returns a dt there, for the IMEX
            schemes.
    """
    if mode not in get_args(CFLMode):
        raise ValueError(f"mode must be one of {get_args(CFLMode)}, got {mode!r}")
    dt_slices = None
    if state.M > 0 and mode == "exact":
        dt_slices = _exact_slice_timestep(state, closure)
    if mode == "multirate":
        compute_streaming_eigensystem(state.M, state.Lambda, closure)

    dt_cfl = cfl_timestep_estimate(
        state.z_plus, state.z_minus, state.grid, state.M, state.beta_i, state.Lambda,
        v_A, cfl_safety, closure, hermite=dt_slices is None and mode != "multirate",
    )
    if dt_slices is not None:
        dt_cfl = jnp.minimum(dt_cfl, cfl_safety * dt_slices)
    return float(dt_cfl)


def cfl_timestep_estimate(
    z_plus: Array,
    z_minus: Array,
    grid: SpectralGrid3D,
    M: int,
    beta_i: float,
    Lambda: float,
    v_A: float,
    cfl_safety: float = 0.3,
    closure: HermiteClosure = "zero",
    hermite: bool = True,
) -> Array:
    """compute_cfl_timestep's Courant estimate as a device scalar, traceable under jit.

    z_plus and z_minus may be tracers; grid, M, beta_i, Lambda, v_A, cfl_safety
    and closure are trace-time constants (the grid may also be a traced pytree:
    only its arrays are read as data). hermite=False leaves out the Hermite
    advection term, which mode="exact" and mode="multirate" replace.
    """
    dx = grid.Lx / grid.Nx
    dy = grid.Ly / grid.Ny
    dz = grid.Lz / grid.Nz
    min_spacing = min(dx, dy, dz)

    def max_norm(df_dx: Array, df_dy: Array) -> Array:
        return jnp.sqrt(df_dx**2 + df_dy**2).max()

    dz_plus = _real_gradient(z_plus, grid.kx, grid.ky, grid.Nz, grid.Ny, grid.Nx)
    dz_minus = _real_gradient(z_minus, grid.kx, grid.ky, grid.Nz, grid.Ny, grid.Nx)
    v_z_plus_max = max_norm(*dz_plus)
    v_z_minus_max = max_norm(*dz_minus)

    v_max = jnp.maximum(v_A, jnp.maximum(v_z_plus_max, v_z_minus_max))

    if M > 0 and hermite:
        validate_closure(closure, M)
        lam_lo, lam_hi, lam_complex = _streaming_eigenvalue_extremes(
            M, float(Lambda), closure
        )
        sqrt_beta = math.sqrt(beta_i)
        dPhi_dx, dPhi_dy, dPsi_dx, dPsi_dy = _phi_psi(dz_plus, dz_minus)

        def max_speed(c: float) -> Array:
            return jnp.sqrt(
                (dPhi_dx + c * dPsi_dx) ** 2 + (dPhi_dy + c * dPsi_dy) ** 2
            ).max()

        v_hermite = jnp.maximum(
            max_speed(sqrt_beta * lam_lo), max_speed(sqrt_beta * lam_hi)
        )
        if lam_complex > 0.0:
            v_complex = (
                jnp.sqrt(dPhi_dx**2 + dPhi_dy**2).max()
                + sqrt_beta * lam_complex * jnp.sqrt(dPsi_dx**2 + dPsi_dy**2).max()
            )
            v_hermite = jnp.maximum(v_hermite, v_complex)
        v_max = jnp.maximum(v_max, v_hermite)

    dt_cfl = cfl_safety * min_spacing / v_max

    return dt_cfl


RK4_IMAGINARY_AXIS_LIMIT: float = 2.0 * math.sqrt(2.0)


class SliceAdvectionRadius(NamedTuple):
    """Result of slice_advection_radius, one entry per slice speed c."""

    rho: Array  # [S] spectral radius of a ↦ P{Φ + cΨ, a}
    iterations: Array  # Lanczos steps taken (int scalar, shared by all c)
    converged: Array  # [S] bool: Ritz residual ≤ tol·ρ² was reached


@partial(jax.jit, static_argnames=["Nz", "Ny", "Nx", "max_iter", "check_every"])
def slice_advection_radius(
    z_plus: Array,
    z_minus: Array,
    slice_speeds: Array,
    kx: Array,
    ky: Array,
    dealias_mask: Array,
    Nz: int,
    Ny: int,
    Nx: int,
    tol: float = 1e-3,
    max_iter: int = 150,
    check_every: int = 10,
    seed: int = 0,
) -> SliceAdvectionRadius:
    """Spectral radius ρ_c of the dealiased slice advection operator, for each c in slice_speeds, on the device.

    Slice j is advected by Φ + c_j Ψ, c_j = √β_i λ_j (_slice_advection_rhs), and
    the explicit stages of lawson_rk4 and imex_ars343 apply
        A_c: a ↦ P{Φ + cΨ, a},
    with P the projection onto the 2/3 band without the k = 0 mode. Use it as
    dt ≤ RK4_IMAGINARY_AXIS_LIMIT / max_c ρ_c (compute_cfl_timestep(mode="exact")).

    Why the norm: Φ and Ψ are first projected onto the band. For band-limited f
    and a, every alias of ∂f·∂a lands outside the band, so P{f, a} is the exact
    Galerkin truncation of the bracket, and ∫ b {f, a} = -∫ a {f, b} makes A_c
    skew-adjoint on the band: its eigenvalues are ±iω and ρ_c = ‖A_c‖ =
    √λ_max(-A_c²). The projection matters only for z± content outside the band,
    which the nonlinear terms never create (initial conditions or forcing can).
    The stepper's operator built from such z± is not skew: aliasing puts its
    eigenvalues off the imaginary axis.

    Method: Lanczos on -A_c², all c at once, inside lax.while_loop. Each step
    makes two _slice_advection_rhs calls, the stepper's own operator: 6 FFTs of
    the S slices. Every check_every steps the top Ritz pair (θ, s) of the tridiagonal
    matrix is computed, and c is converged when β_k·|s_k| ≤ tol·θ, ARPACK's
    criterion (scipy eigsh's tol). θ approaches ρ_c² from below and lies within
    tol·θ of an eigenvalue, so √θ is within tol/2 of a singular value of A_c. On
    developed turbulence at 64³ and 128³ (M = 64) it converges in 20-40 steps at
    tol = 1e-3 and agrees with eigsh to about 1e-7.

    slice_speeds: c [S], real. ‖A_c‖ is convex in c, so √β_i λ_min and
    √β_i λ_max bound every slice. tol (traced): relative tolerance on ρ_c².
    max_iter (static): iteration cap, rounded up to a multiple of check_every;
    it sizes the stored tridiagonal matrix. check_every (static): Lanczos steps
    between convergence checks. seed (traced): PRNG seed of the start vector.

    Returns SliceAdvectionRadius; an entry with converged False underestimates ρ_c.
    """
    real_dtype = jnp.real(z_plus).dtype
    complex_dtype = z_plus.dtype
    S = slice_speeds.shape[0]
    K = -(-max_iter // check_every) * check_every

    zp = z_plus * dealias_mask
    zm = z_minus * dealias_mask
    c = jnp.asarray(slice_speeds, real_dtype)
    kx = jnp.asarray(kx, real_dtype)
    ky = jnp.asarray(ky, real_dtype)
    band = dealias_mask.at[0, 0, 0].set(False)

    # Real-space inner product on the half spectrum: a mode with
    # 0 < kx index < Nx/2 stands for itself and its conjugate partner.
    weight = jnp.full(Nx // 2 + 1, 2.0, real_dtype).at[0].set(1.0).at[-1].set(1.0)

    def dot(u: Array, v: Array) -> Array:
        return jnp.sum(weight * (u.real * v.real + u.imag * v.imag), axis=(1, 2, 3))

    def per_slice(x: Array) -> Array:
        return x[:, jnp.newaxis, jnp.newaxis, jnp.newaxis]

    grads = phi_psi_gradients(zp, zm, kx, ky, Nz, Ny, Nx)

    def minus_A_squared(v: Array) -> Array:
        # _slice_advection_rhs returns -A_c v; two applications give A_c².
        a = _slice_advection_rhs(grads, v, c, kx, ky, dealias_mask, Nz, Ny, Nx)
        return -_slice_advection_rhs(grads, a, c, kx, ky, dealias_mask, Nz, Ny, Nx)

    noise = jax.random.normal(jax.random.PRNGKey(seed), (Nz, Ny, Nx), real_dtype)
    v0 = (jnp.fft.rfftn(noise) * band).astype(complex_dtype)
    v0 = jnp.broadcast_to(v0, (S,) + v0.shape)
    v0 = v0 / per_slice(jnp.sqrt(dot(v0, v0)))

    def lanczos_step(k: Array, carry: Tuple) -> Tuple:
        v_prev, v, beta_prev, alphas, betas = carry
        w = minus_A_squared(v)
        alpha = dot(v, w)
        w = w - per_slice(alpha) * v - per_slice(beta_prev) * v_prev
        beta = jnp.sqrt(dot(w, w))
        # beta = 0: the Krylov space is invariant (zero fields, tiny grids)
        # and the Ritz values are exact; later steps then add zero rows.
        v_next = w / per_slice(jnp.where(beta > 0, beta, 1.0))
        return v, v_next, beta, alphas.at[:, k].set(alpha), betas.at[:, k].set(beta)

    idx = jnp.arange(K)
    upper = jnp.eye(K, k=1, dtype=real_dtype)

    def top_ritz_pair(k: Array, alphas: Array, betas: Array) -> Tuple[Array, Array]:
        """Top eigenvalue θ of T_k and the residual β_k·|s_k| of its Ritz vector.

        T_k sits in the leading k×k block of a K×K matrix that is zero
        elsewhere, which adds only zero eigenvalues below θ.
        """
        off = jnp.where(idx < k - 1, betas, 0.0)
        T = (
            alphas[:, :, jnp.newaxis] * jnp.eye(K, dtype=real_dtype)
            + off[:, :, jnp.newaxis] * upper
            + off[:, jnp.newaxis, :] * upper.T
        )
        evals, evecs = jnp.linalg.eigh(T)
        return evals[:, -1], betas[:, k - 1] * jnp.abs(evecs[:, k - 1, -1])

    def not_done(state: Tuple) -> Array:
        k, *_, converged = state
        return (k < K) & ~jnp.all(converged)

    def check_block(state: Tuple) -> Tuple:
        k, carry, _, converged = state
        carry = jax.lax.fori_loop(
            0, check_every, lambda i, cr: lanczos_step(k + i, cr), carry
        )
        k = k + check_every
        theta, residual = top_ritz_pair(k, carry[3], carry[4])
        return k, carry, theta, converged | (residual <= tol * theta)

    zeros = jnp.zeros(S, real_dtype)
    carry0 = (
        jnp.zeros_like(v0),
        v0,
        zeros,
        jnp.zeros((S, K), real_dtype),
        jnp.zeros((S, K), real_dtype),
    )
    k, _, theta, converged = jax.lax.while_loop(
        not_done, check_block, (jnp.asarray(0), carry0, zeros, jnp.zeros(S, bool))
    )
    return SliceAdvectionRadius(
        rho=jnp.sqrt(jnp.maximum(theta, 0.0)), iterations=k, converged=converged
    )


def _exact_slice_timestep(state: KRMHDState, closure: str) -> float | None:
    """2√2/ρ for the slice advection of state (compute_cfl_timestep, mode="exact").

    ρ is the larger radius of the two extreme slices, c = √β_i λ_min and
    √β_i λ_max; the norm is convex in c, so they bound every slice. Returns None,
    with a warning, when Lanczos does not converge. Raises ValueError if T has
    complex eigenvalues.
    """
    validate_closure(closure, state.M)
    lam_lo, lam_hi, lam_complex = _streaming_eigenvalue_extremes(
        state.M, float(state.Lambda), closure
    )
    if lam_complex > 0.0:
        raise ValueError(
            "mode='exact' needs real eigenvalues of the streaming matrix T, "
            f"but T has complex ones at Lambda = {state.Lambda}, as it can only for "
            "0 < Lambda < 1. Use mode='courant'."
        )
    grid = state.grid
    sqrt_beta = math.sqrt(state.beta_i)
    radius = slice_advection_radius(
        state.z_plus,
        state.z_minus,
        jnp.array([sqrt_beta * lam_lo, sqrt_beta * lam_hi]),
        grid.kx,
        grid.ky,
        grid.dealias_mask,
        grid.Nz,
        grid.Ny,
        grid.Nx,
    )
    if not bool(jnp.all(radius.converged)):
        warnings.warn(
            f"slice_advection_radius did not converge in {int(radius.iterations)} "
            "Lanczos steps; using the Courant estimate for the Hermite term.",
            RuntimeWarning,
            stacklevel=3,
        )
        return None
    rho = float(jnp.max(radius.rho))
    return RK4_IMAGINARY_AXIS_LIMIT / rho if rho > 0.0 else math.inf
