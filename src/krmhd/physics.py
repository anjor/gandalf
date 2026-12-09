"""KRMHD state, Elsasser and Hermite right-hand sides, initial conditions and fluid energy.

The nonlinearity is the perpendicular Poisson bracket {f, g} = ẑ·(∇⊥f × ∇⊥g),
which advects ξ± (elsasser_nonlinear) and every Hermite moment (g_rhs).
Fourier fields are [Nz, Ny, Nx//2+1] (rfft in x), z ∥ B₀.
"""

from functools import partial
from typing import Optional, Dict
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from pydantic import BaseModel, Field, field_validator, ConfigDict

from krmhd.spectral import (
    SpectralGrid3D,
    derivative_x,
    derivative_y,
    derivative_z,
    laplacian,
    rfftn_forward,
    rfftn_inverse,
    dealias,
    enforce_hermitian,
    irfftn_batched,
    _rfft_paired_planes,
)
from krmhd.hermite import advance_in_place, compute_streaming_matrix


class KRMHDState(BaseModel):
    """KRMHD state: Elsasser fields ξ± (Alfvénic sector) and Hermite moments g of the ion compressive distribution G±.

    z_plus = φ + A∥ and z_minus = φ - A∥ are [Nz, Ny, Nx//2+1] in Fourier space,
    with linear parts ∂ξ±/∂t = ±∂z ξ±: ξ⁺ propagates toward -z, ξ⁻ toward +z
    (elsasser_rhs). g is [Nz, Ny, Nx//2+1, M+1], g_0..g_M on physicists' Hermite
    polynomials H_m(v∥/v_th) with Maxwellian weight exp(-v∥²/v_th²); the
    timestepper moves the moment axis first for g_rhs. Fields satisfy
    f(-k) = f*(k) (see enforce_hermitian_state); ∇·B = 0 holds by construction.

    beta_i = 8πn_iT_i/B₀², v_th = √(2T_i/m_i). nu is the hyper-collision
    coefficient: the timestepper damps g_m (m ≥ 2) by exp(-ν·(m/M)^n·dt).
    Lambda is the Λ of the streaming matrix (g_rhs).

    δn_e and δB∥ are not evolved: they are diagnostics of the Λ± Hermite
    hierarchies (thesis; dne_dbpar.cu in the original GANDALF), not yet
    implemented here.

    References: Elsasser (1950) Phys. Rev. 79:183; Boldyrev (2006) PRL 96:115002.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    z_plus: Array = Field(description="Elsasser z+ (propagates toward -z) in Fourier space")
    z_minus: Array = Field(description="Elsasser z- (propagates toward +z) in Fourier space")
    g: Array = Field(description="Hermite moments of the ion compressive distribution G±")
    M: int = Field(ge=0, description="Number of Hermite moments (M=0: pure fluid RMHD, g has 1 slot kept zero; M>=2: kinetic with g_0..g_M)")
    beta_i: float = Field(gt=0.0, description="Ion plasma beta")
    v_th: float = Field(gt=0.0, description="Ion thermal velocity √(2T_i/m_i)")
    nu: float = Field(ge=0.0, description="Collision frequency")
    Lambda: float = Field(description="Kinetic closure parameter Λ (α = -1/Λ, can be negative)")
    time: float = Field(ge=0.0, description="Simulation time")
    grid: SpectralGrid3D = Field(description="Spectral grid specification")

    @field_validator("z_plus", "z_minus")
    @classmethod
    def validate_field_shape(cls, v: Array, info) -> Array:
        """Validate that fields have correct 3D Fourier space shape."""
        if v.ndim != 3:
            raise ValueError(f"Field {info.field_name} must be 3D, got shape {v.shape}")
        return v

    @field_validator("g")
    @classmethod
    def validate_hermite_shape(cls, v: Array) -> Array:
        """Validate that Hermite moments have correct 4D shape and dtype."""
        if v.ndim != 4:
            raise ValueError(f"Hermite moments must be 4D [Nz, Ny, Nx//2+1, M+1], got shape {v.shape}")
        if not jnp.iscomplexobj(v):
            raise ValueError("Hermite moments must be complex-valued in Fourier space")
        return v

    @property
    def phi(self) -> Array:
        """Stream function φ = (ξ⁺ + ξ⁻)/2, generating v⊥ = ẑ × ∇φ."""
        return (self.z_plus + self.z_minus) / 2.0

    @property
    def A_parallel(self) -> Array:
        """Parallel vector potential A∥ = (ξ⁺ - ξ⁻)/2, generating B⊥ = ẑ × ∇A∥."""
        return (self.z_plus - self.z_minus) / 2.0

    def __repr__(self) -> str:
        """Time, grid size, fluid energies, M and β_i, without the arrays."""
        from krmhd.physics import energy

        E = energy(self)

        return (
            f"KRMHDState(t={self.time:.3f}, "
            f"grid={self.grid.Nx}×{self.grid.Ny}×{self.grid.Nz}, "
            f"E_tot={E['total']:.3e}, E_mag={E['magnetic']:.3e}, "
            f"E_kin={E['kinetic']:.3e}, "
            f"M={self.M}, β_i={self.beta_i:.2f})"
        )

G_RHS_IN_PLACE_GROUP = 8


def _krmhd_state_flatten(state: KRMHDState):
    """Pytree children: z_plus, z_minus, g, grid (itself a pytree).

    Aux data: M, beta_i, v_th, nu, Lambda, time. Aux data is static, so a new
    value of any of them retraces a jitted function of the state.
    """
    children = (state.z_plus, state.z_minus, state.g, state.grid)
    aux_data = (state.M, state.beta_i, state.v_th, state.nu, state.Lambda, state.time)
    return children, aux_data


def _krmhd_state_unflatten(aux_data, children):
    """Rebuild the state from its pytree parts, passing the arrays through as-is."""
    M, beta_i, v_th, nu, Lambda, time = aux_data
    z_plus, z_minus, g, grid = children
    return KRMHDState(
        z_plus=z_plus,
        z_minus=z_minus,
        g=g,
        M=M,
        beta_i=beta_i,
        v_th=v_th,
        nu=nu,
        Lambda=Lambda,
        time=time,
        grid=grid,
    )


jax.tree_util.register_pytree_node(
    KRMHDState,
    _krmhd_state_flatten,
    _krmhd_state_unflatten,
)


@partial(jax.jit, static_argnums=(4, 5, 6))
def poisson_bracket_3d(
    f_fourier: Array,
    g_fourier: Array,
    kx: Array,
    ky: Array,
    Nz: int,
    Ny: int,
    Nx: int,
    dealias_mask: Array,
) -> Array:
    """{f, g} = ẑ·(∇f × ∇g) = ∂x f·∂y g - ∂y f·∂x g on every z-plane, 2/3-dealiased.

    4 inverse FFTs and 1 forward. Antisymmetric and bilinear; on a periodic
    domain ∫ f·{f, g} dx = 0. The dealiasing is required for stability. f, g,
    dealias_mask and the result are [Nz, Ny, Nx//2+1].
    """
    df_dx_fourier = derivative_x(f_fourier, kx)
    df_dy_fourier = derivative_y(f_fourier, ky)
    dg_dx_fourier = derivative_x(g_fourier, kx)
    dg_dy_fourier = derivative_y(g_fourier, ky)

    df_dx = rfftn_inverse(df_dx_fourier, Nz, Ny, Nx)
    df_dy = rfftn_inverse(df_dy_fourier, Nz, Ny, Nx)
    dg_dx = rfftn_inverse(dg_dx_fourier, Nz, Ny, Nx)
    dg_dy = rfftn_inverse(dg_dy_fourier, Nz, Ny, Nx)

    bracket_real = df_dx * dg_dy - df_dy * dg_dx

    bracket_fourier = rfftn_forward(bracket_real)

    bracket_fourier = dealias(bracket_fourier, dealias_mask)

    return bracket_fourier


@jax.jit
def physical_to_elsasser(phi: Array, A_parallel: Array) -> tuple[Array, Array]:
    """ξ⁺ = φ + A∥, ξ⁻ = φ - A∥; KRMHDState.phi and KRMHDState.A_parallel invert it.

    Inputs of any equal shape. ξ± diagonalize the linear Alfvén dynamics
    (elsasser_rhs), and E = ¼∫(|∇⊥ξ⁺|² + |∇⊥ξ⁻|²)dx (energy).

    Raises:
        AssertionError: if the shapes differ.
    """
    assert phi.shape == A_parallel.shape, \
        f"Shape mismatch: phi {phi.shape} != A_parallel {A_parallel.shape}"

    z_plus = phi + A_parallel
    z_minus = phi - A_parallel
    return z_plus, z_minus


def enforce_hermitian_state(state: KRMHDState) -> KRMHDState:
    """Project ξ± and every g_m onto Hermitian kx=0 (and even-Nx Nyquist) planes.

    spectral.enforce_hermitian makes f(kx, -ky, -kz) = f*(kx, ky, kz) there; φ
    and A∥ follow. Real-space fields are unchanged, since irfftn already drops
    the anti-Hermitian part: this corrects what Fourier-space diagnostics see.
    Use it on states written before the forcing fix (Issues #156, #165) or after
    setting Fourier entries directly. Scalars are unchanged.
    """
    Nx = state.grid.Nx
    return KRMHDState(
        z_plus=enforce_hermitian(state.z_plus, Nx),
        z_minus=enforce_hermitian(state.z_minus, Nx),
        g=enforce_hermitian(state.g, Nx),
        M=state.M,
        beta_i=state.beta_i,
        v_th=state.v_th,
        nu=state.nu,
        Lambda=state.Lambda,
        time=state.time,
        grid=state.grid,
    )


# Real-space perpendicular gradients (∂xΦ, ∂yΦ, ∂xΨ, ∂yΨ), Φ = (ξ⁺ + ξ⁻)/2 and
# Ψ = (ξ⁺ - ξ⁻)/2, each [Nz, Ny, Nx].
PhiPsiGradients = tuple[Array, Array, Array, Array]


def _real_gradient(
    f: Array, kx: Array, ky: Array, Nz: int, Ny: int, Nx: int
) -> tuple[Array, Array]:
    """(∂x f, ∂y f) in real space: 2 inverse FFTs."""
    return (
        rfftn_inverse(derivative_x(f, kx), Nz, Ny, Nx),
        rfftn_inverse(derivative_y(f, ky), Nz, Ny, Nx),
    )


def _phi_psi(dz_plus: tuple[Array, Array], dz_minus: tuple[Array, Array]) -> PhiPsiGradients:
    (px, py), (mx, my) = dz_plus, dz_minus
    return (px + mx) / 2.0, (py + my) / 2.0, (px - mx) / 2.0, (py - my) / 2.0


def phi_psi_gradients(
    z_plus: Array, z_minus: Array, kx: Array, ky: Array, Nz: int, Ny: int, Nx: int
) -> PhiPsiGradients:
    """Real-space ∂xΦ, ∂yΦ, ∂xΨ, ∂yΨ from ξ± (4 inverse FFTs)."""
    return _phi_psi(
        _real_gradient(z_plus, kx, ky, Nz, Ny, Nx), _real_gradient(z_minus, kx, ky, Nz, Ny, Nx)
    )


def elsasser_nonlinear(
    z_plus: Array,
    z_minus: Array,
    kx: Array,
    ky: Array,
    dealias_mask: Array,
    Nz: int,
    Ny: int,
    Nx: int,
) -> tuple[Array, Array, PhiPsiGradients]:
    """Elsasser nonlinear terms NL± and the gradients of Φ and Ψ, from one set of transforms.

    GANDALF's energy-conserving form (nonlin.cu), with L± = -k⊥²ξ±:
        B = {ξ⁺, L⁻} + {ξ⁻, L⁺},   P = {ξ⁺, ξ⁻}
        NL± = ½·(k⊥⁻²·B ± P),       NL± = 0 at k⊥ = 0
    so ∂ξ±/∂t = NL± ± ∂∥ξ± + η∇²ξ± (elsasser_rhs). B and P are formed in real
    space from ∇ξ± and ∇L± and dealiased after one forward FFT each. The ½ is
    applied inside the original GANDALF's inverse-Laplacian kernel multKPerpInv
    (work_kernel.cu:39). The form conserves E = ¼∫(|∇⊥ξ⁺|² + |∇⊥ξ⁻|²)dx.

    Cost: 8 inverse and 2 forward FFTs. The real-space ∇ξ± give ∇Φ and ∇Ψ
    (_phi_psi) at no further transform, for g_rhs and the Lawson slices at the
    same ξ±; a caller that uses only those keeps 4 inverse FFTs once jit drops
    the rest.

    Returns (NL⁺, NL⁻, (∂xΦ, ∂yΦ, ∂xΨ, ∂yΨ)): NL± in Fourier space, the
    gradients in real space [Nz, Ny, Nx]. Nz, Ny, Nx must be static ints.
    """
    k_perp_squared = kx[jnp.newaxis, jnp.newaxis, :] ** 2 + ky[jnp.newaxis, :, jnp.newaxis] ** 2
    zp_x, zp_y = dz_plus = _real_gradient(z_plus, kx, ky, Nz, Ny, Nx)
    zm_x, zm_y = dz_minus = _real_gradient(z_minus, kx, ky, Nz, Ny, Nx)
    lp_x, lp_y = _real_gradient(-k_perp_squared * z_plus, kx, ky, Nz, Ny, Nx)
    lm_x, lm_y = _real_gradient(-k_perp_squared * z_minus, kx, ky, Nz, Ny, Nx)

    b = (zp_x * lm_y - zp_y * lm_x) + (zm_x * lp_y - zm_y * lp_x)
    p = zp_x * zm_y - zp_y * zm_x

    k_perp_zero = k_perp_squared == 0
    half_inv_k_perp_squared = jnp.where(
        k_perp_zero, 0.0, 0.5 / jnp.where(k_perp_zero, 1.0, k_perp_squared)
    )
    b_term = dealias(rfftn_forward(b), dealias_mask) * half_inv_k_perp_squared
    p_term = jnp.where(k_perp_zero, 0.0, 0.5 * dealias(rfftn_forward(p), dealias_mask))
    return b_term + p_term, b_term - p_term, _phi_psi(dz_plus, dz_minus)


def elsasser_rhs(
    z_plus: Array,
    z_minus: Array,
    kx: Array,
    ky: Array,
    kz: Array,
    dealias_mask: Array,
    eta: float,
    Nz: int,
    Ny: int,
    Nx: int,
) -> tuple[Array, Array, PhiPsiGradients]:
    """∂ξ±/∂t = NL± ± ikz·ξ± + η∇²ξ± (GANDALF Eq. 2.12) and ∇Φ, ∇Ψ; see elsasser_nonlinear.

    The linear term of each field is its own: +ikz·ξ⁺ and -ikz·ξ⁻. ∇² is the
    full 3D Laplacian. Every term vanishes at k = 0.
    """
    nl_plus, nl_minus, grads = elsasser_nonlinear(z_plus, z_minus, kx, ky, dealias_mask, Nz, Ny, Nx)
    rhs_plus = nl_plus + derivative_z(z_plus, kz) + eta * laplacian(z_plus, kx, ky, kz)
    rhs_minus = nl_minus - derivative_z(z_minus, kz) + eta * laplacian(z_minus, kx, ky, kz)
    return rhs_plus, rhs_minus, grads


@partial(jax.jit, static_argnums=(7, 8, 9))
def z_plus_rhs(
    z_plus: Array,
    z_minus: Array,
    kx: Array,
    ky: Array,
    kz: Array,
    dealias_mask: Array,
    eta: float,
    Nz: int,
    Ny: int,
    Nx: int,
) -> Array:
    """∂ξ⁺/∂t = ½k⊥⁻²[{ξ⁺, -k⊥²ξ⁻} + {ξ⁻, -k⊥²ξ⁺} + k⊥²{ξ⁺, ξ⁻}] + ∂∥ξ⁺ + η∇²ξ⁺.

    GANDALF's energy-conserving formulation (nonlin.cu, timestep.cu alf_adv);
    see elsasser_nonlinear. Arguments as elsasser_rhs.
    """
    return elsasser_rhs(z_plus, z_minus, kx, ky, kz, dealias_mask, eta, Nz, Ny, Nx)[0]


@partial(jax.jit, static_argnums=(7, 8, 9))
def z_minus_rhs(
    z_plus: Array,
    z_minus: Array,
    kx: Array,
    ky: Array,
    kz: Array,
    dealias_mask: Array,
    eta: float,
    Nz: int,
    Ny: int,
    Nx: int,
) -> Array:
    """∂ξ⁻/∂t = ½k⊥⁻²[{ξ⁻, -k⊥²ξ⁺} + {ξ⁺, -k⊥²ξ⁻} + k⊥²{ξ⁻, ξ⁺}] - ∂∥ξ⁻ + η∇²ξ⁻.

    z_plus_rhs with ξ⁺ and ξ⁻ swapped and the parallel gradient's sign flipped.
    """
    return elsasser_rhs(z_plus, z_minus, kx, ky, kz, dealias_mask, eta, Nz, Ny, Nx)[1]

@partial(jax.jit, static_argnames=("Nz", "Ny", "Nx", "closure"))
def g_rhs(
    g: Array,
    z_plus: Array,
    z_minus: Array,
    kx: Array,
    ky: Array,
    kz: Array,
    dealias_mask: Array,
    beta_i: float,
    Lambda: float,
    Nz: int,
    Ny: int,
    Nx: int,
    closure: str = "zero",
    acc: Array | None = None,
    scale: float = 1.0,
    grads: PhiPsiGradients | None = None,
) -> Array:
    """Right-hand side of the Hermite hierarchy for all moments (thesis §2.2, Eqs. 2.7-2.10).

        ∂gₘ/∂t = -{Φ, gₘ} - √βᵢ·(∂/∂z + {Ψ, ·})(T g)ₘ

    with Φ = (ξ⁺ + ξ⁻)/2, Ψ = (ξ⁺ - ξ⁻)/2 and T the tridiagonal streaming matrix
    of hermite.compute_streaming_matrix(M, Λ, closure):
        (T g)₀ = g₁/√2
        (T g)₁ = g₂ + (1 - 1/Λ)/√2·g₀
        (T g)ₘ = √((m+1)/2)·gₘ₊₁ + √(m/2)·gₘ₋₁       (m ≥ 2)
    The closure supplies the unretained gₘ₊₁ at m = M: 0 ("zero") or gₘ₋₁
    ("symmetric", M ≥ 2). It enters both the streaming term and the {Ψ, ·}
    field-line part of ∇∥. At M = 1 the zero closure gives
    (T g)₁ = (1 - 1/Λ)/√2·g₀ (Issue #193). Collisions are not included; the
    timestepper applies them.

    g is moment-major [M+1, Nz, Ny, Nx//2+1]. grads, if given, is
    phi_psi_gradients(z_plus, z_minus, ...), as elsasser_nonlinear returns it.
    Returns ∂g/∂t, projected onto the 2/3 band with the k = 0 mode of every
    moment zero, or acc + scale·∂g/∂t when acc is given.

    Cost: ∂x gₘ and ∂y gₘ go to real space once per moment (2 inverse FFTs).
    T acts on the moment index and the gradient on space, so
    ∇(T g)ₘ = T[m,m+1]·∇gₘ₊₁ + T[m,m-1]·∇gₘ₋₁ is formed in real space from the
    neighbouring moments, and the two brackets of a moment are summed before
    one forward FFT. That is 3 FFTs per moment plus 4 for the gradients of Φ
    and Ψ (none when `grads` is given), and each transform covers all moments
    in one batched FFT call.

    Memory (Issue #186): when hermite.advance_in_place(g), the moments go one
    at a time instead, in groups of eight that are read and written together,
    into the output in place. The gradients of gₘ₋₁ and gₘ are carried to the
    next moment, so the cost stays 3 FFTs per moment, and the temporaries are
    two groups of moments and about ten real-space fields rather than several
    copies of g. Given `acc`, each group is added into it, so a caller that
    needs only acc + scale·∂g/∂t never holds ∂g/∂t whole.
    """
    M = g.shape[0] - 1
    real_dtype = jnp.finfo(g.dtype).dtype

    # Only T[1,0] depends on Λ, which is traced here: take T at Λ = 1, where
    # T[1,0] = 0, and set that entry from Λ.
    T = compute_streaming_matrix(M, 1.0, closure)
    t_up = jnp.asarray(np.append(np.diag(T, 1), 0.0), dtype=real_dtype)  # T[m, m+1]
    t_dn = jnp.asarray(np.insert(np.diag(T, -1), 0, 0.0), dtype=real_dtype)  # T[m, m-1]
    if M >= 1:
        t_dn = t_dn.at[1].set((1.0 - 1.0 / Lambda) / jnp.sqrt(2.0))
    t_up = t_up[:, jnp.newaxis, jnp.newaxis, jnp.newaxis]
    t_dn = t_dn[:, jnp.newaxis, jnp.newaxis, jnp.newaxis]

    def apply_T(f: Array) -> Array:
        """(T f)ₘ along the leading moment axis of f."""
        pad = jnp.zeros_like(f[:1])
        f_up = jnp.concatenate([f[1:], pad])  # fₘ₊₁
        f_dn = jnp.concatenate([pad, f[:-1]])  # fₘ₋₁
        return t_up * f_up + t_dn * f_dn

    def to_real(field_fourier: Array) -> Array:
        """Inverse rfft over the last three axes (any leading batch axis)."""
        return irfftn_batched(field_fourier, Nz, Ny, Nx)

    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]
    kz_3d = kz[:, jnp.newaxis, jnp.newaxis]
    if grads is None:
        grads = phi_psi_gradients(z_plus, z_minus, kx, ky, Nz, Ny, Nx)
    dphi_dx, dphi_dy, dpsi_dx, dpsi_dy = grads
    sqrt_beta = jnp.sqrt(beta_i)

    if advance_in_place(g):
        t_up, t_dn = t_up[:, 0, 0, 0], t_dn[:, 0, 0, 0]

        def gradient(g_m: Array) -> tuple[Array, Array]:
            return to_real(1j * kx_3d * g_m), to_real(1j * ky_3d * g_m)

        def one_moment(m: Array, g_dn: Array, g_up: Array, grads: tuple) -> tuple[Array, tuple]:
            """∂gₘ/∂t from gₘ₋₁, gₘ₊₁ and the carried gradients of gₘ₋₁ and gₘ."""
            (dx_dn, dy_dn), (dx_m, dy_m) = grads
            dx_up, dy_up = gradient(g_up)
            T_dx = t_up[m] * dx_up + t_dn[m] * dx_dn
            T_dy = t_up[m] * dy_up + t_dn[m] * dy_dn
            bracket = dphi_dx * dy_m - dphi_dy * dx_m + sqrt_beta * (
                dpsi_dx * T_dy - dpsi_dy * T_dx
            )
            T_g = t_up[m] * g_up + t_dn[m] * g_dn
            rhs_m = -(jnp.fft.rfftn(bracket) + sqrt_beta * (1j * kz_3d) * T_g) * dealias_mask
            return rhs_m.at[0, 0, 0].set(0.0), ((dx_m, dy_m), (dx_up, dy_up))

        def group(j0: Array | int, size: int, carry: tuple) -> tuple:
            rhs, grads = carry
            # Indices out of range are clamped: T[0, -1] = T[M, M+1] = 0 ignore them.
            near = jnp.take(g, jnp.clip(j0 - 1 + jnp.arange(size + 2), 0, M), axis=0)

            def fill(i: Array, c: tuple) -> tuple:
                buf, grads = c
                rhs_m, grads = one_moment(j0 + i, near[i], near[i + 2], grads)
                return jax.lax.dynamic_update_index_in_dim(buf, rhs_m, i, axis=0), grads

            buf = jnp.zeros((size,) + g.shape[1:], rhs.dtype)
            buf, grads = jax.lax.fori_loop(0, size, fill, (buf, grads))
            if acc is not None:
                buf = jax.lax.dynamic_slice_in_dim(rhs, j0, size) + scale * buf
            rhs = jax.lax.dynamic_update_slice_in_dim(rhs, buf, j0, axis=0)
            return rhs, grads

        zero = jnp.zeros_like(dphi_dx)  # gradient of g₋₁
        dtype = jnp.result_type(g, z_plus, z_minus, kx, ky, kz)  # as the batched path
        if acc is None:
            start = jnp.zeros(g.shape, dtype)
        else:  # the dtype of acc + scale·∂g/∂t, as below
            start = acc.astype(jnp.result_type(acc, scale, dtype))
        carry = (start, ((zero, zero), gradient(g[0])))
        size = min(G_RHS_IN_PLACE_GROUP, M + 1)
        n_full, rem = divmod(M + 1, size)
        carry = jax.lax.fori_loop(0, n_full, lambda i, c: group(i * size, size, c), carry)
        if rem:
            carry = group(n_full * size, rem, carry)
        return carry[0]

    dg_dx = to_real(1j * kx_3d * g)
    dg_dy = to_real(1j * ky_3d * g)

    # {Φ, gₘ} + √βᵢ·{Ψ, (T g)ₘ}, with {f, h} = ∂x f·∂y h - ∂y f·∂x h
    brackets = (
        dphi_dx * dg_dy
        - dphi_dy * dg_dx
        + sqrt_beta * (dpsi_dx * apply_T(dg_dy) - dpsi_dy * apply_T(dg_dx))
    )
    streaming = sqrt_beta * (1j * kz_3d) * apply_T(g)

    rhs = -(jnp.fft.rfftn(brackets, axes=(-3, -2, -1)) + streaming) * dealias_mask
    rhs = rhs.at[:, 0, 0, 0].set(0.0)
    return rhs if acc is None else acc + scale * rhs


def initialize_hermite_moments(
    grid: SpectralGrid3D,
    M: int,
    v_th: float = 1.0,
    perturbation_amplitude: float = 0.0,
    seed: int = 42,
) -> Array:
    """Hermite moments [Nz, Ny, Nx//2+1, M+1] (complex64): zero, or noise in g_1.

    g_0 is the density moment δn/n and g_1 the parallel velocity u∥. g_1 is the
    rfftn of real-space Gaussian noise of standard deviation
    perturbation_amplitude, projected onto the 2/3 band. Amplitude 0 gives the
    Maxwellian equilibrium g = 0. The noise is drawn and selected with jnp.where
    whatever the amplitude, so the function vmaps over perturbation_amplitude
    and seed (Issue #83). v_th is unused.
    """
    shape = (grid.Nz, grid.Ny, grid.Nx // 2 + 1, M + 1)

    g = jnp.zeros(shape, dtype=complex)

    key = jax.random.PRNGKey(seed)

    perturbation_real = perturbation_amplitude * jax.random.normal(
        key, shape=(grid.Nz, grid.Ny, grid.Nx), dtype=jnp.float32
    )

    perturbation_fourier = dealias(rfftn_forward(perturbation_real), grid.dealias_mask)

    g_m1 = jnp.where(
        perturbation_amplitude > 0,
        perturbation_fourier,
        jnp.zeros_like(perturbation_fourier)
    )
    g = g.at[:, :, :, 1].set(g_m1)

    return g


def initialize_alfven_wave(
    grid: SpectralGrid3D,
    M: int,
    kx_mode: float = 1.0,
    ky_mode: float = 0.0,
    kz_mode: float = 1.0,
    amplitude: float = 0.1,
    v_th: float = 1.0,
    beta_i: float = 1.0,
    nu: float = 0.01,
    Lambda: float = 1.0,
) -> KRMHDState:
    """Single Fourier mode for linear validation: φ̂ = i·amplitude, Â∥ = amplitude.

    The mode sits at the grid wavenumber nearest (kx_mode, ky_mode, kz_mode);
    these are wavenumbers, not mode numbers. φ and A∥ in quadrature give
    |ξ̂⁺| = |ξ̂⁻|: equal counter-propagating Alfvén waves, each with ω = k∥v_A.
    g is initialize_hermite_moments with g_1 noise of 0.01·amplitude.

    A mode on the kx=0 (or Nyquist) plane is stored together with its conjugate
    partner (kx, -ky, -kz), so it has the real-space amplitude and energy of a
    kx > 0 mode of equal amplitude (Issue #165).
    """
    phi = jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=jnp.complex64)
    A_parallel = jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=jnp.complex64)

    ikx = jnp.argmin(jnp.abs(grid.kx - kx_mode))
    iky = jnp.argmin(jnp.abs(grid.ky - ky_mode))
    ikz = jnp.argmin(jnp.abs(grid.kz - kz_mode))

    phi = phi.at[ikz, iky, ikx].set(amplitude * 1.0j)
    A_parallel = A_parallel.at[ikz, iky, ikx].set(amplitude * 1.0)

    # On the kx=0 (and even-Nx Nyquist) plane the partner (kx, -ky, -kz) of an
    # entry a is stored, so set it to a* too (Issue #165): 2·enforce_hermitian(f)
    # is the rfftn of the wave (2|a|/N)·cos(k·x + arg a) a kx > 0 entry gives. A
    # self-conjugate entry becomes 2·Re(a), since only the cosine survives there.
    on_paired_plane = (ikx == 0) | ((grid.Nx % 2 == 0) & (ikx == grid.Nx // 2))
    phi = jnp.where(on_paired_plane, 2.0 * enforce_hermitian(phi, grid.Nx), phi)
    A_parallel = jnp.where(
        on_paired_plane, 2.0 * enforce_hermitian(A_parallel, grid.Nx), A_parallel
    )

    z_plus, z_minus = physical_to_elsasser(phi, A_parallel)

    g = initialize_hermite_moments(grid, M, v_th, perturbation_amplitude=0.01 * amplitude)

    return KRMHDState(
        z_plus=z_plus,
        z_minus=z_minus,
        g=g,
        M=M,
        beta_i=beta_i,
        v_th=v_th,
        nu=nu,
        Lambda=Lambda,
        time=0.0,
        grid=grid,
    )


def _hermitian_unit_phasors(unit: Array, Nx: int) -> Array:
    """Unit phasors [Nz, Ny, Nx//2+1] made Hermitian on the kx=0 (and Nyquist) planes.

    On those planes the partner (kx, -ky, -kz) is stored explicitly and was
    drawn independently. Projecting with enforce_hermitian and rescaling to
    unit modulus gives u(kx, -ky, -kz) = u*(kx, ky, kz) exactly (Issue #165).
    The phase stays uniform, because the sum of two independent uniform
    phasors has a uniform phase. A self-conjugate entry becomes ±1. Every mode
    keeps |u| = 1, so the spectrum it multiplies is reproduced exactly, as on
    kx > 0 planes, which are returned unchanged.
    """
    projected = enforce_hermitian(unit, Nx)
    modulus = jnp.abs(projected)
    # modulus = 0 has probability zero; 1 keeps the pair Hermitian if it occurs
    normalized = jnp.where(modulus > 0, projected / jnp.where(modulus > 0, modulus, 1.0), 1.0)
    for ix in _rfft_paired_planes(Nx):
        unit = unit.at[:, :, ix].set(normalized[:, :, ix])
    return unit


def initialize_random_spectrum(
    grid: SpectralGrid3D,
    M: int,
    alpha: float = 5.0 / 3.0,
    amplitude: float = 1.0,
    k_min: float = 1.0,
    k_max: Optional[float] = None,
    v_th: float = 1.0,
    beta_i: float = 1.0,
    nu: float = 0.01,
    Lambda: float = 1.0,
    seed: int = 42,
    g_perturbation_amplitude: float = 0.0,
) -> KRMHDState:
    """Random-phase power-law φ and A∥ for decaying turbulence.

    Every mode with k_min ≤ |k| ≤ k_max (3D |k|, kz included) gets
    |φ̂| = |Â∥| = amplitude·|k|^(-α/2), with independent uniform phases for φ
    and A∥; all other modes, k = 0 included, are zero. α thus sets the per-mode
    power |f̂|² ∝ k^(-α), not the shell spectrum: the energy per mode goes as
    k⊥²·k^(-α) and a 3D shell holds ∝ k² modes. k_max defaults to 2/3 of the
    largest kx. The kx=0 and Nyquist planes hold Hermitian pairs with the same
    moduli as kx > 0 modes (Issue #165).

    g_perturbation_amplitude seeds g_1 (initialize_hermite_moments) from a seed
    derived from `seed`. Kinetic runs need a small nonzero value (e.g. 1e-3):
    g_rhs is linear in g, so g = 0 stays zero and no kinetic physics develops.
    """
    key = jax.random.PRNGKey(seed)

    if k_max is None:
        k_max = 2.0 / 3.0 * jnp.max(grid.kx)

    kx_3d = grid.kx[jnp.newaxis, jnp.newaxis, :]
    ky_3d = grid.ky[jnp.newaxis, :, jnp.newaxis]
    kz_3d = grid.kz[:, jnp.newaxis, jnp.newaxis]

    k_mag = jnp.sqrt(kx_3d**2 + ky_3d**2 + kz_3d**2)

    spectrum = jnp.where(
        (k_mag >= k_min) & (k_mag <= k_max),
        amplitude * k_mag ** (-alpha / 2.0),  # sqrt because E ∝ |field|²
        0.0,
    )

    key, subkey1, subkey2 = jax.random.split(key, 3)
    phase_phi = 2.0 * jnp.pi * jax.random.uniform(subkey1, shape=(grid.Nz, grid.Ny, grid.Nx // 2 + 1))
    phase_A = 2.0 * jnp.pi * jax.random.uniform(subkey2, shape=(grid.Nz, grid.Ny, grid.Nx // 2 + 1))

    phase_factor_phi = _hermitian_unit_phasors(jnp.exp(1.0j * phase_phi).astype(jnp.complex64), grid.Nx)
    phase_factor_A = _hermitian_unit_phasors(jnp.exp(1.0j * phase_A).astype(jnp.complex64), grid.Nx)
    phi = spectrum * phase_factor_phi
    A_parallel = spectrum * phase_factor_A

    phi = phi.at[0, 0, 0].set(0.0)
    A_parallel = A_parallel.at[0, 0, 0].set(0.0)

    z_plus, z_minus = physical_to_elsasser(phi, A_parallel)

    # fold_in gives g a seed independent of the phase draws.
    g_key = jax.random.fold_in(jax.random.PRNGKey(seed), 1)
    g_seed = int(jax.random.randint(g_key, (), 0, 2**31 - 1))
    g = initialize_hermite_moments(
        grid, M, v_th,
        perturbation_amplitude=g_perturbation_amplitude,
        seed=g_seed,
    )

    return KRMHDState(
        z_plus=z_plus,
        z_minus=z_minus,
        g=g,
        M=M,
        beta_i=beta_i,
        v_th=v_th,
        nu=nu,
        Lambda=Lambda,
        time=0.0,
        grid=grid,
    )


def energy(state: KRMHDState) -> Dict[str, float]:
    """Fluid energy of the Alfvénic sector: {'magnetic', 'kinetic', 'total'} as Python floats.

        E_kin = ½·Σ_k k⊥²|φ̂|²/(Nx·Ny),   E_mag = ½·Σ_k k⊥²|Â∥|²/(Nx·Ny)
        E_total = E_kin + E_mag = ¼·Σ_k k⊥²(|ξ̂⁺|² + |ξ̂⁻|²)/(Nx·Ny)

    summed over every kz plane, with φ̂, Â∥ the unnormalized rfftn. Each kx > 0
    plane counts twice for its missing negative kx, except the Nyquist plane,
    which is found as kx == Nx//2 and so only when Lx = 2π. This is the original
    GANDALF's normalization, not the volume integral of the real-space field:
    initialize_orszag_tang gives E_total = 4 (thesis Fig. 3.1).

    It leaves out every Hermite moment; for kinetic runs use
    diagnostics.hermite_moment_energy, since a steady fluid sector does not
    imply a steady kinetic one. δB∥ is not evolved (see KRMHDState), so there
    is no compressive term.
    """
    grid = state.grid

    Nx, Ny, Nz = grid.Nx, grid.Ny, grid.Nz
    N_perp = Nx * Ny
    norm_factor = 1.0 / N_perp

    kx_3d = grid.kx[jnp.newaxis, jnp.newaxis, :]
    ky_3d = grid.ky[jnp.newaxis, :, jnp.newaxis]

    kx_zero = (kx_3d == 0.0)
    kx_nyquist = (kx_3d == Nx // 2) if (Nx % 2 == 0) else jnp.zeros_like(kx_3d, dtype=bool)
    kx_middle = ~(kx_zero | kx_nyquist)  # All other positive kx values

    k_perp_squared = kx_3d**2 + ky_3d**2

    phi_3d = 0.5 * (state.z_plus + state.z_minus)  # Shape: (Nz, Ny, Nx//2+1)
    A_par_3d = 0.5 * (state.z_plus - state.z_minus)

    phi_grad_squared = k_perp_squared * jnp.abs(phi_3d) ** 2
    A_par_grad_squared = k_perp_squared * jnp.abs(A_par_3d) ** 2

    E_kinetic = 0.5 * norm_factor * (
        jnp.sum(jnp.where(kx_middle, 2.0 * phi_grad_squared, phi_grad_squared))
    ).real
    E_magnetic = 0.5 * norm_factor * (
        jnp.sum(jnp.where(kx_middle, 2.0 * A_par_grad_squared, A_par_grad_squared))
    ).real

    E_total = E_magnetic + E_kinetic

    return {
        "magnetic": float(E_magnetic),
        "kinetic": float(E_kinetic),
        "total": float(E_total),
    }


def initialize_orszag_tang(
    grid: SpectralGrid3D,
    M: int = 0,
    B0: float = None,
    v_th: float = 1.0,
    beta_i: float = 1.0,
    nu: float = 0.0,
    Lambda: float = 1.0,
) -> KRMHDState:
    """Orszag-Tang vortex for RMHD (thesis Eqs. 2.31-2.32), z-independent on the kz = 0 plane.

        φ = -2[cos(kx·x) + cos(ky·y)],   A∥ = cos(2kx·x) + 2cos(ky·y)
        ξ⁺ = -2cos(kx·x) + cos(2kx·x),   ξ⁻ = -2cos(kx·x) - cos(2kx·x) - 4cos(ky·y)

    with kx = 2π/Lx and ky = 2π/Ly. The Fourier coefficients are the original
    GANDALF's (init_func.cu:111-141) times Nx, because cuFFT's inverse is
    unnormalized and JAX's divides by N. energy() then gives E_total = 4
    (thesis Fig. 3.1) when Nx = Ny, while the real-space fields are the ones
    above divided by Ny·Nz. B0 is unused: A∥ has the thesis amplitude.

    g = 0, the fluid limit; M = 0 with eta = nu = 0 is the exact energy
    conservation benchmark. Nz = 2 is the smallest grid. The modes are not
    dealiased; they lie inside the 2/3 band once Nx ≥ 8 and Ny ≥ 4.

    Reference: Orszag & Tang (1979) J. Fluid Mech. 90:129.
    """
    if B0 is None:
        B0 = 1.0 / jnp.sqrt(4 * jnp.pi)

    x = jnp.linspace(0, grid.Lx, grid.Nx, endpoint=False)
    y = jnp.linspace(0, grid.Ly, grid.Ny, endpoint=False)
    z = jnp.linspace(-grid.Lz / 2, grid.Lz / 2, grid.Nz, endpoint=False)
    Z, Y, X = jnp.meshgrid(z, y, x, indexing="ij")

    kx = 2 * jnp.pi / grid.Lx  # Fundamental wavenumber in x
    ky = 2 * jnp.pi / grid.Ly  # Fundamental wavenumber in y

    z_plus_k = jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=complex)
    z_minus_k = jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=complex)

    scale = float(grid.Nx)

    z_plus_k = z_plus_k.at[0, 0, 1].set(-1.0 * scale)  # z+: kx=1, ky=0
    z_plus_k = z_plus_k.at[0, 0, 2].set(+0.5 * scale)  # z+: kx=2, ky=0

    z_minus_k = z_minus_k.at[0, 0, 1].set(-1.0 * scale)  # z-: kx=1, ky=0
    z_minus_k = z_minus_k.at[0, 0, 2].set(-0.5 * scale)  # z-: kx=2, ky=0
    z_minus_k = z_minus_k.at[0, 1, 0].set(-2.0 * scale)  # z-: kx=0, ky=+1
    z_minus_k = z_minus_k.at[0, grid.Ny - 1, 0].set(-2.0 * scale)  # z-: kx=0, ky=-1

    g = jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1, M + 1), dtype=complex)

    return KRMHDState(
        z_plus=z_plus_k,
        z_minus=z_minus_k,
        g=g,
        M=M,
        beta_i=beta_i,
        v_th=v_th,
        nu=nu,
        Lambda=Lambda,
        time=0.0,
        grid=grid,
    )
