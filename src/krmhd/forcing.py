"""White-noise forcing for driven turbulence (Thesis §2.5.1).

Forcing is added in Fourier space on a band of integer mode numbers n, with
k = 2πn/L. The Alfvén forcers add the same F to z⁺ and z⁻, so they drive φ
(u⊥) and leave A∥ (δB⊥) unforced. force_hermite_moments* force g_m directly.

Timestep scaling: each step adds the increment (amplitude/√dt)·ξ, ξ ~ N(0,1),
not a force times dt. Energy per step ∝ amplitude²/dt, so the injection rate is
∝ amplitude²/dt²: halving dt at fixed amplitude raises it 4×. Rescale
amplitude ∝ dt to hold it fixed (WhiteNoiseBand.dt_ref does this every step
of the device run loop). In steady state ⟨ε_inj⟩ = ⟨ε_diss⟩.

References: Thesis §2.5.1; Elenbaas, Schukraft & Schubert (2008) MNRAS.
"""

from dataclasses import dataclass
from functools import partial
from typing import Literal, Optional, Tuple
import jax
import jax.numpy as jnp
from jax import Array

from krmhd.physics import KRMHDState, energy
from krmhd.spectral import SpectralGrid3D, enforce_hermitian, _rfft_partner  # noqa: F401


def _mode_to_wavenumber(n: int, L: float) -> float:
    """k = 2πn/L for mode number n ≥ 1."""
    if n <= 0:
        raise ValueError(f"Mode number must be positive, got n={n}")
    return 2.0 * jnp.pi * n / L


# Hermitian projection of the kx=0/Nyquist planes (Issue #156), shared from
# spectral.py (Issue #165); the alias keeps the kernels and tests unchanged.
_enforce_rfft_hermitian = enforce_hermitian


@partial(jax.jit, static_argnums=(10,))
def _gaussian_white_noise_fourier_perp_lowkz_jit(
    kx: Array,
    ky: Array,
    kz: Array,
    amplitude: float,
    kperp_min: float,
    kperp_max: float,
    kz_allowed: Array,
    dt: float,
    real_part: Array,
    imag_part: Array,
    Nx_full: int,
) -> Array:
    """JIT core of gaussian_white_noise_fourier_perp_lowkz: noise on kperp_min ≤ k⊥ ≤ kperp_max and the kz planes where kz_allowed [Nz] is True.

    real_part, imag_part are N(0,1) draws [Nz, Ny, Nx//2+1]. Nx_full (static)
    decides whether a Nyquist plane exists.
    """
    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]
    kz_3d = kz[:, jnp.newaxis, jnp.newaxis]

    k_perp = jnp.sqrt(kx_3d**2 + ky_3d**2)

    perp_mask = (k_perp >= kperp_min) & (k_perp <= kperp_max)
    kz_mask = kz_allowed[:, jnp.newaxis, jnp.newaxis]
    mask = perp_mask & kz_mask

    scale = amplitude / jnp.sqrt(dt)
    noise = (real_part + 1j * imag_part) * scale

    forced_field = noise * mask.astype(noise.dtype)

    forced_field = _enforce_rfft_hermitian(forced_field, Nx_full)

    forced_field = forced_field.at[0, 0, 0].set(0.0 + 0.0j)
    return forced_field


@partial(jax.jit, static_argnums=(9,))
def _gaussian_white_noise_fourier_jit(
    kx: Array,
    ky: Array,
    kz: Array,
    amplitude: float,
    k_min: float,
    k_max: float,
    dt: float,
    real_part: Array,
    imag_part: Array,
    Nx_full: int,
) -> Array:
    """JIT core of gaussian_white_noise_fourier: (amplitude/√dt)·(real_part + i·imag_part) on k_min ≤ |k| ≤ k_max.

    Nx_full (static) decides whether a Nyquist plane exists.
    """
    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]
    kz_3d = kz[:, jnp.newaxis, jnp.newaxis]

    k_mag = jnp.sqrt(kx_3d**2 + ky_3d**2 + kz_3d**2)

    forcing_mask = (k_mag >= k_min) & (k_mag <= k_max)

    # dE/dt ∝ amplitude²/dt² (Issue #159). The cast rounds the scale to the noise
    # precision, so a Python-float dt and a traced float64 dt (krmhd.runloop)
    # give the same increment.
    scale = (amplitude / jnp.sqrt(dt)).astype(real_part.dtype)

    noise = (real_part + 1j * imag_part) * scale

    forced_field = noise * forcing_mask.astype(noise.dtype)

    forced_field = forced_field.at[0, 0, 0].set(0.0 + 0.0j)

    # irfftn drops an anti-Hermitian part on the kx=0/Nyquist planes, but it
    # would stay in the state and in diagnostics (Issue #156).
    forced_field = _enforce_rfft_hermitian(forced_field, Nx_full)

    return forced_field


@partial(jax.jit, static_argnums=(9,))
def _gandalf_forcing_fourier_jit(
    kx: Array,
    ky: Array,
    kz: Array,
    fampl: float,
    k_min: float,
    k_max: float,
    dt: float,
    random_amplitude: Array,
    random_phase: Array,
    Nx_full: int,
) -> Array:
    """JIT core of gandalf_forcing_fourier: |F| = (1/k⊥)·sqrt((fampl/dt)·|log r|) on k_min ≤ |k| ≤ k_max.

    random_amplitude r is uniform in (0, 1], random_phase uniform in [0, 2π].
    Nx_full (static) decides whether a Nyquist plane exists.
    """
    kx_3d = kx[jnp.newaxis, jnp.newaxis, :]
    ky_3d = ky[jnp.newaxis, :, jnp.newaxis]
    kz_3d = kz[:, jnp.newaxis, jnp.newaxis]

    k_perp = jnp.sqrt(kx_3d**2 + ky_3d**2)

    k_mag = jnp.sqrt(kx_3d**2 + ky_3d**2 + kz_3d**2)

    forcing_mask = (k_mag >= k_min) & (k_mag <= k_max) & (k_perp > 0)

    inv_k_perp = jnp.where(forcing_mask, 1.0 / jnp.where(forcing_mask, k_perp, 1.0), 0.0)

    log_factor = jnp.sqrt(jnp.abs((fampl / dt) * jnp.log(random_amplitude)))

    amplitude = inv_k_perp * log_factor

    # Phase in [0, 2π]; the original draws π(2r - 1) ∈ [-π, π], the same distribution.
    forced_field = amplitude * jnp.exp(1j * random_phase)

    forced_field = _enforce_rfft_hermitian(forced_field, Nx_full)

    return forced_field


def gandalf_forcing_fourier(
    grid: SpectralGrid3D,
    fampl: float,
    n_min: int,
    n_max: int,
    dt: float,
    key: Array,
) -> Tuple[Array, Array]:
    """Original GANDALF forcing (forcing.cu): |F| = (1/k⊥)·sqrt((fampl/dt)·|log r|), r ~ U(0, 1], random phase.

    Unlike gaussian_white_noise_fourier, the amplitude falls as 1/k⊥ and is
    ∝ sqrt(fampl/dt). The band is the full |k| shell with k = 2πn/min(Lx, Ly, Lz).
    fampl = 1.0 at 128³ in the thesis (Gandalf.in: fampl=1.0, nkstir=6,
    alpha_hyper=3, nu_hyper=1.0). Returns (forced_field, new_key).
    """
    L_min = min(grid.Lx, grid.Ly, grid.Lz)
    k_min = _mode_to_wavenumber(n_min, L_min)
    k_max = _mode_to_wavenumber(n_max, L_min)

    key, subkey1, subkey2 = jax.random.split(key, 3)

    # minval > 0 keeps log finite.
    random_amplitude = jax.random.uniform(subkey1, shape=(grid.Nz, grid.Ny, grid.Nx//2+1),
                                         minval=1e-10, maxval=1.0)

    random_phase = jax.random.uniform(subkey2, shape=(grid.Nz, grid.Ny, grid.Nx//2+1),
                                     minval=0.0, maxval=2.0*jnp.pi)

    forced_field = _gandalf_forcing_fourier_jit(
        grid.kx, grid.ky, grid.kz,
        fampl, k_min, k_max, dt,
        random_amplitude, random_phase,
        grid.Nx,
    )

    return forced_field, key


def gaussian_white_noise_fourier_perp_lowkz(
    grid: SpectralGrid3D,
    amplitude: float,
    n_min: int,
    n_max: int,
    max_nz: int,
    include_nz0: bool,
    dt: float,
    key: Array,
) -> Tuple[Array, Array]:
    """Gaussian white noise on the perpendicular band n⊥ ∈ [n_min, n_max] and the planes |n_z| ≤ max_nz.

    include_nz0=False drops n_z = 0. Keeping k∥ low respects the RMHD ordering
    k⊥ >> k∥. k⊥ uses Lx. Returns (forced_field, new_key).
    """
    if amplitude <= 0:
        raise ValueError(f"amplitude must be positive, got {amplitude}")
    _check_perp_lowkz_band(n_min, n_max, max_nz)
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    return _perp_lowkz_noise(grid, amplitude, n_min, n_max, max_nz, include_nz0, dt, key)


def _check_perp_lowkz_band(n_min: int, n_max: int, max_nz: int) -> None:
    """Validate the mode numbers of a perp_lowkz band."""
    if n_min <= 0 or n_max < n_min:
        raise ValueError(f"Invalid band: n_min={n_min}, n_max={n_max}")
    if max_nz < 0:
        raise ValueError(f"max_nz must be ≥ 0, got {max_nz}")


def _perp_lowkz_noise(
    grid: SpectralGrid3D,
    amplitude: float,
    n_min: int,
    n_max: int,
    max_nz: int,
    include_nz0: bool,
    dt: float,
    key: Array,
) -> Tuple[Array, Array]:
    """Array-level core of gaussian_white_noise_fourier_perp_lowkz, without validation.

    Traceable in dt and key, so it also runs inside jit (krmhd.runloop).
    """
    kperp_min = _mode_to_wavenumber(n_min, grid.Lx)
    kperp_max = _mode_to_wavenumber(n_max, grid.Lx)

    k1 = 2.0 * jnp.pi / grid.Lz
    kz = grid.kz
    # |n_z| as the nearest integer to |kz|/k1.
    nz_float = jnp.round(jnp.abs(kz) / k1)
    nz_int = nz_float.astype(jnp.int32)
    kz_allowed = nz_int <= max_nz
    if not include_nz0:
        kz_allowed = kz_allowed & (nz_int != 0)

    key, k1a, k1b = jax.random.split(key, 3)
    real_part = jax.random.normal(k1a, shape=(grid.Nz, grid.Ny, grid.Nx // 2 + 1))
    imag_part = jax.random.normal(k1b, shape=(grid.Nz, grid.Ny, grid.Nx // 2 + 1))

    forced_field = _gaussian_white_noise_fourier_perp_lowkz_jit(
        grid.kx, grid.ky, grid.kz,
        amplitude,
        float(kperp_min), float(kperp_max),
        kz_allowed,
        dt,
        real_part, imag_part,
        grid.Nx,
    )
    return forced_field, key


def force_alfven_modes_balanced(
    state: KRMHDState,
    amplitude: float,
    n_min: int,
    n_max: int,
    dt: float,
    key: Array,
    max_nz: int = 1,
    include_nz0: bool = False,
    correlation: float = 0.0,
) -> Tuple[KRMHDState, Array]:
    """Force z⁺ and z⁻ with independent perp_lowkz noise, to sustain counter-propagating interactions.

    amplitude is per field. correlation ρ ∈ [0, 1) mixes the z⁻ forcing as
    sqrt(1-ρ²)·F⁻ + ρ·F⁺; 0 (independent) is recommended. Returns (new_state, new_key).
    """
    if not (0.0 <= correlation < 1.0):
        raise ValueError(f"correlation must be in [0,1), got {correlation}")

    key, kA, kB, kMix = jax.random.split(key, 4)
    Fp, kA = gaussian_white_noise_fourier_perp_lowkz(
        state.grid, amplitude, n_min, n_max, max_nz, include_nz0, dt, kA
    )
    Fm, kB = gaussian_white_noise_fourier_perp_lowkz(
        state.grid, amplitude, n_min, n_max, max_nz, include_nz0, dt, kB
    )

    if correlation > 0.0:
        rho = jnp.float32(correlation)
        alpha = jnp.sqrt(jnp.maximum(0.0, 1.0 - rho * rho))
        Fm = alpha * Fm + rho * Fp

    z_plus_new = state.z_plus + Fp
    z_minus_new = state.z_minus + Fm

    new_state = KRMHDState(
        z_plus=z_plus_new,
        z_minus=z_minus_new,
        g=state.g,
        M=state.M,
        beta_i=state.beta_i,
        v_th=state.v_th,
        nu=state.nu,
        Lambda=state.Lambda,
        time=state.time,
        grid=state.grid,
    )
    return new_state, key


def gaussian_white_noise_fourier(
    grid: SpectralGrid3D,
    amplitude: float,
    n_min: int,
    n_max: int,
    dt: float,
    key: Array,
) -> Tuple[Array, Array]:
    """Band-limited Gaussian white noise on the isotropic shell n_min ≤ |n| ≤ n_max, k = 2πn/min(Lx, Ly, Lz).

    Needs n_min < n_max. ⟨F⟩ = 0 and ⟨|F(k)|²⟩ ∝ amplitude²/dt per call, so
    ε_inj ∝ amplitude²·N_modes/dt² (see module docstring). The shell includes the
    n_z = 0 plane and high-|n_z| modes with small k⊥; for the low-|n_z|
    perpendicular band use gaussian_white_noise_fourier_perp_lowkz.
    Returns (noise [Nz, Ny, Nx//2+1] complex64, new_key).
    """
    _check_shell_band(n_min, n_max)
    if amplitude <= 0:
        raise ValueError(f"amplitude must be positive, got {amplitude}")
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    return _shell_noise(grid, amplitude, n_min, n_max, dt, key)


def _check_shell_band(n_min: int, n_max: int) -> None:
    """Validate the mode numbers of an isotropic shell band."""
    if not isinstance(n_min, int) or not isinstance(n_max, int):
        raise TypeError(f"Mode numbers must be integers, got n_min={type(n_min).__name__}, n_max={type(n_max).__name__}")
    if n_min <= 0:
        raise ValueError(f"n_min must be positive, got n_min={n_min}")
    if n_min >= n_max:
        raise ValueError(f"n_min must be < n_max, got n_min={n_min}, n_max={n_max}")


def _shell_noise(
    grid: SpectralGrid3D,
    amplitude: float,
    n_min: int,
    n_max: int,
    dt: float,
    key: Array,
) -> Tuple[Array, Array]:
    """Array-level core of gaussian_white_noise_fourier, without validation.

    Traceable in dt and key, so it also runs inside jit (krmhd.runloop).
    """
    L_min = min(grid.Lx, grid.Ly, grid.Lz)
    k_min = _mode_to_wavenumber(n_min, L_min)
    k_max = _mode_to_wavenumber(n_max, L_min)

    key, subkey1, subkey2 = jax.random.split(key, 3)

    # float32 matches the float32 wavenumbers and complex64 z±; the sampling
    # noise of a stochastic force dwarfs float32 rounding.
    shape = (grid.Nz, grid.Ny, grid.Nx // 2 + 1)
    real_part = jax.random.normal(subkey1, shape, dtype=jnp.float32)
    imag_part = jax.random.normal(subkey2, shape, dtype=jnp.float32)

    noise_field = _gaussian_white_noise_fourier_jit(
        grid.kx,
        grid.ky,
        grid.kz,
        amplitude,
        k_min,
        k_max,
        dt,
        real_part,
        imag_part,
        grid.Nx,
    )

    return noise_field.astype(jnp.complex64), key


@dataclass(frozen=True)
class WhiteNoiseBand:
    """A white-noise forcing band: the amplitude and band arguments of force_alfven_modes and force_hermite_moments, validated once.

    draw(grid, dt, key) returns one increment (amplitude/√dt)·ξ on the band and
    the next key. "shell" draws as gaussian_white_noise_fourier and "perp_lowkz"
    as gaussian_white_noise_fourier_perp_lowkz (max_nz defaults to 1, include_nz0
    to False), with the same key splits and values. draw is traceable in dt and
    key, so krmhd.runloop calls it inside jit.

    The injection rate ∝ amplitude²/dt² changes with dt. With dt_ref set, draw
    uses amplitude·dt/dt_ref, so the band injects at the rate of `amplitude` at
    dt = dt_ref whatever dt the step takes. A run with adaptive dt sets dt_ref to
    its initial dt. With dt_ref = None, or dt = dt_ref, amplitude is used unchanged.
    """

    amplitude: float
    n_min: int
    n_max: int
    band: Literal["shell", "perp_lowkz"] = "shell"
    max_nz: Optional[int] = None
    include_nz0: Optional[bool] = None
    dt_ref: Optional[float] = None

    def __post_init__(self) -> None:
        if self.amplitude <= 0:
            raise ValueError(f"amplitude must be positive, got {self.amplitude}")
        if self.dt_ref is not None and not self.dt_ref > 0:
            raise ValueError(f"dt_ref must be positive, got {self.dt_ref}")
        if self.band == "shell":
            if self.max_nz is not None or self.include_nz0 is not None:
                raise ValueError(
                    "max_nz and include_nz0 apply only to band='perp_lowkz'; "
                    "the isotropic shell always includes n_z = 0"
                )
            _check_shell_band(self.n_min, self.n_max)
        elif self.band == "perp_lowkz":
            _check_perp_lowkz_band(self.n_min, self.n_max, self._max_nz)
        else:
            raise ValueError(f"band must be 'shell' or 'perp_lowkz', got {self.band!r}")

    @property
    def _max_nz(self) -> int:
        return 1 if self.max_nz is None else self.max_nz

    def draw(self, grid: SpectralGrid3D, dt: float, key: Array) -> Tuple[Array, Array]:
        """One forcing increment on the band and the next key."""
        amplitude = self.amplitude
        if self.dt_ref is not None:
            # Under jit, XLA rewrites dt/dt_ref as dt·(1/dt_ref) and reorders it
            # with 1/√dt, an ulp off at dt = dt_ref. The where keeps a step at
            # dt_ref bitwise equal to one without dt_ref.
            amplitude = jnp.where(dt == self.dt_ref, amplitude, amplitude * (dt / self.dt_ref))
        if self.band == "shell":
            return _shell_noise(grid, amplitude, self.n_min, self.n_max, dt, key)
        return _perp_lowkz_noise(
            grid, amplitude, self.n_min, self.n_max, self._max_nz,
            bool(self.include_nz0), dt, key,
        )


@partial(jax.jit, static_argnums=(2,))
def _add_to_moments(g: Array, increment: Array, moments: Tuple[int, ...]) -> Array:
    """g with increment [Nz, Ny, Nx//2+1] added to each moment m in moments.

    One scatter-add, so the result is the only new g-sized array; inside a
    jitted loop that donates g, XLA does it in place.
    """
    return g.at[..., jnp.asarray(moments)].add(increment[..., jnp.newaxis])


def force_alfven_modes(
    state: KRMHDState,
    amplitude: float,
    n_min: int,
    n_max: int,
    dt: float,
    key: Array,
    band: str = "shell",
    max_nz: Optional[int] = None,
    include_nz0: Optional[bool] = None,
) -> Tuple[KRMHDState, Array]:
    """Gaussian white-noise forcing of the Alfvén modes: z⁺ → z⁺ + F, z⁻ → z⁻ + F.

    The same F on both gives Δφ = F and ΔA∥ = 0: it drives u⊥ = ẑ × ∇φ and avoids
    the spurious large-scale reconnection a forced A∥ would cause (Elenbaas+ 2008,
    Schekochihin+ 2009).

    Forcing band (Issue #173):
    - band="shell" (default): the isotropic shell n_min ≤ |n| ≤ n_max
      (gaussian_white_noise_fourier). It includes the n_z = 0 plane, whose 2D modes
      cascade inversely in RMHD and can build a box-scale condensate, and high-|n_z|
      modes with small k⊥.
    - band="perp_lowkz": n⊥ ∈ [n_min, n_max] on the planes |n_z| ≤ max_nz
      (gaussian_white_noise_fourier_perp_lowkz). max_nz defaults to 1 and
      include_nz0 to False, so only |n_z| = 1 is forced, as in
      force_alfven_modes_balanced. Use it for critically balanced turbulence.
    max_nz and include_nz0 must be None with band="shell".
    Returns (new_state, new_key).
    """
    # The noise generators validate n_min, n_max and dt.
    if amplitude <= 0:
        raise ValueError(f"amplitude must be positive, got {amplitude}")

    if band == "shell":
        if max_nz is not None or include_nz0 is not None:
            raise ValueError(
                "max_nz and include_nz0 apply only to band='perp_lowkz'; "
                "the isotropic shell always includes n_z = 0"
            )
        forcing, key = gaussian_white_noise_fourier(
            state.grid, amplitude, n_min, n_max, dt, key
        )
    elif band == "perp_lowkz":
        forcing, key = gaussian_white_noise_fourier_perp_lowkz(
            state.grid, amplitude, n_min, n_max,
            1 if max_nz is None else max_nz,
            False if include_nz0 is None else include_nz0,
            dt, key,
        )
    else:
        raise ValueError(f"band must be 'shell' or 'perp_lowkz', got {band!r}")

    z_plus_new = state.z_plus + forcing
    z_minus_new = state.z_minus + forcing

    new_state = KRMHDState(
        z_plus=z_plus_new,
        z_minus=z_minus_new,
        g=state.g,
        M=state.M,
        beta_i=state.beta_i,
        v_th=state.v_th,
        nu=state.nu,
        Lambda=state.Lambda,
        time=state.time,
        grid=state.grid,
    )

    return new_state, key


def force_alfven_modes_gandalf(
    state: KRMHDState,
    fampl: float,
    n_min: int,
    n_max: int,
    dt: float,
    key: Array,
) -> Tuple[KRMHDState, Array]:
    """Original GANDALF forcing (gandalf_forcing_fourier) added identically to z⁺ and z⁻, so only φ is forced.

    This is full |k| shell forcing: it includes high-k_z modes with small k⊥ and
    is not RMHD-style low-k_z forcing. For that use
    force_alfven_modes(band="perp_lowkz") (φ only) or
    force_alfven_modes_balanced(max_nz=1) (independent z⁺ and z⁻).
    Returns (new_state, new_key).
    """
    if fampl <= 0:
        raise ValueError(f"fampl must be positive, got {fampl}")

    forcing, key = gandalf_forcing_fourier(
        state.grid, fampl, n_min, n_max, dt, key
    )

    z_plus_new = state.z_plus + forcing
    z_minus_new = state.z_minus + forcing

    new_state = KRMHDState(
        z_plus=z_plus_new,
        z_minus=z_minus_new,
        g=state.g,
        M=state.M,
        beta_i=state.beta_i,
        v_th=state.v_th,
        nu=state.nu,
        Lambda=state.Lambda,
        time=state.time,
        grid=state.grid,
    )

    return new_state, key


def _mode_triplet_to_indices(
    nx: int, ny: int, nz: int,
    Nx: int, Ny: int, Nz: int
) -> Tuple[int, int, int]:
    """Array indices (ix, iy, iz) of mode numbers (nx, ny, nz): ny, nz wrap modulo Ny, Nz; nx is kept, so nx < 0 still signals a conjugate mode."""
    ix = nx

    iy = ny % Ny
    iz = nz % Nz

    return ix, iy, iz


def _get_rfft_compatible_modes(
    mode_triplets: list
) -> list:
    """Map (nx, ny, nz) triplets to stored rfft modes (nx, ny, nz, conjugate).

    nx < 0 is stored as conj(-nx, -ny, -nz), by f(-k) = f*(k).
    """
    rfft_modes = []

    for nx, ny, nz in mode_triplets:
        if nx >= 0:
            rfft_modes.append((nx, ny, nz, False))
        else:
            rfft_modes.append((-nx, -ny, -nz, True))

    return rfft_modes


@partial(jax.jit, static_argnums=(0, 4))
def _gandalf_forcing_specific_jit(
    shape: Tuple[int, int, int],
    mode_indices: Array,
    conjugate_flags: Array,
    amplitudes: Array,
    Nx_full: int,
) -> Array:
    """Fourier field [Nz, Ny, Nx//2+1] forced only at the listed modes.

    mode_indices [N_modes, 3] holds (iz, iy, ix); amplitudes are conjugated where
    conjugate_flags is set. On the kx=0 plane (and kx=Nyquist for even Nx) the
    partner (kx, -ky, -kz) is stored too, and is set to the conjugate amplitude,
    so such a mode is forced as strongly as a kx > 0 mode (Issue #156).
    shape and Nx_full are static.
    """
    Nz, Ny, Nx_rfft = shape
    nyquist_idx = Nx_rfft - 1 if Nx_full % 2 == 0 else -1

    forced_field = jnp.zeros((Nz, Ny, Nx_rfft), dtype=jnp.complex64)

    for i in range(mode_indices.shape[0]):
        iz, iy, ix = mode_indices[i]
        amplitude = amplitudes[i]
        use_conjugate = conjugate_flags[i]

        amplitude = jnp.where(use_conjugate, jnp.conj(amplitude), amplitude)

        forced_field = forced_field.at[iz, iy, ix].set(amplitude)

        # On a self-paired plane, also set the stored partner (kx, -ky, -kz)
        iz_p = (Nz - iz) % Nz
        iy_p = (Ny - iy) % Ny
        on_paired_plane = (ix == 0) | (ix == nyquist_idx)
        forced_field = forced_field.at[iz_p, iy_p, ix].set(
            jnp.where(on_paired_plane, jnp.conj(amplitude), forced_field[iz_p, iy_p, ix])
        )

    # Self-conjugate modes (partner == mode) must be real; projection fixes them
    # and leaves every properly paired entry unchanged.
    return _enforce_rfft_hermitian(forced_field, Nx_full)


def force_alfven_modes_specific(
    state: KRMHDState,
    mode_triplets: list,
    fampl: float,
    dt: float,
    key: Array,
) -> Tuple[KRMHDState, Array]:
    """Force listed (nx, ny, nz) mode triplets, as the original GANDALF does, identically in z⁺ and z⁻.

    The original forces 6 modes with |n_z| = 1 (Gandalf.in nkstir=6, list
    hardcoded in forcing.cu):
        (1, 0, 1), (0, 1, 1), (-1, 0, 1), (1, 1, -1), (0, 1, -1), (-1, 1, -1)
    Each gets |F| = (1/k⊥)·sqrt((fampl/dt)·|log r|) with a random phase. Forcing
    only |n_z| = 1 respects k⊥ >> k∥ and injects 10-20× less energy than band
    forcing, which reaches k_z ~ 30 at 64³ and drives an exponential instability.
    Returns (new_state, new_key).
    """
    if fampl <= 0:
        raise ValueError(f"fampl must be positive, got {fampl}")
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    if not mode_triplets:
        raise ValueError("mode_triplets cannot be empty")

    grid = state.grid
    Nx, Ny, Nz = grid.Nx, grid.Ny, grid.Nz

    rfft_modes = _get_rfft_compatible_modes(mode_triplets)
    n_modes = len(rfft_modes)

    key, subkey1, subkey2 = jax.random.split(key, 3)

    # minval > 0 keeps log finite.
    random_amp = jax.random.uniform(subkey1, shape=(n_modes,),
                                    minval=1e-10, maxval=1.0)

    random_phase = jax.random.uniform(subkey2, shape=(n_modes,),
                                     minval=0.0, maxval=2.0*jnp.pi)

    mode_indices = []
    conjugate_flags = []
    amplitudes = []

    for i, (nx_stored, ny_stored, nz_stored, conjugate) in enumerate(rfft_modes):
        ix, iy, iz = _mode_triplet_to_indices(nx_stored, ny_stored, nz_stored,
                                              Nx, Ny, Nz)

        kx = grid.kx[ix] if ix < len(grid.kx) else 0.0
        ky = grid.ky[iy] if iy < len(grid.ky) else 0.0
        k_perp = jnp.sqrt(kx**2 + ky**2)
        k_perp_safe = jnp.maximum(k_perp, 1e-10)

        log_factor = jnp.sqrt(jnp.abs((fampl / dt) * jnp.log(random_amp[i])))
        amplitude_mag = (1.0 / k_perp_safe) * log_factor

        amplitude = amplitude_mag * jnp.exp(1j * random_phase[i])

        mode_indices.append([iz, iy, ix])
        conjugate_flags.append(conjugate)
        amplitudes.append(amplitude)

    mode_indices = jnp.array(mode_indices, dtype=jnp.int32)
    conjugate_flags = jnp.array(conjugate_flags, dtype=jnp.bool_)
    amplitudes = jnp.array(amplitudes, dtype=jnp.complex64)

    shape = (Nz, Ny, Nx // 2 + 1)
    forcing = _gandalf_forcing_specific_jit(shape, mode_indices,
                                            conjugate_flags, amplitudes, Nx)

    z_plus_new = state.z_plus + forcing
    z_minus_new = state.z_minus + forcing

    new_state = KRMHDState(
        z_plus=z_plus_new,
        z_minus=z_minus_new,
        g=state.g,
        M=state.M,
        beta_i=state.beta_i,
        v_th=state.v_th,
        nu=state.nu,
        Lambda=state.Lambda,
        time=state.time,
        grid=state.grid,
    )

    return new_state, key


def force_hermite_moments(
    state: KRMHDState,
    amplitude: float,
    n_min: int,
    n_max: int,
    dt: float,
    key: Array,
    forced_moments: Tuple[int, ...] = (0,),
    band: str = "shell",
    max_nz: Optional[int] = None,
    include_nz0: Optional[bool] = None,
) -> Tuple[KRMHDState, Array]:
    """Gaussian white-noise forcing of Hermite moments: g_m → g_m + F for each m in forced_moments (default g₀ only).

    One noise field F is added to every forced moment, e.g. (0,) for density g₀,
    (0, 1) adding parallel velocity g₁, (0, 1, 2) adding parallel pressure g₂.

    Needed for kinetic FDT validation (Thesis Ch. 3, Eq 3.26; Kanekar et al. 2015
    J. Plasma Phys. 81), the Langevin equation
        ∂g₀/∂t + ∂(g₁/√2)/∂z = χ(t).
    force_alfven_modes excites g_m only through nonlinear coupling. The
    steady-state ⟨|g_m(k)|²⟩ (Thesis Eq 3.37) falls with m as streaming carries
    free energy to high m until collisions cut it off at m_crit ~ k∥v_th/ν.

    Forcing band (Issue #174):
    - band="shell" (default): the isotropic shell k_min ≤ |k| ≤ k_max of
      gaussian_white_noise_fourier, k = 2πn/min(Lx, Ly, Lz); needs n_min < n_max.
      It includes the k⊥ = 0 modes (0, 0, ±n_z). There both nonlinear terms,
      {Φ, g} and {Ψ, g}, vanish (every triad through k⊥ = 0 has p × q = 0), so
      free energy injected there never cascades in k⊥: it only phase mixes and is
      removed by collisions or η_z. Keep this band for linear FDT validation.
    - band="perp_lowkz": the band of force_alfven_modes_balanced,
      n_min ≤ k⊥Lx/2π ≤ n_max (n_min = n_max allowed) and |n_z| ≤ max_nz
      (default 1), n_z = 0 excluded unless include_nz0=True. It never forces
      k⊥ = 0. Use it in turbulence runs that measure how much compressive free
      energy cascades in k⊥ versus phase mixes.
    max_nz and include_nz0 must be None with band="shell".
    Returns (new_state, new_key).
    """
    from typing import Tuple as TupleType

    # The noise generators validate n_min and n_max.
    if amplitude <= 0:
        raise ValueError(f"amplitude must be positive, got {amplitude}")
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    if not forced_moments:
        raise ValueError("forced_moments cannot be empty")
    if not isinstance(forced_moments, (tuple, list)):
        raise TypeError(f"forced_moments must be tuple or list, got {type(forced_moments)}")
    if band not in ("shell", "perp_lowkz"):
        raise ValueError(f"band must be 'shell' or 'perp_lowkz', got {band!r}")
    if band == "shell" and (max_nz is not None or include_nz0 is not None):
        raise ValueError(
            "max_nz and include_nz0 apply only to band='perp_lowkz'; "
            "the default 'shell' band is isotropic in |k|"
        )

    for m in forced_moments:
        if not isinstance(m, int):
            raise TypeError(f"Moment indices must be integers, got {type(m).__name__} for m={m}")
        if m < 0:
            raise ValueError(f"Moment indices must be non-negative, got m={m}")
        if m > state.M:
            raise ValueError(f"Moment index m={m} exceeds M={state.M}")

    if band == "shell":
        forcing, key = gaussian_white_noise_fourier(
            state.grid, amplitude, n_min, n_max, dt, key
        )
    else:
        forcing, key = gaussian_white_noise_fourier_perp_lowkz(
            state.grid, amplitude, n_min, n_max,
            1 if max_nz is None else max_nz,
            False if include_nz0 is None else include_nz0,
            dt, key,
        )
    forcing = forcing.astype(state.g.dtype)

    g_new = _add_to_moments(state.g, forcing, tuple(forced_moments))

    new_state = KRMHDState(
        z_plus=state.z_plus,
        z_minus=state.z_minus,
        g=g_new,
        M=state.M,
        beta_i=state.beta_i,
        v_th=state.v_th,
        nu=state.nu,
        Lambda=state.Lambda,
        time=state.time,
        grid=state.grid,
    )

    return new_state, key


def force_hermite_moments_specific(
    state: KRMHDState,
    mode_triplets: list,
    amplitude: float,
    dt: float,
    key: Array,
    forced_moments: Tuple[int, ...] = (0,),
) -> Tuple[KRMHDState, Array]:
    """Force listed (nx, ny, nz) mode triplets of the Hermite moments in forced_moments with white noise amplitude/√dt and a random phase.

    For single- or few-mode Hermite cascade tests of the Langevin equation
    ∂g₀/∂t + ∂(g₁/√2)/∂z = χ(k,t) (Thesis Ch. 3, Eq 3.26-3.28, 3.37). Forcing one
    k_z ≠ 0 mode, e.g. [(0, 0, 1)], drives streaming to high m against
    collisions; the expected spectrum is E_m ~ m^(-1/2). dE/dt ∝ amplitude²/dt²
    (see module docstring). Returns (new_state, new_key).
    """
    from typing import Tuple as TupleType

    if amplitude <= 0:
        raise ValueError(f"amplitude must be positive, got {amplitude}")
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    if not mode_triplets:
        raise ValueError("mode_triplets cannot be empty")
    if not forced_moments:
        raise ValueError("forced_moments cannot be empty")
    if not isinstance(forced_moments, (tuple, list)):
        raise TypeError(f"forced_moments must be tuple or list, got {type(forced_moments)}")

    for m in forced_moments:
        if not isinstance(m, int):
            raise TypeError(f"Moment indices must be integers, got {type(m).__name__} for m={m}")
        if m < 0:
            raise ValueError(f"Moment indices must be non-negative, got m={m}")
        if m > state.M:
            raise ValueError(f"Moment index m={m} exceeds M={state.M}")

    grid = state.grid
    Nx, Ny, Nz = grid.Nx, grid.Ny, grid.Nz

    rfft_modes = _get_rfft_compatible_modes(mode_triplets)
    n_modes = len(rfft_modes)

    key, subkey = jax.random.split(key)
    random_phase = jax.random.uniform(subkey, shape=(n_modes,),
                                     minval=0.0, maxval=2.0*jnp.pi)

    mode_indices = []
    conjugate_flags = []
    amplitudes = []

    amp_scale = amplitude / jnp.sqrt(dt)

    for i, (nx_stored, ny_stored, nz_stored, conjugate) in enumerate(rfft_modes):
        ix, iy, iz = _mode_triplet_to_indices(nx_stored, ny_stored, nz_stored,
                                              Nx, Ny, Nz)

        amplitude_complex = amp_scale * jnp.exp(1j * random_phase[i])

        mode_indices.append([iz, iy, ix])
        conjugate_flags.append(conjugate)
        amplitudes.append(amplitude_complex)

    mode_indices = jnp.array(mode_indices, dtype=jnp.int32)
    conjugate_flags = jnp.array(conjugate_flags, dtype=jnp.bool_)
    amplitudes = jnp.array(amplitudes, dtype=jnp.complex64)

    shape = (Nz, Ny, Nx // 2 + 1)
    forcing = _gandalf_forcing_specific_jit(shape, mode_indices,
                                            conjugate_flags, amplitudes, Nx)

    g_new = _add_to_moments(state.g, forcing, tuple(forced_moments))

    new_state = KRMHDState(
        z_plus=state.z_plus,
        z_minus=state.z_minus,
        g=g_new,
        M=state.M,
        beta_i=state.beta_i,
        v_th=state.v_th,
        nu=state.nu,
        Lambda=state.Lambda,
        time=state.time,
        grid=state.grid,
    )

    return new_state, key


def compute_energy_injection_rate(
    state_before: KRMHDState,
    state_after: KRMHDState,
    dt: float,
) -> float:
    """Instantaneous injection rate ε_inj = (E_after - E_before)/dt of one forcing realization.

    It can be negative and fluctuates by O(⟨ε_inj⟩) between realizations. For
    energy balance ⟨ε_inj⟩ = ⟨ε_diss⟩, time-average over many steps. dt only
    converts ΔE to a rate.
    """
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")

    energy_before = energy(state_before)["total"]
    energy_after = energy(state_after)["total"]

    energy_injection_rate = (energy_after - energy_before) / dt

    return float(energy_injection_rate)
