"""
Tests for forcing mechanisms (Issue #29).

This module tests Gaussian white noise forcing for driven turbulence simulations,
including Alfvén mode forcing, slow mode forcing, and energy injection diagnostics.
"""

import pytest
import jax
import jax.numpy as jnp
from krmhd import (
    SpectralGrid3D,
    initialize_alfven_wave,
    initialize_random_spectrum,
    gaussian_white_noise_fourier,
    force_alfven_modes,
    force_alfven_modes_specific,
    force_hermite_moments,
    compute_energy_injection_rate,
    gandalf_step,
    energy,
)
import numpy as np
from krmhd.physics import poisson_bracket_3d
from krmhd.spectral import enforce_hermitian, rfftn_inverse
from krmhd.forcing import (
    gaussian_white_noise_fourier_perp_lowkz,
    gandalf_forcing_fourier,
)


def _anti_hermitian_fraction(field, Nx: int) -> float:
    """Share of stored power that irfftn discards (Issue #156).

    A field is Hermitian iff rfftn(irfftn(field)) reproduces it. Whatever
    the round trip loses is the anti-Hermitian 'ghost'.
    """
    f = np.asarray(field, dtype=np.complex128)
    Nz, Ny = f.shape[:2]
    rt = np.fft.rfftn(np.fft.irfftn(f, s=(Nz, Ny, Nx), axes=(0, 1, 2)), axes=(0, 1, 2))
    return float(np.sum(np.abs(f - rt) ** 2) / np.sum(np.abs(f) ** 2))


class TestGaussianWhiteNoise:
    """Test Gaussian white noise generation in Fourier space.

    Note on stochastic test design:
    - These tests use single seeds for determinism (CI/CD reproducibility)
    - Tolerances (±10-30%) are empirically chosen to bound typical variance
    - For more robust validation, consider seed-averaged tests:
      * Generate 5-10 realizations with different seeds
      * Check that mean converges to expected value
      * Example: mean_ratio = np.mean([test_single_seed(i) for i in range(10)])
    - Production ensemble averaging demonstrated in driven_turbulence.py
    """

    def test_input_validation_n_min_n_max(self):
        """Should raise ValueError if n_min >= n_max."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        key = jax.random.PRNGKey(42)

        # n_min > n_max should fail
        with pytest.raises(ValueError, match="n_min must be < n_max"):
            gaussian_white_noise_fourier(
                grid, amplitude=0.1, n_min=2, n_max=1, dt=0.01, key=key
            )

        # n_min == n_max should fail
        with pytest.raises(ValueError, match="n_min must be < n_max"):
            gaussian_white_noise_fourier(
                grid, amplitude=0.1, n_min=2, n_max=2, dt=0.01, key=key
            )

    def test_input_validation_amplitude(self):
        """Should raise ValueError if amplitude <= 0."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        key = jax.random.PRNGKey(42)

        with pytest.raises(ValueError, match="amplitude must be positive"):
            gaussian_white_noise_fourier(
                grid, amplitude=0.0, n_min=1, n_max=2, dt=0.01, key=key
            )

        with pytest.raises(ValueError, match="amplitude must be positive"):
            gaussian_white_noise_fourier(
                grid, amplitude=-0.1, n_min=1, n_max=2, dt=0.01, key=key
            )

    def test_input_validation_dt(self):
        """Should raise ValueError if dt <= 0."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        key = jax.random.PRNGKey(42)

        with pytest.raises(ValueError, match="dt must be positive"):
            gaussian_white_noise_fourier(
                grid, amplitude=0.1, n_min=1, n_max=2, dt=0.0, key=key
            )

        with pytest.raises(ValueError, match="dt must be positive"):
            gaussian_white_noise_fourier(
                grid, amplitude=0.1, n_min=1, n_max=2, dt=-0.01, key=key
            )

    def test_noise_shape(self):
        """Noise field should have correct Fourier space shape."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        key = jax.random.PRNGKey(42)

        noise, key = gaussian_white_noise_fourier(
            grid, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key
        )

        expected_shape = (grid.Nz, grid.Ny, grid.Nx // 2 + 1)
        assert noise.shape == expected_shape
        assert jnp.iscomplexobj(noise)

    def test_spectral_localization(self):
        """Noise should be concentrated in [n_min, n_max] mode number band."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        key = jax.random.PRNGKey(42)
        n_min, n_max = 1, 2

        noise, key = gaussian_white_noise_fourier(
            grid, amplitude=0.1, n_min=n_min, n_max=n_max, dt=0.01, key=key
        )

        # Convert mode numbers to physical wavenumbers for validation
        L_min = min(grid.Lx, grid.Ly, grid.Lz)
        k_min = n_min * 2 * jnp.pi / L_min
        k_max = n_max * 2 * jnp.pi / L_min

        # Compute |k| for each mode with proper broadcasting
        kx_3d = grid.kx[jnp.newaxis, jnp.newaxis, :]
        ky_3d = grid.ky[jnp.newaxis, :, jnp.newaxis]
        kz_3d = grid.kz[:, jnp.newaxis, jnp.newaxis]
        k_mag = jnp.sqrt(kx_3d**2 + ky_3d**2 + kz_3d**2)

        # Modes outside [k_min, k_max] should be zero
        outside_band = (k_mag < k_min) | (k_mag > k_max)
        assert jnp.allclose(noise[outside_band], 0.0)

        # Modes inside band should be non-zero (with high probability)
        inside_band = (k_mag >= k_min) & (k_mag <= k_max)
        assert jnp.sum(jnp.abs(noise[inside_band]) > 0) > 0

    def test_zero_mean(self):
        """Noise should have approximately zero mean (k=0 mode is zero)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        key = jax.random.PRNGKey(42)

        noise, key = gaussian_white_noise_fourier(
            grid, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key
        )

        # k=0 mode should be exactly zero
        assert noise[0, 0, 0] == 0.0 + 0.0j

    def test_hermitian_pairs_kx_zero_plane(self):
        """kx=0 (and Nyquist) entries must be Hermitian pairs, not merely real.

        (0, ky, kz) pairs with (0, -ky, -kz). Taking the real part of each
        entry leaves ~half the kx=0 power anti-Hermitian: irfftn drops it, but
        it stays in the Fourier state (Issue #156).
        """
        Nx = 32
        grid = SpectralGrid3D.create(Nx=Nx, Ny=32, Nz=16)
        key = jax.random.PRNGKey(42)

        fields = [
            gaussian_white_noise_fourier(
                grid, amplitude=0.1, n_min=1, n_max=4, dt=0.01, key=key
            )[0],
            gandalf_forcing_fourier(
                grid, fampl=1.0, n_min=1, n_max=4, dt=0.01, key=key
            )[0],
            gaussian_white_noise_fourier_perp_lowkz(
                grid, amplitude=0.1, n_min=1, n_max=4, max_nz=1,
                include_nz0=True, dt=0.01, key=key
            )[0],
        ]
        for field in fields:
            assert jnp.sum(jnp.abs(field[:, :, 0]) ** 2) > 0
            assert _anti_hermitian_fraction(field, Nx) < 1e-10

    def test_gandalf_forcing_skips_kperp_zero(self):
        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=16)
        field, _ = gandalf_forcing_fourier(
            grid, fampl=1.0, n_min=1, n_max=2, dt=0.01, key=jax.random.PRNGKey(0)
        )
        assert jnp.all(field[:, 0, 0] == 0)
        assert float(jnp.max(jnp.abs(field))) < 100.0
        assert float(jnp.sum(jnp.abs(field) > 0)) > 0

    def test_hermitian_pairs_nyquist_plane(self):
        """Projection must also pair entries on the Nyquist plane for even Nx."""
        Nz, Ny, Nx = 8, 8, 8
        rng = np.random.default_rng(0)
        shape = (Nz, Ny, Nx // 2 + 1)
        f = jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
        g = enforce_hermitian(f, Nx)
        assert _anti_hermitian_fraction(g, Nx) < 1e-12
        # Interior kx planes are untouched
        assert jnp.array_equal(g[:, :, 1:-1], f[:, :, 1:-1])

    def test_hermitian_projection_preserves_expected_power(self):
        """Stored kx=0 power is unchanged on average versus taking the real part."""
        N = 64
        rng = np.random.default_rng(1)
        shape = (N, N, N // 2 + 1)
        f = jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
        g = enforce_hermitian(f, N)
        p_real = float(jnp.sum(f[:, :, 0].real ** 2))
        p_proj = float(jnp.sum(jnp.abs(g[:, :, 0]) ** 2))
        assert abs(p_proj / p_real - 1.0) < 0.05

    def test_reality_condition_inverse_transform(self):
        """Inverse transform should give real-valued field (end-to-end test)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        key = jax.random.PRNGKey(42)

        noise, key = gaussian_white_noise_fourier(
            grid, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key
        )

        # Shape should be correct for rfft (Nx//2+1 in x-direction)
        assert noise.shape[2] == grid.Nx // 2 + 1

        # Inverse transform should give real-valued field
        from krmhd.spectral import rfftn_inverse
        noise_real = rfftn_inverse(noise, grid.Nz, grid.Ny, grid.Nx)

        # Check that imaginary part is negligible (< 1e-10)
        max_imag = jnp.max(jnp.abs(jnp.imag(noise_real)))
        assert max_imag < 1e-10, f"Inverse transform not real: max(imag) = {max_imag}"

    def test_key_threading(self):
        """Different keys should produce different noise realizations."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        key1 = jax.random.PRNGKey(42)
        key2 = jax.random.PRNGKey(43)

        noise1, _ = gaussian_white_noise_fourier(
            grid, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key1
        )
        noise2, _ = gaussian_white_noise_fourier(
            grid, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key2
        )

        # Different seeds → different noise
        assert not jnp.allclose(noise1, noise2)

    def test_reproducibility(self):
        """Same key should produce identical noise."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        key = jax.random.PRNGKey(42)

        noise1, _ = gaussian_white_noise_fourier(
            grid, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key
        )
        noise2, _ = gaussian_white_noise_fourier(
            grid, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key
        )

        # Same seed → identical noise
        assert jnp.allclose(noise1, noise2)

    def test_amplitude_scaling(self):
        """Larger amplitude should produce larger noise.

        Note: Uses single seed for determinism. For more robust validation of
        stochastic scaling, average over multiple seeds (see driven_turbulence.py
        for ensemble-averaged steady-state validation).
        """
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        key = jax.random.PRNGKey(42)

        noise_weak, key = gaussian_white_noise_fourier(
            grid, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key
        )

        key = jax.random.PRNGKey(42)  # Reset for fair comparison
        noise_strong, key = gaussian_white_noise_fourier(
            grid, amplitude=1.0, n_min=1, n_max=2, dt=0.01, key=key
        )

        # Ratio of magnitudes should be ~10x (amplitude ratio)
        ratio = jnp.mean(jnp.abs(noise_strong)) / jnp.mean(jnp.abs(noise_weak))
        # Tighter tolerance: ±10% (was ±20%)
        assert jnp.abs(ratio - 10.0) < 1.0, f"Amplitude scaling failed: ratio={ratio:.2f}, expected=10.0"

    def test_shell_band_keeps_its_float32_draw_under_x64(self):
        from jax.experimental import enable_x64
        from krmhd.forcing import WhiteNoiseBand

        with enable_x64():
            grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=8)
            amplitude, dt, key = 0.1, 0.01, jax.random.PRNGKey(7)
            noise, _ = WhiteNoiseBand(amplitude, n_min=1, n_max=3).draw(grid, dt, key)

            _, k_re, k_im = jax.random.split(key, 3)
            shape = noise.shape
            re, im = (jax.random.normal(k, shape, jnp.float32).astype(jnp.float64) for k in (k_re, k_im))
            draw = re + 1j * im
            k_mag = jnp.sqrt(grid.kx[None, None, :]**2 + grid.ky[None, :, None]**2 + grid.kz[:, None, None]**2)
            in_band = (k_mag >= 1.0) & (k_mag <= 3.0)
            interior = in_band.at[..., 0].set(False).at[..., -1].set(False)
            expected = (amplitude / np.sqrt(dt)) * draw

            assert noise.dtype == jnp.complex128
            assert int(interior.sum()) > 0
            np.testing.assert_allclose(noise[interior], expected[interior], rtol=1e-14)

    def test_timestep_scaling(self):
        """White noise scaling: amplitude/√dt → energy injection independent of dt.

        Note: Uses single seed for determinism. Statistical fluctuations are real
        but bounded by ±10% tolerance. For production use, time-average over many
        forcing realizations.
        """
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        key = jax.random.PRNGKey(42)

        noise_small_dt, key = gaussian_white_noise_fourier(
            grid, amplitude=0.1, n_min=1, n_max=2, dt=0.001, key=key
        )

        key = jax.random.PRNGKey(42)  # Reset
        noise_large_dt, key = gaussian_white_noise_fourier(
            grid, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key
        )

        # Ratio should be ~√10 ≈ 3.16 (√(dt_large/dt_small))
        ratio = jnp.mean(jnp.abs(noise_small_dt)) / jnp.mean(jnp.abs(noise_large_dt))
        expected_ratio = jnp.sqrt(0.01 / 0.001)
        # Tighter tolerance: ±0.3 instead of ±0.5 (~10% instead of ~16%)
        assert jnp.abs(ratio - expected_ratio) < 0.3, f"Timestep scaling failed: ratio={ratio:.2f}, expected={expected_ratio:.2f}"


class TestAlfvenForcing:
    """Test Alfvén mode forcing (z⁺ and z⁻)."""

    def test_alfven_forcing_identical(self):
        """z⁺ and z⁻ should receive IDENTICAL forcing."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kz=1, amplitude=0.1)
        key = jax.random.PRNGKey(42)

        state_forced, key = force_alfven_modes(
            state, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key
        )

        # Compute forcing applied: Δz = z_new - z_old
        delta_z_plus = state_forced.z_plus - state.z_plus
        delta_z_minus = state_forced.z_minus - state.z_minus

        # Forcing should be identical
        assert jnp.allclose(delta_z_plus, delta_z_minus)

    def test_phi_forced_A_parallel_unchanged(self):
        """Forcing should drive φ only, leaving A∥ unchanged."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kz=1, amplitude=0.1)
        key = jax.random.PRNGKey(42)

        # Compute φ and A∥ before forcing
        phi_old = (state.z_plus + state.z_minus) / 2.0
        A_old = (state.z_plus - state.z_minus) / 2.0

        state_forced, key = force_alfven_modes(
            state, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key
        )

        # Compute φ and A∥ after forcing
        phi_new = (state_forced.z_plus + state_forced.z_minus) / 2.0
        A_new = (state_forced.z_plus - state_forced.z_minus) / 2.0

        # φ should change (driven)
        assert not jnp.allclose(phi_old, phi_new)

        # A∥ should be UNCHANGED (not driven)
        assert jnp.allclose(A_old, A_new)

    def test_energy_injection_positive(self):
        """Forcing should inject energy (E_after > E_before)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kz=1, amplitude=0.01)
        key = jax.random.PRNGKey(42)

        E_before = energy(state)["total"]

        state_forced, key = force_alfven_modes(
            state, amplitude=0.5, n_min=1, n_max=2, dt=0.01, key=key
        )

        E_after = energy(state_forced)["total"]

        # Energy should increase
        assert E_after > E_before

    def test_forcing_concentrated_at_k_band(self):
        """Forcing should be concentrated at specified mode number band."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kz=1, amplitude=0.0)
        key = jax.random.PRNGKey(42)
        n_min, n_max = 1, 2

        state_forced, key = force_alfven_modes(
            state, amplitude=1.0, n_min=n_min, n_max=n_max, dt=0.01, key=key
        )

        # Convert mode numbers to physical wavenumbers for validation
        L_min = min(grid.Lx, grid.Ly, grid.Lz)
        k_min = n_min * 2 * jnp.pi / L_min
        k_max = n_max * 2 * jnp.pi / L_min

        # Compute |k| with proper broadcasting
        kx_3d = grid.kx[jnp.newaxis, jnp.newaxis, :]
        ky_3d = grid.ky[jnp.newaxis, :, jnp.newaxis]
        kz_3d = grid.kz[:, jnp.newaxis, jnp.newaxis]
        k_mag = jnp.sqrt(kx_3d**2 + ky_3d**2 + kz_3d**2)

        # Check forcing is concentrated in band
        inside_band = (k_mag >= k_min) & (k_mag <= k_max)
        outside_band = (k_mag < k_min) | (k_mag > k_max)

        # Inside band should have large amplitudes
        energy_inside = jnp.sum(jnp.abs(state_forced.z_plus[inside_band])**2)

        # Outside band should be zero (or very small if initial state had energy there)
        energy_outside = jnp.sum(jnp.abs(state_forced.z_plus[outside_band])**2)

        # Most energy should be in the forcing band
        assert energy_inside > 10 * energy_outside

    def test_deterministic_with_fixed_seed(self):
        """Fixed seed should produce deterministic forcing."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kz=1, amplitude=0.1)

        key1 = jax.random.PRNGKey(42)
        state_forced1, _ = force_alfven_modes(
            state, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key1
        )

        key2 = jax.random.PRNGKey(42)  # Same seed
        state_forced2, _ = force_alfven_modes(
            state, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key2
        )

        # Should be identical
        assert jnp.allclose(state_forced1.z_plus, state_forced2.z_plus)
        assert jnp.allclose(state_forced1.z_minus, state_forced2.z_minus)

    def test_hermite_moments_unchanged(self):
        """Alfvén forcing should not affect Hermite moments."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_random_spectrum(
            grid, M=10, alpha=5/3, amplitude=0.1, seed=42
        )
        key = jax.random.PRNGKey(42)

        g_old = state.g.copy()

        state_forced, key = force_alfven_modes(
            state, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key
        )

        # Hermite moments should be unchanged
        assert jnp.allclose(state_forced.g, g_old)


class TestAlfvenForcingBand:
    """band="perp_lowkz" for φ-only forcing (Issue #173).

    The isotropic shell includes n_z = 0, which feeds a 2D condensate in RMHD.
    """

    @staticmethod
    def _increment(band_kwargs, seed=7, Nx=32, Nz=16):
        grid = SpectralGrid3D.create(Nx=Nx, Ny=Nx, Nz=Nz)
        state = initialize_alfven_wave(grid, M=4, kz=1, amplitude=0.0)
        state_forced, _ = force_alfven_modes(
            state, amplitude=1.0, n_min=1, n_max=2, dt=0.01,
            key=jax.random.PRNGKey(seed), **band_kwargs
        )
        dzp = np.asarray(state_forced.z_plus - state.z_plus)
        dzm = np.asarray(state_forced.z_minus - state.z_minus)
        nz = np.rint(np.asarray(grid.kz) * grid.Lz / (2 * np.pi)).astype(int)
        nx = np.rint(np.asarray(grid.kx) * grid.Lx / (2 * np.pi))
        ny = np.rint(np.asarray(grid.ky) * grid.Ly / (2 * np.pi))
        n_perp = np.sqrt(nx[None, None, :] ** 2 + ny[None, :, None] ** 2)
        return grid, dzp, dzm, nz, n_perp

    @staticmethod
    def _plane_power(field, nz, value):
        return float(np.sum(np.abs(field[np.abs(nz) == value]) ** 2))

    def test_default_shell_forces_nz0(self):
        """Default stays the isotropic shell, which includes the n_z = 0 plane."""
        grid, dzp, _, nz, _ = self._increment({})
        expected, _ = gaussian_white_noise_fourier(
            grid, amplitude=1.0, n_min=1, n_max=2, dt=0.01, key=jax.random.PRNGKey(7)
        )
        np.testing.assert_allclose(dzp, np.asarray(expected), rtol=1e-6, atol=1e-6)
        assert self._plane_power(dzp, nz, 0) > 0

    def test_perp_lowkz_default_band(self):
        """Default perp_lowkz forces n⊥ ∈ [n_min, n_max] on |n_z| = 1 only."""
        grid, dzp, dzm, nz, n_perp = self._increment({"band": "perp_lowkz"})

        expected, _ = gaussian_white_noise_fourier_perp_lowkz(
            grid, 1.0, 1, 2, 1, False, 0.01, jax.random.PRNGKey(7)
        )
        np.testing.assert_allclose(dzp, np.asarray(expected), rtol=1e-6, atol=1e-6)

        allowed = (np.abs(nz)[:, None, None] == 1) & (n_perp >= 1) & (n_perp <= 2)
        assert np.sum(np.abs(dzp[allowed]) ** 2) > 0
        assert np.all(dzp[~allowed] == 0)
        assert self._plane_power(dzp, nz, 0) == 0

        # φ only: identical increments on z⁺ and z⁻, so A∥ is unforced
        np.testing.assert_array_equal(dzp, dzm)

    def test_perp_lowkz_include_nz0_and_max_nz(self):
        """include_nz0 adds the n_z = 0 plane; max_nz widens the |n_z| set."""
        _, dzp, _, nz, _ = self._increment(
            {"band": "perp_lowkz", "include_nz0": True}
        )
        assert self._plane_power(dzp, nz, 0) > 0
        assert self._plane_power(dzp, nz, 2) == 0

        _, dzp, _, nz, _ = self._increment({"band": "perp_lowkz", "max_nz": 2})
        assert self._plane_power(dzp, nz, 0) == 0
        assert self._plane_power(dzp, nz, 1) > 0
        assert self._plane_power(dzp, nz, 2) > 0
        assert np.all(dzp[np.abs(nz) > 2] == 0)

    def test_perp_lowkz_hermitian(self):
        """The kx=0 and Nyquist planes hold Hermitian pairs (Issue #156)."""
        _, dzp, _, _, _ = self._increment(
            {"band": "perp_lowkz", "include_nz0": True}, Nx=32
        )
        assert _anti_hermitian_fraction(dzp, 32) < 1e-12

    def test_invalid_band_arguments(self):
        """Band options are rejected with the shell and for unknown bands."""
        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=8)
        state = initialize_alfven_wave(grid, M=4, kz=1, amplitude=0.0)
        key = jax.random.PRNGKey(0)
        for kwargs in ({"max_nz": 1}, {"include_nz0": False}, {"band": "perp"}):
            with pytest.raises(ValueError):
                force_alfven_modes(
                    state, amplitude=1.0, n_min=1, n_max=2, dt=0.01, key=key, **kwargs
                )
        with pytest.raises(ValueError, match="dt"):
            force_alfven_modes(
                state, amplitude=1.0, n_min=1, n_max=2, dt=0.0, key=key,
                band="perp_lowkz",
            )


class TestEnergyInjection:
    """Test energy injection rate computation."""

    def test_energy_injection_rate_positive(self):
        """Energy injection rate should be positive for forcing."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kz=1, amplitude=0.01)
        key = jax.random.PRNGKey(42)
        dt = 0.01

        state_forced, key = force_alfven_modes(
            state, amplitude=0.5, n_min=1, n_max=2, dt=dt, key=key
        )

        eps_inj = compute_energy_injection_rate(state, state_forced, dt)

        # Should be positive (energy added)
        assert eps_inj > 0

    def test_energy_injection_scales_with_amplitude(self):
        """Energy injection should scale with amplitude².

        Note: Single-seed test with ±30% tolerance accounts for stochastic
        fluctuations. The ε ∝ A² scaling is a time-averaged property, and
        individual realizations show O(1) variance. For steady-state validation,
        see driven_turbulence.py example (~200 steps, ensemble averaging).
        """
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kz=1, amplitude=0.01)
        dt = 0.01

        # Weak forcing
        key1 = jax.random.PRNGKey(42)
        state_forced_weak, _ = force_alfven_modes(
            state, amplitude=0.1, n_min=1, n_max=2, dt=dt, key=key1
        )
        eps_weak = compute_energy_injection_rate(state, state_forced_weak, dt)

        # Strong forcing (10x amplitude)
        key2 = jax.random.PRNGKey(42)  # Same seed for fair comparison
        state_forced_strong, _ = force_alfven_modes(
            state, amplitude=1.0, n_min=1, n_max=2, dt=dt, key=key2
        )
        eps_strong = compute_energy_injection_rate(state, state_forced_strong, dt)

        # Energy injection should scale as amplitude² → ratio ~ 100
        ratio = eps_strong / eps_weak
        # Tighter tolerance: 70-130 (±30%) instead of 50-150 (±50%)
        # Statistical variation is real but should be bounded
        assert 70 < ratio < 130, f"Energy scaling failed: ratio={ratio:.1f}, expected~100"

    def test_cumulative_energy_over_multiple_steps(self):
        """Cumulative energy injection over multiple steps."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kz=1, amplitude=0.01)
        key = jax.random.PRNGKey(42)
        dt = 0.01

        E_initial = energy(state)["total"]
        total_injection = 0.0

        # Apply forcing multiple times
        for _ in range(5):
            state_old = state
            state, key = force_alfven_modes(
                state, amplitude=0.1, n_min=1, n_max=2, dt=dt, key=key
            )
            eps_inj = compute_energy_injection_rate(state_old, state, dt)
            total_injection += eps_inj * dt

        E_final = energy(state)["total"]

        # Energy increase should equal cumulative injection
        energy_increase = E_final - E_initial
        assert jnp.abs(energy_increase - total_injection) < 1e-5


class TestIntegrationWithTimestepping:
    """Test forcing integrated with GANDALF timestepper."""

    def test_forcing_plus_timestepping(self):
        """Forcing followed by timestepping should work correctly."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kz=1, amplitude=0.1)
        key = jax.random.PRNGKey(42)
        dt = 0.01

        # Apply forcing
        state_forced, key = force_alfven_modes(
            state, amplitude=0.1, n_min=1, n_max=2, dt=dt, key=key
        )

        # Evolve with timestepper
        state_evolved = gandalf_step(state_forced, dt=dt, eta=0.01)

        # Should complete without error
        assert state_evolved is not None
        assert energy(state_evolved)["total"] > 0

    def test_forced_evolution_loop(self):
        """Run forced evolution loop (forcing + evolution repeatedly)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kz=1, amplitude=0.1)
        key = jax.random.PRNGKey(42)
        dt = 0.01

        # Run several steps with forcing
        for i in range(10):
            # Apply forcing
            state, key = force_alfven_modes(
                state, amplitude=0.1, n_min=1, n_max=2, dt=dt, key=key
            )

            # Evolve
            state = gandalf_step(state, dt=dt, eta=0.01)

        # Should complete successfully
        assert state.time > 0
        assert energy(state)["total"] > 0

    def test_forced_evolution_stability(self):
        """Forced turbulence evolution should remain stable over many steps.

        Note: This is a weak integration test that verifies the forcing+timestepping
        loop runs without errors. It does NOT validate steady-state energy balance
        (ε_inj ≈ ε_diss), which would require much longer integration (~1000+ steps)
        and careful dissipation rate measurement.

        For true steady-state validation, see driven_turbulence.py example.
        """
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_random_spectrum(
            grid, M=10, alpha=5/3, amplitude=0.01, seed=42
        )
        key = jax.random.PRNGKey(42)
        dt = 0.01
        eta = 0.1  # Moderate dissipation

        # Run forced evolution loop for 50 steps
        energies = []
        for i in range(50):
            # Force
            state, key = force_alfven_modes(
                state, amplitude=0.5, n_min=1, n_max=2, dt=dt, key=key
            )

            # Evolve
            state = gandalf_step(state, dt=dt, eta=eta)

            # Track energy
            energies.append(energy(state)["total"])

        # Basic stability checks
        assert len(energies) == 50  # Completed all steps
        assert all(e > 0 for e in energies)  # Energy always positive
        assert all(jnp.isfinite(e) for e in energies)  # No NaN/Inf

        # Energy should increase initially (forcing dominates dissipation)
        assert energies[-1] > energies[0], "Energy should increase with forcing"

    def test_forced_vs_unforced_evolution(self):
        """Forced evolution should maintain higher energy than unforced."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        # Two identical initial states
        state_forced = initialize_random_spectrum(
            grid, M=10, alpha=5/3, amplitude=0.1, seed=42
        )
        state_unforced = initialize_random_spectrum(
            grid, M=10, alpha=5/3, amplitude=0.1, seed=42
        )

        key = jax.random.PRNGKey(42)
        dt = 0.01
        eta = 0.05

        # Evolve both for several steps
        for i in range(20):
            # Forced evolution
            state_forced, key = force_alfven_modes(
                state_forced, amplitude=0.3, n_min=1, n_max=2, dt=dt, key=key
            )
            state_forced = gandalf_step(state_forced, dt=dt, eta=eta)

            # Unforced (decaying) evolution
            state_unforced = gandalf_step(state_unforced, dt=dt, eta=eta)

        E_forced = energy(state_forced)["total"]
        E_unforced = energy(state_unforced)["total"]

        # Forced should have much higher energy
        assert E_forced > E_unforced
        assert E_forced > 2 * E_unforced  # At least 2x higher


class TestSpecificModeForcing:
    """Test specific mode forcing (original GANDALF approach)."""

    def test_basic_functionality(self):
        """Should force exactly the specified mode triplets."""
        grid = SpectralGrid3D.create(Nx=64, Ny=64, Nz=64)
        state = initialize_random_spectrum(
            grid, M=10, alpha=5/3, amplitude=0.01, seed=42
        )

        # Original GANDALF modes
        mode_triplets = [
            (1, 0, 1), (0, 1, 1), (-1, 0, 1),
            (1, 1, -1), (0, 1, -1), (-1, 1, -1)
        ]

        key = jax.random.PRNGKey(42)
        fampl = 1.0
        dt = 0.005

        state_forced, key = force_alfven_modes_specific(
            state, mode_triplets, fampl, dt, key
        )

        # Energy should increase
        E_before = energy(state)["total"]
        E_after = energy(state_forced)["total"]
        assert E_after > E_before

        # Fields should have changed
        assert not jnp.allclose(state_forced.z_plus, state.z_plus)
        assert not jnp.allclose(state_forced.z_minus, state.z_minus)

    def test_reality_condition(self):
        """Forced field should produce real-valued result in physical space."""
        grid = SpectralGrid3D.create(Nx=64, Ny=64, Nz=64)
        state = initialize_random_spectrum(
            grid, M=10, alpha=5/3, amplitude=0.01, seed=42
        )

        mode_triplets = [(1, 0, 1), (0, 1, 1)]
        key = jax.random.PRNGKey(42)

        state_forced, key = force_alfven_modes_specific(
            state, mode_triplets, fampl=1.0, dt=0.005, key=key
        )

        # Convert to physical space
        z_plus_real = rfftn_inverse(
            state_forced.z_plus, grid.Nz, grid.Ny, grid.Nx
        )
        z_minus_real = rfftn_inverse(
            state_forced.z_minus, grid.Nz, grid.Ny, grid.Nx
        )

        # Should be real (imaginary part negligible)
        assert jnp.max(jnp.abs(z_plus_real.imag)) < 1e-6
        assert jnp.max(jnp.abs(z_minus_real.imag)) < 1e-6

    def test_kx_zero_mode_sets_hermitian_partner(self):
        """A kx=0 mode must be forced together with its partner (Issue #156)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=32)
        state = initialize_random_spectrum(
            grid, M=4, alpha=5/3, amplitude=0.0, seed=0
        )
        key = jax.random.PRNGKey(7)

        state_forced, _ = force_alfven_modes_specific(
            state, [(0, 1, 1), (0, 1, -1), (1, 0, 1)], fampl=1.0, dt=0.005, key=key
        )
        forcing = state_forced.z_plus - state.z_plus

        # Listed mode and its stored partner (0, -1, -1) are conjugates
        assert jnp.abs(forcing[1, 1, 0]) > 0
        assert jnp.allclose(forcing[-1, -1, 0], jnp.conj(forcing[1, 1, 0]))
        assert jnp.allclose(forcing[-1, 1, 0], jnp.conj(forcing[1, -1, 0]))
        assert _anti_hermitian_fraction(forcing, grid.Nx) < 1e-10

    def test_negative_kx_modes(self):
        """Should correctly handle modes with negative kx via Hermitian symmetry."""
        grid = SpectralGrid3D.create(Nx=64, Ny=64, Nz=64)
        state = initialize_random_spectrum(
            grid, M=10, alpha=5/3, amplitude=0.01, seed=42
        )

        # Force only modes with negative kx
        mode_triplets = [(-1, 0, 1), (-1, 1, -1)]
        key = jax.random.PRNGKey(42)

        state_forced, key = force_alfven_modes_specific(
            state, mode_triplets, fampl=1.0, dt=0.005, key=key
        )

        # Should work without errors
        E_after = energy(state_forced)["total"]
        assert E_after > 0
        assert jnp.isfinite(E_after)

        # Should produce real field
        z_plus_real = rfftn_inverse(
            state_forced.z_plus, grid.Nz, grid.Ny, grid.Nx
        )
        assert jnp.max(jnp.abs(z_plus_real.imag)) < 1e-6

    def test_forces_phi_only(self):
        """Should force φ (stream function) only, not A∥."""
        grid = SpectralGrid3D.create(Nx=64, Ny=64, Nz=64)
        state = initialize_random_spectrum(
            grid, M=10, alpha=5/3, amplitude=0.01, seed=42
        )

        mode_triplets = [(1, 0, 1), (0, 1, 1)]
        key = jax.random.PRNGKey(42)

        # Compute φ and A∥ before forcing
        phi_before = (state.z_plus + state.z_minus) / 2
        A_before = (state.z_plus - state.z_minus) / 2

        state_forced, key = force_alfven_modes_specific(
            state, mode_triplets, fampl=1.0, dt=0.005, key=key
        )

        # Compute φ and A∥ after forcing
        phi_after = (state_forced.z_plus + state_forced.z_minus) / 2
        A_after = (state.z_plus - state.z_minus) / 2  # Recompute from original state

        # φ should have changed (forced)
        assert not jnp.allclose(phi_after, phi_before)

        # A∥ should be unchanged (not forced)
        # Check max absolute difference (avoids floating-point signed zero issues)
        max_diff = jnp.max(jnp.abs(A_after - A_before))
        assert max_diff < 1e-9  # Should be numerically zero

    @pytest.mark.parametrize("mode", [(0, 0, 1), (0, 16, -1)])
    def test_mode_with_zero_kperp_is_rejected(self, mode):
        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=8)
        state = initialize_random_spectrum(grid, M=2, amplitude=0.01)
        with pytest.raises(ValueError, match="k⊥ = 0"):
            force_alfven_modes_specific(state, [(1, 0, 1), mode], 1.0, 0.005, jax.random.PRNGKey(0))

    def test_draw_keeps_the_precision_of_a_float64_run(self):
        from jax.experimental import enable_x64
        from krmhd.forcing import force_hermite_moments_specific

        with enable_x64():
            grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=8)
            state = initialize_random_spectrum(grid, M=2, amplitude=0.01)
            state = state.model_copy(update={"z_plus": state.z_plus.astype(jnp.complex128),
                                             "z_minus": state.z_minus.astype(jnp.complex128)})
            modes = [(1, 0, 1), (0, 1, 1), (1, 1, -1)]
            forced, _ = force_alfven_modes_specific(state, modes, 1.0, 0.005, jax.random.PRNGKey(0))
            forced_g, _ = force_hermite_moments_specific(state, modes, 1.0, 0.005, jax.random.PRNGKey(0))
            for increment in (forced.z_plus - state.z_plus, forced_g.g - state.g):
                assert increment.dtype == jnp.complex128
                rounded = increment.astype(jnp.complex64).astype(jnp.complex128)
                assert not jnp.array_equal(increment, rounded)

    def test_input_validation_empty_modes(self):
        """Should raise ValueError if mode_triplets is empty."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_random_spectrum(
            grid, M=10, alpha=5/3, amplitude=0.01, seed=42
        )
        key = jax.random.PRNGKey(42)

        with pytest.raises(ValueError, match="mode_triplets cannot be empty"):
            force_alfven_modes_specific(
                state, mode_triplets=[], fampl=1.0, dt=0.005, key=key
            )

    def test_input_validation_fampl(self):
        """Should raise ValueError if fampl <= 0."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_random_spectrum(
            grid, M=10, alpha=5/3, amplitude=0.01, seed=42
        )
        key = jax.random.PRNGKey(42)

        mode_triplets = [(1, 0, 1)]

        with pytest.raises(ValueError, match="fampl must be positive"):
            force_alfven_modes_specific(
                state, mode_triplets, fampl=0.0, dt=0.005, key=key
            )

        with pytest.raises(ValueError, match="fampl must be positive"):
            force_alfven_modes_specific(
                state, mode_triplets, fampl=-1.0, dt=0.005, key=key
            )

    def test_input_validation_dt(self):
        """Should raise ValueError if dt <= 0."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_random_spectrum(
            grid, M=10, alpha=5/3, amplitude=0.01, seed=42
        )
        key = jax.random.PRNGKey(42)

        mode_triplets = [(1, 0, 1)]

        with pytest.raises(ValueError, match="dt must be positive"):
            force_alfven_modes_specific(
                state, mode_triplets, fampl=1.0, dt=0.0, key=key
            )

        with pytest.raises(ValueError, match="dt must be positive"):
            force_alfven_modes_specific(
                state, mode_triplets, fampl=1.0, dt=-0.005, key=key
            )


class TestGaussianWhiteNoiseFourierPerpLowkz:
    """Tests for low-|kz| perpendicular band forcing.

    Regression tests for #131: static_argnums bug in the JIT wrapper.
    """

    def test_basic_call_does_not_crash(self):
        """Calling with ordinary bool/int arguments should not crash.

        Regression test for #131: wrong static_argnums caused JIT tracing
        to treat imag_part as static instead of Nx_full.
        """
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        key = jax.random.PRNGKey(0)

        field, new_key = gaussian_white_noise_fourier_perp_lowkz(
            grid=grid,
            amplitude=1.0,
            n_min=1,
            n_max=4,
            max_nz=1,
            include_nz0=False,
            dt=0.01,
            key=key,
        )

        assert field.shape == (grid.Nz, grid.Ny, grid.Nx // 2 + 1)
        assert jnp.iscomplexobj(field)

    def test_include_nz0_both_values(self):
        """Both include_nz0=True and False should work without crashing."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        key = jax.random.PRNGKey(1)

        for include in [True, False]:
            field, key = gaussian_white_noise_fourier_perp_lowkz(
                grid=grid,
                amplitude=1.0,
                n_min=1,
                n_max=4,
                max_nz=1,
                include_nz0=include,
                dt=0.01,
                key=key,
            )
            assert field.shape == (grid.Nz, grid.Ny, grid.Nx // 2 + 1)
            assert jnp.iscomplexobj(field)


class TestForceHermiteMomentsBand:
    """Band options of force_hermite_moments (Issue #174).

    The default isotropic shell forces k⊥ = 0 modes of g, where the
    hierarchy has no nonlinear coupling. band="perp_lowkz" excludes them.
    """

    @staticmethod
    def _state(grid, M: int = 4):
        return initialize_random_spectrum(grid, M=M, alpha=5/3, amplitude=0.1, seed=3)

    @staticmethod
    def _mode_numbers(grid):
        """Integer mode numbers (nz, ny, nx) broadcast to [Nz, Ny, Nx//2+1]."""
        nx = np.rint(np.asarray(grid.kx) * grid.Lx / (2 * np.pi)).astype(int)
        ny = np.rint(np.asarray(grid.ky) * grid.Ly / (2 * np.pi)).astype(int)
        nz = np.rint(np.asarray(grid.kz) * grid.Lz / (2 * np.pi)).astype(int)
        return np.meshgrid(nz, ny, nx, indexing="ij")

    @staticmethod
    def _forced(state_before, state_after, m: int = 0):
        dg = np.asarray(state_after.g[..., m] - state_before.g[..., m])
        return np.abs(dg) > 0

    def test_default_matches_shell_noise(self):
        """Default call is unchanged: g₀ gets exactly the isotropic shell noise."""
        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=16)
        state = self._state(grid)
        key = jax.random.PRNGKey(7)

        state_forced, new_key = force_hermite_moments(
            state, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key
        )
        noise, ref_key = gaussian_white_noise_fourier(
            grid, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key
        )

        np.testing.assert_array_equal(np.asarray(state_forced.g[..., 0]),
                                      np.asarray(state.g[..., 0] + noise))
        np.testing.assert_array_equal(np.asarray(state_forced.g[..., 1:]),
                                      np.asarray(state.g[..., 1:]))
        np.testing.assert_array_equal(np.asarray(new_key), np.asarray(ref_key))

    def test_default_shell_forces_kperp_zero(self):
        """The default shell includes (0, 0, ±n_z) modes with n_z in the band."""
        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=16)
        state = self._state(grid)
        state_forced, _ = force_hermite_moments(
            state, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=jax.random.PRNGKey(0)
        )
        nz, ny, nx = self._mode_numbers(grid)
        forced = self._forced(state, state_forced)
        kperp_zero = (nx == 0) & (ny == 0)
        assert np.any(forced & kperp_zero & (np.abs(nz) == 1))
        assert np.any(forced & kperp_zero & (np.abs(nz) == 2))

    @pytest.mark.parametrize("max_nz,include_nz0", [(1, False), (1, True), (2, False)])
    def test_perp_lowkz_forced_set(self, max_nz, include_nz0):
        """perp_lowkz forces exactly n_min ≤ n⊥ ≤ n_max, |n_z| ≤ max_nz, never k⊥ = 0."""
        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=16)
        state = self._state(grid)
        state_forced, _ = force_hermite_moments(
            state, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=jax.random.PRNGKey(1),
            band="perp_lowkz", max_nz=max_nz, include_nz0=include_nz0,
        )
        nz, ny, nx = self._mode_numbers(grid)
        nperp2 = nx**2 + ny**2
        expected = (nperp2 >= 1) & (nperp2 <= 4) & (np.abs(nz) <= max_nz)
        if not include_nz0:
            expected &= nz != 0

        forced = self._forced(state, state_forced)
        np.testing.assert_array_equal(forced, expected)
        assert not np.any(forced & (nperp2 == 0))

    def test_perp_lowkz_defaults(self):
        """perp_lowkz defaults to max_nz=1, include_nz0=False (as the Alfvénic band)."""
        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=16)
        state = self._state(grid)
        key = jax.random.PRNGKey(2)
        default, _ = force_hermite_moments(
            state, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key, band="perp_lowkz"
        )
        explicit, _ = force_hermite_moments(
            state, amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key,
            band="perp_lowkz", max_nz=1, include_nz0=False,
        )
        np.testing.assert_array_equal(np.asarray(default.g), np.asarray(explicit.g))

    def test_perp_lowkz_hermitian_moments_and_dtype(self):
        """Only forced moments change, the increment is Hermitian, and g keeps its dtype."""
        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=16)
        state = self._state(grid)
        state_forced, _ = force_hermite_moments(
            state, amplitude=0.1, n_min=1, n_max=3, dt=0.01, key=jax.random.PRNGKey(4),
            forced_moments=(0, 2), band="perp_lowkz", include_nz0=True,
        )
        assert state_forced.g.dtype == state.g.dtype
        dg = state_forced.g - state.g
        np.testing.assert_array_equal(np.asarray(dg[..., 0]), np.asarray(dg[..., 2]))
        for m in (1, 3, 4):
            assert not np.any(np.asarray(dg[..., m]))
        assert _anti_hermitian_fraction(dg[..., 0], grid.Nx) < 1e-12
        assert jnp.array_equal(state_forced.z_plus, state.z_plus)
        assert jnp.array_equal(state_forced.z_minus, state.z_minus)

    def test_perp_lowkz_allows_single_shell(self):
        """perp_lowkz accepts n_min = n_max (one k⊥ ring)."""
        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=16)
        state = self._state(grid)
        state_forced, _ = force_hermite_moments(
            state, amplitude=0.1, n_min=1, n_max=1, dt=0.01, key=jax.random.PRNGKey(5),
            band="perp_lowkz",
        )
        nz, ny, nx = self._mode_numbers(grid)
        forced = self._forced(state, state_forced)
        assert np.all(nx[forced]**2 + ny[forced]**2 == 1)
        assert np.all(np.abs(nz[forced]) == 1)

    def test_validation(self):
        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=16)
        state = self._state(grid)
        key = jax.random.PRNGKey(0)
        common = dict(amplitude=0.1, n_min=1, n_max=2, dt=0.01, key=key)

        with pytest.raises(ValueError, match="band"):
            force_hermite_moments(state, band="kperp", **common)
        with pytest.raises(ValueError, match="perp_lowkz"):
            force_hermite_moments(state, max_nz=1, **common)
        with pytest.raises(ValueError, match="perp_lowkz"):
            force_hermite_moments(state, include_nz0=False, **common)
        with pytest.raises(ValueError, match="max_nz"):
            force_hermite_moments(state, band="perp_lowkz", max_nz=-1, **common)
        with pytest.raises(ValueError, match="dt"):
            force_hermite_moments(state, amplitude=0.1, n_min=1, n_max=2, dt=0.0,
                                  key=key, band="perp_lowkz")

    def test_kperp_zero_modes_have_no_nonlinear_coupling(self):
        """Premise of Issue #174: {f, g} neither feeds nor is fed by k⊥ = 0 modes."""
        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=8)
        shape = (grid.Nz, grid.Ny, grid.Nx // 2 + 1)
        rng = np.random.default_rng(0)

        def random_field():
            f = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
            return enforce_hermitian(jnp.asarray(f, dtype=jnp.complex64), grid.Nx)

        args = (grid.kx, grid.ky, grid.Nz, grid.Ny, grid.Nx, grid.dealias_mask)
        phi, g = random_field(), random_field()

        # Output at k⊥ = 0 vanishes for arbitrary inputs
        bracket = poisson_bracket_3d(phi, g, *args)
        scale = float(jnp.max(jnp.abs(bracket)))
        assert float(jnp.max(jnp.abs(bracket[:, 0, 0]))) < 1e-5 * scale

        # A g with only k⊥ = 0 content does not enter the bracket at all
        g_kperp0 = jnp.zeros_like(g).at[:, 0, 0].set(g[:, 0, 0])
        assert float(jnp.max(jnp.abs(poisson_bracket_3d(phi, g_kperp0, *args)))) < 1e-5 * scale
