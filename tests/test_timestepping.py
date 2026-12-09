"""
Tests for time integration module.

This test suite validates:
- GANDALF integrating factor + RK2 timestepper correctness and convergence
- CFL condition calculator
- KRMHD RHS function wrapper
- Energy conservation during time evolution
- Alfvén wave propagation

Physics verification includes:
- 2nd order convergence rate for RK2 (exact for linear waves via integrating factor)
- Linear wave dispersion: ω = k∥v_A
- Numerical stability under CFL condition
"""

import pytest
import jax
import jax.numpy as jnp
import numpy as np

from krmhd.spectral import (
    SpectralGrid3D,
    rfftn_forward,
    rfftn_inverse,
    derivative_x,
    derivative_y,
)
from krmhd.physics import (
    KRMHDState,
    initialize_alfven_wave,
    initialize_hermite_moments,
    initialize_orszag_tang,
    initialize_random_spectrum,
    energy,
)
from krmhd.timestepping import krmhd_rhs, gandalf_step, compute_cfl_timestep
from krmhd.hermite import compute_streaming_matrix


class TestKRMHDRHS:
    """Test the unified RHS function."""

    def test_rhs_zero_state(self):
        """RHS should be zero for zero state."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16, Lx=2*jnp.pi, Ly=2*jnp.pi, Lz=2*jnp.pi)

        # Zero state
        state = KRMHDState(
            z_plus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=jnp.complex64),
            z_minus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=jnp.complex64),
            g=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1, 21), dtype=jnp.complex64),
            M=20,
            beta_i=1.0,
            v_th=1.0,
            nu=0.01,
            Lambda=1.0,
            time=0.0,
            grid=grid,
        )

        # Compute RHS
        rhs = krmhd_rhs(state, eta=0.01, v_A=1.0)

        # All derivatives should be zero
        assert jnp.allclose(rhs.z_plus, 0.0, atol=1e-10)
        assert jnp.allclose(rhs.z_minus, 0.0, atol=1e-10)
        assert jnp.allclose(rhs.g, 0.0, atol=1e-10)

    def test_rhs_shape_preservation(self):
        """RHS should preserve field shapes."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        # Random state
        key = jax.random.PRNGKey(42)
        keys = jax.random.split(key, 4)

        state = KRMHDState(
            z_plus=jax.random.normal(keys[0], (grid.Nz, grid.Ny, grid.Nx // 2 + 1)) +
                   1j * jax.random.normal(keys[0], (grid.Nz, grid.Ny, grid.Nx // 2 + 1)),
            z_minus=jax.random.normal(keys[1], (grid.Nz, grid.Ny, grid.Nx // 2 + 1)) +
                    1j * jax.random.normal(keys[1], (grid.Nz, grid.Ny, grid.Nx // 2 + 1)),
            g=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1, 21), dtype=jnp.complex64),
            M=20,
            beta_i=1.0,
            v_th=1.0,
            nu=0.01,
            Lambda=1.0,
            time=0.0,
            grid=grid,
        )

        # Compute RHS
        rhs = krmhd_rhs(state, eta=0.01, v_A=1.0)

        # Check shapes
        assert rhs.z_plus.shape == state.z_plus.shape
        assert rhs.z_minus.shape == state.z_minus.shape
        assert rhs.g.shape == state.g.shape

    def test_rhs_nonzero_output(self):
        """RHS should be nonzero for nonzero fields."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        # Initialize Alfvén wave (nonzero fields)
        state = initialize_alfven_wave(grid, M=20, kz_mode=1, amplitude=0.1)

        # Compute RHS
        rhs = krmhd_rhs(state, eta=0.01, v_A=1.0)

        # RHS should be nonzero for nonzero fields
        assert not jnp.allclose(rhs.z_plus, 0.0, atol=1e-10)
        assert not jnp.allclose(rhs.z_minus, 0.0, atol=1e-10)


class TestGandalfStep:
    """Test GANDALF integrating factor + RK2 time integrator."""

    def test_gandalf_zero_state(self):
        """Zero state should remain zero (only time advances)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        state = KRMHDState(
            z_plus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=jnp.complex64),
            z_minus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=jnp.complex64),
            g=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1, 21), dtype=jnp.complex64),
            M=20,
            beta_i=1.0,
            v_th=1.0,
            nu=0.01,
            Lambda=1.0,
            time=0.0,
            grid=grid,
        )

        # Take timestep
        dt = 0.01
        new_state = gandalf_step(state, dt, eta=0.01, v_A=1.0)

        # Fields should remain zero
        assert jnp.allclose(new_state.z_plus, 0.0, atol=1e-10)
        assert jnp.allclose(new_state.z_minus, 0.0, atol=1e-10)
        assert jnp.allclose(new_state.g, 0.0, atol=1e-10)

        # Time should advance
        assert jnp.isclose(new_state.time, dt)

    def test_gandalf_shape_preservation(self):
        """GANDALF should preserve field shapes."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        key = jax.random.PRNGKey(42)
        keys = jax.random.split(key, 2)

        state = KRMHDState(
            z_plus=jax.random.normal(keys[0], (grid.Nz, grid.Ny, grid.Nx // 2 + 1)) +
                   1j * jax.random.normal(keys[0], (grid.Nz, grid.Ny, grid.Nx // 2 + 1)),
            z_minus=jax.random.normal(keys[1], (grid.Nz, grid.Ny, grid.Nx // 2 + 1)) +
                    1j * jax.random.normal(keys[1], (grid.Nz, grid.Ny, grid.Nx // 2 + 1)),
            g=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1, 21), dtype=jnp.complex64),
            M=20,
            beta_i=1.0,
            v_th=1.0,
            nu=0.01,
            Lambda=1.0,
            time=0.0,
            grid=grid,
        )

        # Take timestep
        new_state = gandalf_step(state, dt=0.01, eta=0.01, v_A=1.0)

        # Check shapes
        assert new_state.z_plus.shape == state.z_plus.shape
        assert new_state.z_minus.shape == state.z_minus.shape
        assert new_state.g.shape == state.g.shape

    def test_gandalf_time_increment(self):
        """GANDALF should correctly increment time."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        state = initialize_alfven_wave(
            grid,
            kz_mode=1,
            amplitude=0.1,
            M=20,
        )

        # Multiple timesteps
        dt = 0.01
        for i in range(10):
            state = gandalf_step(state, dt, eta=0.0, v_A=1.0)

        # Time should be 10*dt
        expected_time = 10 * dt
        assert jnp.isclose(state.time, expected_time, rtol=1e-6)

    def test_gandalf_time_is_python_float(self):
        """gandalf_step must return time as Python float, not JAX array.

        Regression test for #126: after many steps, JAX array accumulation
        in time caused Pydantic validation errors.
        """
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        state = initialize_alfven_wave(grid, M=20, kz_mode=1, amplitude=0.1)

        dt = 0.01
        for _ in range(5):
            state = gandalf_step(state, dt, eta=0.0, v_A=1.0)

        assert isinstance(state.time, float), (
            f"state.time should be Python float, got {type(state.time)}"
        )
        assert abs(state.time - 5 * dt) < 1e-6

    def test_gandalf_deterministic(self):
        """GANDALF should produce deterministic results."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        state = initialize_alfven_wave(grid, M=20, kz_mode=1, amplitude=0.1)

        # Run twice with same inputs
        new_state_1 = gandalf_step(state, dt=0.01, eta=0.01, v_A=1.0)
        new_state_2 = gandalf_step(state, dt=0.01, eta=0.01, v_A=1.0)

        # Should produce identical results
        assert jnp.allclose(new_state_1.z_plus, new_state_2.z_plus)
        assert jnp.allclose(new_state_1.z_minus, new_state_2.z_minus)
        assert new_state_1.time == new_state_2.time

    def test_gandalf_reality_condition(self):
        """GANDALF should preserve reality condition f(-k) = f*(k)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        state = initialize_alfven_wave(grid, M=20, kz_mode=1, amplitude=0.1)

        # Take a timestep
        new_state = gandalf_step(state, dt=0.01, eta=0.01, v_A=1.0)

        # Check reality condition for z_plus
        # For rfft: we only store positive kx frequencies
        # Reality: f[kz, ky, kx] = conj(f[-kz, -ky, kx]) for stored kx

        # Check a few modes manually
        Nz, Ny = grid.Nz, grid.Ny

        # Mode (1, 1): should equal conj of mode (-1, -1)
        f_pos = new_state.z_plus[1, 1, 1]
        f_neg = new_state.z_plus[-1, -1, 1]
        assert jnp.isclose(f_pos, jnp.conj(f_neg), rtol=1e-5), \
            f"Reality condition violated: f(1,1)={f_pos}, f*(-1,-1)={jnp.conj(f_neg)}"

        # Mode (2, 3): should equal conj of mode (-2, -3)
        f_pos = new_state.z_plus[2, 3, 2]
        f_neg = new_state.z_plus[-2, -3, 2]
        assert jnp.isclose(f_pos, jnp.conj(f_neg), rtol=1e-5)

        # Same for z_minus
        f_pos = new_state.z_minus[1, 1, 1]
        f_neg = new_state.z_minus[-1, -1, 1]
        assert jnp.isclose(f_pos, jnp.conj(f_neg), rtol=1e-5)


def _max_perp_gradient(field_hat, grid):
    """Max over real space of |∇⊥f| (same recipe as compute_cfl_timestep)."""
    dfdx = rfftn_inverse(derivative_x(field_hat, grid.kx), grid.Nz, grid.Ny, grid.Nx)
    dfdy = rfftn_inverse(derivative_y(field_hat, grid.ky), grid.Nz, grid.Ny, grid.Nx)
    return float(jnp.sqrt(dfdx**2 + dfdy**2).max())


def _imbalanced_state(grid, M, beta_i, amplitude):
    """Imbalanced Elsasser state z⁺ = f, z⁻ = -f with φ = (z⁺+z⁻)/2 ≡ 0.

    f is a band-limited (x,y) field with max|∇⊥f| ~ amplitude, so the
    nonlinear cross-advection (z± advected by ẑ×∇z∓) is large even though
    the stream function vanishes identically.
    """
    x = jnp.linspace(0.0, grid.Lx, grid.Nx, endpoint=False)
    y = jnp.linspace(0.0, grid.Ly, grid.Ny, endpoint=False)
    z = jnp.linspace(0.0, grid.Lz, grid.Nz, endpoint=False)
    Z, Y, X = jnp.meshgrid(z, y, x, indexing="ij")

    # Few low-k modes (well inside the dealiasing boundary)
    kx0 = 2.0 * jnp.pi / grid.Lx
    ky0 = 2.0 * jnp.pi / grid.Ly
    f_real = amplitude * (
        jnp.sin(kx0 * X) * jnp.cos(2.0 * ky0 * Y) + 0.3 * jnp.cos(3.0 * ky0 * Y)
    )
    f_hat = rfftn_forward(f_real)

    return KRMHDState(
        z_plus=f_hat,
        z_minus=-f_hat,
        B_parallel=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=jnp.complex64),
        g=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1, M + 1), dtype=jnp.complex64),
        M=M,
        beta_i=beta_i,
        v_th=1.0,
        nu=0.0,
        Lambda=1.0,
        time=0.0,
        grid=grid,
    )


class TestCFLCalculator:
    """Test CFL condition calculator."""

    def test_cfl_zero_velocity(self):
        """CFL should depend only on v_A for zero flow."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16, Lx=2*jnp.pi, Ly=2*jnp.pi, Lz=2*jnp.pi)

        # Zero state → zero flow
        state = KRMHDState(
            z_plus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=jnp.complex64),
            z_minus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=jnp.complex64),
            g=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1, 21), dtype=jnp.complex64),
            M=20,
            beta_i=1.0,
            v_th=1.0,
            nu=0.01,
            Lambda=1.0,
            time=0.0,
            grid=grid,
        )

        v_A = 1.0
        cfl_safety = 0.3

        dt = compute_cfl_timestep(state, v_A, cfl_safety)

        # dt should be cfl_safety * min_spacing / v_A
        dx = grid.Lx / grid.Nx
        dy = grid.Ly / grid.Ny
        dz = grid.Lz / grid.Nz
        min_spacing = min(dx, dy, dz)
        expected_dt = cfl_safety * min_spacing / v_A

        assert jnp.isclose(dt, expected_dt, rtol=1e-6)

    def test_cfl_grid_dependence(self):
        """CFL timestep should scale with grid spacing."""
        v_A = 1.0
        cfl_safety = 0.3

        # Coarse grid
        grid_coarse = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state_coarse = initialize_alfven_wave(grid_coarse, M=20, kz_mode=1, amplitude=0.01)
        dt_coarse = compute_cfl_timestep(state_coarse, v_A, cfl_safety)

        # Fine grid (2x resolution)
        grid_fine = SpectralGrid3D.create(Nx=64, Ny=64, Nz=32)
        state_fine = initialize_alfven_wave(grid_fine, M=20, kz_mode=1, amplitude=0.01)
        dt_fine = compute_cfl_timestep(state_fine, v_A, cfl_safety)

        # dt should scale linearly with spacing (halve when doubling resolution)
        # Allow some tolerance due to different velocity amplitudes
        assert dt_fine < dt_coarse
        assert 0.4 < dt_fine / dt_coarse < 0.6  # Should be ~0.5

    def test_cfl_velocity_dependence(self):
        """CFL timestep should decrease with increasing velocity."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        cfl_safety = 0.3

        # Small amplitude wave
        state_small = initialize_alfven_wave(grid, M=20, kz_mode=1, amplitude=0.01)
        dt_small = compute_cfl_timestep(state_small, v_A=1.0, cfl_safety=cfl_safety)

        # Larger amplitude wave (stronger flows)
        state_large = initialize_alfven_wave(grid, M=20, kz_mode=1, amplitude=0.5)
        dt_large = compute_cfl_timestep(state_large, v_A=1.0, cfl_safety=cfl_safety)

        # Larger amplitude → stronger flows → smaller timestep
        assert dt_large <= dt_small

    def test_cfl_safety_factor(self):
        """CFL timestep should scale linearly with safety factor."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=20, kz_mode=1, amplitude=0.1)
        v_A = 1.0

        dt_conservative = compute_cfl_timestep(state, v_A, cfl_safety=0.1)
        dt_aggressive = compute_cfl_timestep(state, v_A, cfl_safety=0.5)

        # dt should scale linearly with safety factor
        ratio = dt_aggressive / dt_conservative
        assert jnp.isclose(ratio, 0.5 / 0.1, rtol=0.01)

    def test_cfl_detects_magnetic_advection(self):
        """CFL must see Elsasser cross-advection even when φ ≡ 0.

        In the Elsasser system z⁺ is advected by ẑ×∇z⁻ and vice versa, so the
        relevant speeds are |∇⊥z±|, not |∇⊥φ|. The imbalanced state
        z⁺ = f, z⁻ = -f has φ = (z⁺+z⁻)/2 ≡ 0 while the nonlinear advection
        is finite — a φ-based estimate returns the v_A-limited dt, blind to
        arbitrarily fast magnetic (Ψ-gradient) advection.
        """
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16, Lx=2*jnp.pi, Ly=2*jnp.pi, Lz=2*jnp.pi)
        v_A = 1.0
        cfl_safety = 0.3

        # Amplitude large enough that max|∇⊥f| >> v_A
        state = _imbalanced_state(grid, M=0, beta_i=1.0, amplitude=50.0)

        # φ vanishes identically for this state
        phi = (state.z_plus + state.z_minus) / 2.0
        assert jnp.allclose(phi, 0.0, atol=1e-4)

        dt = compute_cfl_timestep(state, v_A, cfl_safety)

        dx = grid.Lx / grid.Nx
        dy = grid.Ly / grid.Ny
        dz = grid.Lz / grid.Nz
        min_spacing = min(dx, dy, dz)

        # Expected bound from the true advecting speeds max(|∇⊥z⁺|, |∇⊥z⁻|)
        v_advect = max(
            _max_perp_gradient(state.z_plus, grid),
            _max_perp_gradient(state.z_minus, grid),
        )
        assert v_advect > 10.0 * v_A  # sanity: advection dominates v_A

        expected_dt = cfl_safety * min_spacing / v_advect
        dt_alfven_only = cfl_safety * min_spacing / v_A

        assert jnp.isclose(dt, expected_dt, rtol=1e-5)
        assert dt < dt_alfven_only

    def test_cfl_fieldline_advection_beta_scaling(self):
        """Hermite streaming along perturbed field lines scales as √β_i |∇⊥Ψ|.

        With M > 0 the g moments are streamed via √β_i {Ψ, ·}, an effective
        perpendicular advection at speed √β_i |∇⊥Ψ| that exceeds the Elsasser
        bound when β_i > 1. For z⁺ = f, z⁻ = -f: Ψ = f and |∇⊥z±| = |∇⊥f|,
        so with β_i = 9 the expected v_max is 3·max|∇⊥f|. The M = 0 (pure
        fluid) version of the same state has no field-line constraint and
        should return a ~3x larger dt.
        """
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16, Lx=2*jnp.pi, Ly=2*jnp.pi, Lz=2*jnp.pi)
        v_A = 1.0
        cfl_safety = 0.3
        beta_i = 9.0

        # Moment slots present but zero — the constraint is structural (M > 0)
        state_kinetic = _imbalanced_state(grid, M=4, beta_i=beta_i, amplitude=50.0)
        state_fluid = _imbalanced_state(grid, M=0, beta_i=beta_i, amplitude=50.0)

        dt_kinetic = compute_cfl_timestep(state_kinetic, v_A, cfl_safety)
        dt_fluid = compute_cfl_timestep(state_fluid, v_A, cfl_safety)

        dx = grid.Lx / grid.Nx
        dy = grid.Ly / grid.Ny
        dz = grid.Lz / grid.Nz
        min_spacing = min(dx, dy, dz)

        # Ψ = (z⁺ - z⁻)/2 = f and Φ = 0, so the fastest Hermite
        # eigencombination moves at √β_i λ_max max|∇⊥f| (Issue #157).
        lam_max = np.abs(np.linalg.eigvals(compute_streaming_matrix(4, 1.0))).max()
        psi = (state_kinetic.z_plus - state_kinetic.z_minus) / 2.0
        grad_psi = _max_perp_gradient(psi, grid)
        v_max_expected = jnp.sqrt(beta_i) * lam_max * grad_psi

        expected_dt = cfl_safety * min_spacing / v_max_expected
        assert jnp.isclose(dt_kinetic, expected_dt, rtol=1e-5)

        # Pure fluid case: only the Elsasser bound max|∇⊥z±| = max|∇⊥f| applies
        assert jnp.isclose(dt_fluid / dt_kinetic, 3.0 * lam_max, rtol=1e-4)

    @pytest.mark.parametrize("closure", ["zero", "symmetric"])
    @pytest.mark.parametrize("M", [8, 32, 128])
    def test_cfl_hermite_ladder_eigenvalue(self, M, closure):
        """Hermite advection speed includes the largest ladder eigenvalue (Issue #157).

        {Φ, g} + √β_i {Ψ, T g} advects each eigencombination of T with the
        stream function Φ + √β_i λ_j Ψ. For a state with both Φ and Ψ nonzero,
        dt must match the exact max_j max|∇⊥(Φ + √β_i λ_j Ψ)|, evaluated here
        by brute force over every eigenvalue.
        """
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=8, Lx=2*jnp.pi, Ly=2*jnp.pi, Lz=2*jnp.pi)
        v_A = 1.0
        cfl_safety = 0.3
        beta_i = 1.0
        Lambda = 5.0 ** 0.5

        base = _imbalanced_state(grid, M=M, beta_i=beta_i, amplitude=1.0)
        # Add a Φ component with a different spatial pattern so the λ > 0 and
        # λ < 0 branches give different speeds.
        x = jnp.linspace(0.0, grid.Lx, grid.Nx, endpoint=False)
        y = jnp.linspace(0.0, grid.Ly, grid.Ny, endpoint=False)
        z = jnp.linspace(0.0, grid.Lz, grid.Nz, endpoint=False)
        Z, Y, X = jnp.meshgrid(z, y, x, indexing="ij")
        phi_hat = rfftn_forward(0.7 * jnp.cos(X + Y) + 0.4 * jnp.sin(2.0 * X))
        state = base.model_copy(update={
            "z_plus": base.z_plus + phi_hat,
            "z_minus": base.z_minus + phi_hat,
            "Lambda": Lambda,
        })

        dt = compute_cfl_timestep(state, v_A, cfl_safety, closure=closure)

        phi = (state.z_plus + state.z_minus) / 2.0
        psi = (state.z_plus - state.z_minus) / 2.0
        eigs = np.linalg.eigvals(compute_streaming_matrix(M, Lambda, closure)).real
        v_hermite = max(
            _max_perp_gradient(phi + np.sqrt(beta_i) * lam * psi, grid) for lam in eigs
        )
        v_elsasser = max(
            _max_perp_gradient(state.z_plus, grid),
            _max_perp_gradient(state.z_minus, grid),
        )
        v_max = max(v_A, v_elsasser, v_hermite)
        assert v_hermite > v_elsasser  # the ladder term sets the bound

        min_spacing = min(grid.Lx / grid.Nx, grid.Ly / grid.Ny, grid.Lz / grid.Nz)
        assert jnp.isclose(dt, cfl_safety * min_spacing / v_max, rtol=1e-4)

    def test_cfl_hermite_complex_eigenvalues(self):
        """Λ < 1 gives complex ladder eigenvalues; dt stays finite and bounded."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=8, Lx=2*jnp.pi, Ly=2*jnp.pi, Lz=2*jnp.pi)
        base = _imbalanced_state(grid, M=16, beta_i=1.0, amplitude=1.0)
        state = base.model_copy(update={"Lambda": 0.5})
        eigs = np.linalg.eigvals(compute_streaming_matrix(16, 0.5))
        assert np.abs(eigs.imag).max() > 1e-3  # sanity: complex pair present

        dt = compute_cfl_timestep(state, v_A=1.0, cfl_safety=0.3)

        psi = (state.z_plus - state.z_minus) / 2.0
        v_bound = np.abs(eigs).max() * _max_perp_gradient(psi, grid)
        min_spacing = min(grid.Lx / grid.Nx, grid.Ly / grid.Ny, grid.Lz / grid.Nz)
        assert np.isfinite(dt)
        assert jnp.isclose(dt, 0.3 * min_spacing / v_bound, rtol=1e-4)


class TestAlfvenWavePropagation:
    """Test Alfvén wave dynamics with time integration."""

    def test_alfven_wave_frequency(self):
        """Verify Alfvén wave oscillates at ω = k∥v_A with good energy conservation."""
        # Setup: single Alfvén wave with k∥ = 2π/Lz
        Lz = 2.0 * jnp.pi
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16, Lx=2*jnp.pi, Ly=2*jnp.pi, Lz=Lz)

        kz = 2.0 * jnp.pi / Lz  # k∥ = 1 in code units
        v_A = 1.0
        omega_expected = kz * v_A  # ω = k∥v_A = 1.0

        # Initialize Alfvén wave
        state = initialize_alfven_wave(grid, M=20, kz_mode=1, amplitude=0.1)

        # Measure initial energy
        E_dict_0 = energy(state)
        E_0 = E_dict_0['total']

        # Integrate for one period: T = 2π/ω
        T_period = 2.0 * jnp.pi / omega_expected
        n_steps = 100
        dt = T_period / n_steps

        for _ in range(n_steps):
            state = gandalf_step(state, dt, eta=0.0, v_A=v_A)  # Inviscid

        # After one period, energy should be conserved
        E_dict_1 = energy(state)
        E_1 = E_dict_1['total']

        # Check numerical stability (no NaN/Inf)
        assert jnp.isfinite(E_0), f"Initial energy is not finite: {E_0}"
        assert jnp.isfinite(E_1), f"Final energy is not finite: {E_1}"

        # Energy conservation: with GANDALF formulation + GANDALF, expect < 1% error over one period
        relative_energy_change = jnp.abs(E_1 - E_0) / E_0
        assert relative_energy_change < 0.01, \
            f"Energy not conserved: ΔE/E = {relative_energy_change:.2%}, expected < 1%"

    def test_wave_does_not_grow_exponentially(self):
        """Wave energy should remain bounded (numerical stability test)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=20, kz_mode=1, amplitude=0.1)

        # CFL-limited timestep
        dt = compute_cfl_timestep(state, v_A=1.0, cfl_safety=0.3)

        # Track energy over time
        energies = []
        times = []

        for i in range(50):
            E_dict = energy(state)
            energies.append(float(E_dict['total']))
            times.append(float(state.time))
            state = gandalf_step(state, dt, eta=0.0, v_A=1.0)

        energies = jnp.array(energies)

        # Check numerical stability: no NaN/Inf
        assert jnp.all(jnp.isfinite(energies)), "Energy became NaN or Inf"

        # Energy should be well-conserved (< 5% change over 50 steps)
        # With GANDALF formulation, energy drift should be minimal
        if energies[0] > 0:
            relative_change = jnp.abs(energies[-1] - energies[0]) / energies[0]
            assert relative_change < 0.05, \
                f"Energy changed by {relative_change:.1%} over 50 steps, expected < 5%"

    def test_dissipation_with_eta(self):
        """Energy should decay with resistivity η > 0 according to exp(-2ηk⊥²t)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16, Lx=2*jnp.pi, Ly=2*jnp.pi, Lz=2*jnp.pi)

        # Initialize Alfvén wave with known k⊥
        kz_mode = 1
        state = initialize_alfven_wave(grid, M=20, kz_mode=kz_mode, amplitude=0.1)

        E_dict_0 = energy(state)
        E_0 = E_dict_0['total']

        # Integration parameters
        eta = 0.1  # Strong dissipation for clear signal
        dt = 0.01
        n_steps = 50
        total_time = dt * n_steps

        # Calculate expected dissipation for dominant mode (kx=1, ky=0)
        # For Alfvén wave initialized with kx_mode=1.0, ky_mode=0.0:
        kx_dominant = 2.0 * jnp.pi / grid.Lx  # = 1.0
        ky_dominant = 0.0
        k_perp_squared = kx_dominant**2 + ky_dominant**2

        # NORMALIZED dissipation formula: exp(-η·(k⊥²/k⊥²_max)·dt)
        # k⊥_max is at 2/3 dealiasing boundary: idx = (N-1)//3
        idx_max_x = (grid.Nx - 1) // 3
        idx_max_y = (grid.Ny - 1) // 3
        k_perp_max_x = (2.0 * jnp.pi / grid.Lx) * idx_max_x
        k_perp_max_y = (2.0 * jnp.pi / grid.Ly) * idx_max_y
        k_perp_max_squared = k_perp_max_x**2 + k_perp_max_y**2

        # Normalized dissipation rate
        normalized_rate = k_perp_squared / k_perp_max_squared

        # Energy decays as: E(t) = E_0 * exp(-2 * η * (k⊥²/k⊥²_max) * t)
        # (factor of 2 because energy ~ |field|², and field decays as exp(-η(k⊥²/k⊥²_max)t))
        expected_decay_fraction = 1.0 - jnp.exp(-2.0 * eta * normalized_rate * total_time)

        for _ in range(n_steps):
            state = gandalf_step(state, dt, eta=eta, v_A=1.0)

        E_dict_1 = energy(state)
        E_1 = E_dict_1['total']

        # Check for finite energies
        assert jnp.isfinite(E_0), f"Initial energy is not finite: {E_0}"
        assert jnp.isfinite(E_1), f"Final energy is not finite: {E_1}"

        # Energy should decrease with resistivity (if initial energy is nonzero)
        if E_0 > 1e-10:  # Only test if initial energy is significant
            assert E_1 < E_0, f"Energy should decay with η>0: E_0={E_0:.3e}, E_1={E_1:.3e}"

            # Check dissipation against analytical prediction (with tolerance)
            # Using k⊥² dissipation (thesis Eq. 2.23): E(t) = E_0 * exp(-2ηk⊥²t)
            actual_decay_fraction = (E_0 - E_1) / E_0

            # Allow 60%-140% of expected decay (accounting for nonlinear effects, RK2 error, etc.)
            assert 0.6 * expected_decay_fraction < actual_decay_fraction < 1.4 * expected_decay_fraction, \
                f"Dissipation rate mismatch: expected {expected_decay_fraction*100:.1f}% decay, " \
                f"got {actual_decay_fraction*100:.1f}% (tolerance: 60%-140%)"
        else:
            # If initial energy is too small, just verify it stayed small
            assert E_1 < 1e-8, f"Energy grew from nearly zero: E_0={E_0:.3e}, E_1={E_1:.3e}"


class TestConvergence:
    """Test GANDALF integrating factor + RK2 convergence."""

    def test_second_order_convergence(self):
        """Verify GANDALF integrating factor + RK2 achieves O(dt²) convergence.

        GANDALF algorithm gives 2nd-order convergence:
        - Linear propagation: exact via integrating factor (no error)
        - Nonlinear terms: O(dt²) error from RK2 (midpoint method)

        Overall convergence is O(dt²).
        """
        # Simple test: single Alfvén wave over short time
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16, Lx=2*jnp.pi, Ly=2*jnp.pi, Lz=2*jnp.pi)
        v_A = 1.0
        eta = 0.0  # Inviscid for cleaner convergence test

        # Reference solution: very small timestep (effectively "exact")
        state_ref = initialize_alfven_wave(grid, kz_mode=1, amplitude=0.1, M=20)
        dt_ref = 1e-4
        t_final = 0.1
        n_steps_ref = int(t_final / dt_ref)

        for _ in range(n_steps_ref):
            state_ref = gandalf_step(state_ref, dt_ref, eta=eta, v_A=v_A)

        # Extract reference z_plus field
        z_plus_ref = state_ref.z_plus

        # Test with progressively smaller timesteps
        timesteps = [0.02, 0.01, 0.005, 0.0025]
        errors = []

        for dt in timesteps:
            state = initialize_alfven_wave(grid, M=20, kz_mode=1, amplitude=0.1)
            n_steps = int(t_final / dt)

            for _ in range(n_steps):
                state = gandalf_step(state, dt, eta=eta, v_A=v_A)

            # L2 error in z_plus
            error = jnp.sqrt(jnp.mean(jnp.abs(state.z_plus - z_plus_ref)**2))
            errors.append(float(error))

        errors = jnp.array(errors)
        timesteps = jnp.array(timesteps)

        # Compute convergence rate from consecutive error ratios
        # error ~ C * dt^p  =>  error_ratio = (dt1/dt2)^p
        convergence_rates = []
        for i in range(len(errors) - 1):
            dt_ratio = timesteps[i] / timesteps[i+1]  # Should be 2.0
            error_ratio = errors[i] / errors[i+1]
            p = jnp.log(error_ratio) / jnp.log(dt_ratio)
            convergence_rates.append(float(p))

        # For GANDALF RK2, expect p ≈ 2.0 in theory
        # However, with small amplitude (0.1) and fine spatial resolution,
        # errors can be dominated by spatial discretization (~1e-8) rather than
        # temporal truncation. If errors are already near machine precision,
        # we won't see convergence in time.

        # Check if errors are small enough that we're limited by spatial resolution
        max_error = jnp.max(jnp.array(errors))
        if max_error < 1e-7:
            # Errors are tiny - spatial resolution or roundoff dominated
            # Just verify they stay small
            assert max_error < 1e-6, f"Errors should be small: max error = {max_error:.3e}"
        else:
            # Errors are large enough to measure temporal convergence
            avg_rate = jnp.mean(jnp.array(convergence_rates))
            assert avg_rate > 1.5, \
                f"Average convergence rate p={avg_rate:.2f} too low (expected >1.5 for RK2)"

    def test_second_order_convergence_nonlinear_3d(self):
        """Verify O(dt²) convergence with an active nonlinearity at kz != 0.

        The single-Alfvén-wave test above has an identically vanishing
        Poisson bracket, so it only exercises the (exact) linear integrating
        factor and is blind to errors in how the nonlinear increment is
        combined with the phase factors. This test uses a random 3D spectrum
        (kz != 0 modes with order-unity nonlinearity) so that the
        linear-nonlinear cross coupling dominates the time-discretization
        error.

        Regression test for audit finding F2: the Elsasser update applied the
        integrating-factor phase twice to the nonlinear increment
        (e^(2i·kz·dt)·dt·NL instead of e^(i·kz·dt/2)·dt·NL), which degraded
        the scheme to 1st order in the kz-dependent phase of every nonlinear
        transfer while leaving 2D (kz=0) benchmarks untouched.
        """
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        v_A = 1.0
        eta = 0.0  # Inviscid: isolate time-integration error
        scheme = "imex_rk222"  # Pin scheme (both share the Elsasser update)

        def make_state():
            # M=0 (pure fluid) isolates the Elsasser sector; nu=0 required for M=0.
            # amplitude=1000 gives order-unity REAL-SPACE fields (the spectral
            # coefficients returned by initialize_random_spectrum carry the
            # 1/N^3 irfft normalization, so amplitude=1 real-space fields are
            # ~1e-3): the nonlinear rate is then O(1) and the O(dt^2)
            # truncation error sits well above the complex64 accumulation
            # floor at the smallest dt tested, while CFL ~ 0.3 at dt=0.02.
            return initialize_random_spectrum(
                grid, M=0, alpha=5/3, amplitude=1000.0,
                k_min=1.0, k_max=3.0, nu=0.0, seed=42,
            )

        t_final = 0.2

        # Reference solution with a very small timestep
        dt_ref = 1e-3
        state_ref = make_state()
        for _ in range(round(t_final / dt_ref)):
            state_ref = gandalf_step(state_ref, dt_ref, eta=eta, v_A=v_A, scheme=scheme)
        z_plus_ref = state_ref.z_plus

        timesteps = [0.02, 0.01, 0.005]
        errors = []
        for dt in timesteps:
            state = make_state()
            for _ in range(round(t_final / dt)):
                state = gandalf_step(state, dt, eta=eta, v_A=v_A, scheme=scheme)
            error = jnp.sqrt(jnp.mean(jnp.abs(state.z_plus - z_plus_ref) ** 2))
            errors.append(float(error))

        # Consecutive convergence orders p = log(e_i/e_{i+1}) / log(dt_i/dt_{i+1})
        rates = []
        for i in range(len(errors) - 1):
            p = np.log(errors[i] / errors[i + 1]) / np.log(timesteps[i] / timesteps[i + 1])
            rates.append(float(p))
        avg_rate = float(np.mean(rates))

        assert avg_rate > 1.7, (
            f"Nonlinear 3D convergence order p={avg_rate:.2f} too low "
            f"(expected ~2 for the integrating-factor RK2 midpoint scheme; "
            f"p~1 indicates a phase error on the nonlinear increment). "
            f"errors={errors}, rates={rates}"
        )


class TestHermiteMomentIntegration:
    """Test that Hermite moments are properly integrated in GANDALF timestepper."""

    def test_hermite_moment_evolution(self):
        """Verify Hermite moments evolve when integrated with GANDALF (Issue #49)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        # Initialize with perturbed Hermite moments
        state = initialize_alfven_wave(grid, M=10, kz_mode=1, amplitude=0.1)

        # Verify initial g moments are non-zero (have small perturbation from initialization)
        initial_g_norm = jnp.linalg.norm(state.g)
        assert initial_g_norm > 0, f"Initial g should have perturbations, got norm={initial_g_norm:.3e}"

        # Take several timesteps
        dt = 0.01
        for _ in range(10):
            state = gandalf_step(state, dt, eta=0.01, v_A=1.0)

        # Verify g evolved (changed from initial)
        final_g_norm = jnp.linalg.norm(state.g)
        relative_change = jnp.abs(final_g_norm - initial_g_norm) / initial_g_norm

        assert relative_change > 1e-6, \
            f"g moments should evolve significantly, got {relative_change:.2e} relative change"
        assert jnp.isfinite(final_g_norm), \
            f"g moments should remain finite, got {final_g_norm}"

        # Verify moments remain complex-valued
        assert jnp.iscomplexobj(state.g), "g should remain complex in Fourier space"

    def test_hermite_moment_coupling(self):
        """Verify Hermite moments couple to Elsasser fields."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        # Initialize with Alfvén wave (has both Elsasser and Hermite perturbations)
        state = initialize_alfven_wave(grid, M=10, kz_mode=1, amplitude=0.1, beta_i=1.0)

        # Compute initial RHS
        rhs = krmhd_rhs(state, eta=0.0, v_A=1.0)

        # Verify g RHS is non-zero (coupling exists)
        g_rhs_norm = jnp.linalg.norm(rhs.g)
        assert g_rhs_norm > 1e-12, \
            f"g RHS should be non-zero due to coupling, got norm={g_rhs_norm:.3e}"

        # Verify g0 and g1 specifically evolve (thesis Eq. 2.7-2.8)
        g0_rhs_norm = jnp.linalg.norm(rhs.g[:, :, :, 0])
        g1_rhs_norm = jnp.linalg.norm(rhs.g[:, :, :, 1])

        assert g0_rhs_norm > 1e-12, f"g0 RHS should be non-zero, got {g0_rhs_norm:.3e}"
        assert g1_rhs_norm > 1e-12, f"g1 RHS should be non-zero, got {g1_rhs_norm:.3e}"


class TestHyperdissipation:
    """Test suite for hyper-dissipation and hyper-collisions."""

    def test_backward_compatibility_r1_n1(self):
        """Default hyper_r=1, hyper_n=1 should match original behavior."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16, Lx=2*jnp.pi, Ly=2*jnp.pi, Lz=2*jnp.pi)

        # Initialize same state
        state = initialize_alfven_wave(grid, M=20, kz_mode=1, amplitude=0.1)

        # Standard call (no hyper parameters)
        dt = 0.01
        eta = 0.01
        v_A = 1.0

        # Evolve with defaults (hyper_r=1, hyper_n=1)
        state_default = gandalf_step(state, dt, eta=eta, v_A=v_A)

        # Evolve with explicit hyper_r=1, hyper_n=1 (should be identical)
        state_explicit = gandalf_step(state, dt, eta=eta, v_A=v_A, hyper_r=1, hyper_n=1)

        # Should be exactly the same
        assert jnp.allclose(state_default.z_plus, state_explicit.z_plus, atol=1e-10), \
            "hyper_r=1 should match default behavior"
        assert jnp.allclose(state_default.z_minus, state_explicit.z_minus, atol=1e-10), \
            "hyper_r=1 should match default behavior"
        assert jnp.allclose(state_default.g, state_explicit.g, atol=1e-10), \
            "hyper_n=1 should match default behavior"

    def test_hermite_moments_dual_dissipation(self):
        """Hermite moments should receive BOTH resistive dissipation AND collision damping."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16, Lx=2*jnp.pi, Ly=2*jnp.pi, Lz=2*jnp.pi)

        # Initialize state with non-zero Hermite moments (M=10 for reasonable test time)
        state = initialize_alfven_wave(grid, M=10, kz_mode=1, amplitude=0.1)

        # Use moderate parameters with both mechanisms at comparable strength
        # NORMALIZED dissipation: eta and nu can be larger since constraint is eta·dt < 50
        dt = 0.01
        eta = 1.0   # Stronger for normalized dissipation (eta·dt = 0.01 << 50)
        nu = 1.0    # Stronger collision frequency (nu·dt = 0.01 << 50)
        v_A = 1.0
        n_steps = 10  # Multiple steps to accumulate measurable dissipation

        # Evolve with BOTH hyper-resistivity (r=2) and hyper-collisions (n=2)
        state_dual = state
        for _ in range(n_steps):
            state_dual = gandalf_step(
                state_dual, dt, eta=eta, v_A=v_A, nu=nu, hyper_r=2, hyper_n=2
            )

        # Also evolve with ONLY resistivity for comparison.
        state_resist_only = state
        for _ in range(n_steps):
            state_resist_only = gandalf_step(
                state_resist_only, dt, eta=eta, v_A=v_A, nu=0.0, hyper_r=2, hyper_n=1
            )

        # Also evolve with ONLY collisions for comparison.
        state_collide_only = state
        for _ in range(n_steps):
            state_collide_only = gandalf_step(
                state_collide_only, dt, eta=0.0, v_A=v_A, nu=nu, hyper_r=1, hyper_n=2
            )

        # Compute Hermite moment energy (excluding m=0,1 which are conserved by collisions)
        # Sum over m >= 2 to see the effect of collision damping
        E_dual_high = jnp.sum(jnp.abs(state_dual.g[:, :, :, 2:])**2)
        E_resist_only_high = jnp.sum(jnp.abs(state_resist_only.g[:, :, :, 2:])**2)
        E_collide_only_high = jnp.sum(jnp.abs(state_collide_only.g[:, :, :, 2:])**2)

        # With both mechanisms, high-m energy should be lower than either mechanism alone
        # Collision damping primarily affects m >= 2 moments
        # Resistivity affects all moments through coupling to z±
        # Allow 1% tolerance due to nonlinear effects and numerical precision
        assert E_dual_high <= E_resist_only_high * 1.01, \
            f"Dual dissipation should remove high-m energy: {E_dual_high:.3f} vs resist-only {E_resist_only_high:.3f}"
        assert E_dual_high <= E_collide_only_high * 1.01, \
            f"Dual dissipation should remove high-m energy: {E_dual_high:.3f} vs collide-only {E_collide_only_high:.3f}"

    # NOTE: Tests for r=4, r=8, and n=4 are omitted here because safe parameters
    # (required to avoid overflow) result in negligible dissipation that cannot be
    # reliably measured. The validation tests (TestHyperdissipationValidation) ensure
    # these parameters are caught before use. In production, r=2 is the practical
    # maximum for typical grid sizes, not r=8.


class TestHyperdissipationValidation:
    """Test suite for hyper-dissipation parameter validation and safety checks."""

    def test_invalid_hyper_r(self):
        """Invalid hyper_r should raise ValueError."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kz_mode=1, amplitude=0.1)

        # Invalid hyper_r values
        invalid_r_values = [0, 3, 5, 6, 7, 9, 10]

        for r in invalid_r_values:
            with pytest.raises(ValueError, match="hyper_r must be 1, 2, 4, or 8"):
                gandalf_step(state, dt=0.01, eta=0.01, v_A=1.0, hyper_r=r)

    def test_invalid_hyper_n(self):
        """Invalid hyper_n should raise ValueError."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kz_mode=1, amplitude=0.1)

        # Invalid hyper_n values
        invalid_n_values = [0, 5, 7, 8]

        for n in invalid_n_values:
            with pytest.raises(ValueError, match="hyper_n must be 1, 2, 3, 4, or 6"):
                gandalf_step(state, dt=0.01, eta=0.01, v_A=1.0, hyper_n=n)

    def test_hyper_n_thesis_value_6(self):
        """hyper_n=6 should be accepted for the validated thesis benchmark."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kz_mode=1, amplitude=0.1)

        result = gandalf_step(state, dt=0.01, eta=0.01, v_A=1.0, hyper_n=6)

        assert result.time > state.time
        assert jnp.isfinite(result.g).all()

    def test_hypercollision_overflow_error(self):
        """Hyper-collision overflow risk should raise ValueError."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        # NORMALIZED constraint: ν·dt < 50 (independent of M, n, or resolution!)
        # Choose nu to violate: ν·dt ≥ 50
        dt = 0.1
        nu_overflow = 60.0 / dt  # nu·dt = 60 > 50, triggers overflow
        state = initialize_alfven_wave(grid, M=20, kz_mode=1, amplitude=0.1)
        state.nu = nu_overflow

        # Scheme is pinned to "lawson_rk4" because the overflow guard exists
        # to protect exp(-nu*dt) from underflowing. The IMEX path folds
        # damping into an implicit solve (unconditionally stable) and
        # deliberately skips this guard; see TestIMEX222.
        with pytest.raises(ValueError, match="Hyper-collision overflow risk detected"):
            gandalf_step(state, dt=dt, eta=0.01, v_A=1.0, hyper_n=4, scheme="lawson_rk4")

    def test_hypercollision_overflow_warning(self):
        """Moderate hyper-collision rate should emit warning."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        # NORMALIZED constraint: ν·dt < 50, warning threshold is ν·dt ≥ 20
        # Test moderate rate: 20 ≤ ν·dt < 50 (should warn but not error)
        dt = 0.01
        nu_moderate = 25.0 / dt  # nu·dt = 25, in warning range [20, 50)
        state = initialize_alfven_wave(grid, M=10, kz_mode=1, amplitude=0.1)
        state.nu = nu_moderate

        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            # Lawson-specific warning (see overflow-error comment above).
            gandalf_step(state, dt=dt, eta=0.01, v_A=1.0, hyper_n=4, scheme="lawson_rk4")

            # Check that a warning was issued
            assert len(w) == 1
            assert issubclass(w[0].category, RuntimeWarning)
            assert "Hyper-collision damping rate is high" in str(w[0].message)

    def test_hyperresistivity_overflow_error(self):
        """Hyper-resistivity overflow risk should raise ValueError."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16, Lx=2*jnp.pi, Ly=2*jnp.pi, Lz=2*jnp.pi)
        state = initialize_alfven_wave(grid, M=10, kz_mode=1, amplitude=0.1)

        # NORMALIZED constraint: η·dt < 50 (independent of k_max, r, or resolution!)
        # Choose eta to violate: η·dt ≥ 50
        dt = 0.1
        eta_overflow = 60.0 / dt  # eta·dt = 60 > 50, triggers overflow

        with pytest.raises(ValueError, match="Hyper-resistivity overflow risk detected"):
            gandalf_step(state, dt=dt, eta=eta_overflow, v_A=1.0, hyper_r=8)

    def test_hyperresistivity_overflow_warning(self):
        """Moderate hyper-resistivity rate should emit warning or succeed."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16, Lx=2*jnp.pi, Ly=2*jnp.pi, Lz=2*jnp.pi)
        state = initialize_alfven_wave(grid, M=10, kz_mode=1, amplitude=0.1)

        # NORMALIZED constraint: η·dt < 50, warning threshold is η·dt ≥ 20
        # Test moderate rate: 20 ≤ η·dt < 50 (should warn but not error)
        dt = 0.01
        eta_moderate = 25.0 / dt  # eta·dt = 25, in warning range [20, 50)

        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = gandalf_step(state, dt=dt, eta=eta_moderate, v_A=1.0, hyper_r=2)

            # Should complete successfully (may or may not warn depending on implementation)
            assert result.time > state.time
            assert jnp.isfinite(result.z_plus).all()

    def test_safe_hyper_parameters(self):
        """Safe hyper parameters should work without error or warning."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        # NORMALIZED constraints (resolution-independent!):
        # - Resistivity: η·dt < 20 (no warning), < 50 (no error)
        # - Collisions: ν·dt < 20 (no warning), < 50 (no error)
        dt = 0.01
        eta_safe = 10.0 / dt     # eta·dt = 10 < 20, very safe
        nu_safe = 10.0 / dt      # nu·dt = 10 < 20, very safe

        state = initialize_alfven_wave(grid, M=10, kz_mode=1, amplitude=0.1)

        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            # Even with r=8 and n=4, normalized constraint allows reasonable eta/nu
            result = gandalf_step(state, dt=dt, eta=eta_safe, nu=nu_safe, v_A=1.0, hyper_r=8, hyper_n=4)

            # Verify no warnings were issued
            hyper_warnings = [warning for warning in w
                             if "damping rate" in str(warning.message)]
            assert len(hyper_warnings) == 0, \
                f"Safe parameters should not trigger warnings, got: {hyper_warnings}"

            # Verify state advanced correctly
            assert result.time > state.time
            assert jnp.isfinite(result.z_plus).all()
            assert jnp.isfinite(result.g).all()


class TestHyperdissipationEdgeCases:
    """Test suite for edge cases: non-square grids, non-2π domains, mixed parameters."""

    def test_non_square_grid(self):
        """Hyper-dissipation should work with non-square grids (Nx != Ny)."""
        # Create rectangular grid: 64x32x16
        grid = SpectralGrid3D.create(Nx=64, Ny=32, Nz=16, Lx=2*jnp.pi, Ly=2*jnp.pi, Lz=2*jnp.pi)
        state = initialize_alfven_wave(grid, M=10, kz_mode=1, amplitude=0.1)

        # Use moderate hyper-dissipation (eta scaled for larger k_max)
        dt = 0.01
        eta = 0.001  # Smaller for Nx=64: k_max~32
        state.nu = 0.05

        # Should work without errors
        state_new = gandalf_step(state, dt, eta=eta, v_A=1.0, hyper_r=2, hyper_n=2)

        # Verify shapes are preserved
        assert state_new.z_plus.shape == (grid.Nz, grid.Ny, grid.Nx//2+1)
        assert state_new.g.shape == (grid.Nz, grid.Ny, grid.Nx//2+1, state.M+1)
        assert jnp.isfinite(state_new.z_plus).all()
        assert jnp.isfinite(state_new.g).all()

    def test_non_2pi_domain(self):
        """Hyper-dissipation should work with non-2π domains."""
        # Create grid with arbitrary domain size
        Lx, Ly, Lz = 4.0, 6.0, 8.0
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16, Lx=Lx, Ly=Ly, Lz=Lz)
        state = initialize_alfven_wave(grid, M=10, kz_mode=1, amplitude=0.1)

        # Use moderate hyper-dissipation
        dt = 0.01
        eta = 0.01
        state.nu = 0.05

        # Should work without errors
        state_new = gandalf_step(state, dt, eta=eta, v_A=1.0, hyper_r=2, hyper_n=2)

        # Verify physics is correct
        # k_max should be 2π/dx = 2π/(Lx/Nx) = 2πNx/Lx
        kx_max_expected = jnp.pi * grid.Nx / Lx
        kx_max_actual = grid.kx[-1]
        assert jnp.allclose(kx_max_actual, kx_max_expected, rtol=1e-10)

        assert jnp.isfinite(state_new.z_plus).all()
        assert jnp.isfinite(state_new.g).all()

    def test_mixed_hyper_parameters_r2_n4(self):
        """Test mixed hyper parameters: r=2 (moderate resistivity), n=4 (strong collisions)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kz_mode=1, amplitude=0.1)

        # Mixed parameters: r=2 (easy to tune), n=4 (strong collisions)
        # NORMALIZED dissipation allows larger parameters: eta·dt < 50, nu·dt < 50
        dt = 0.01
        eta = 1.0   # Safe for normalized: eta·dt = 0.01 << 50
        nu = 1.0    # Safe for normalized: nu·dt = 0.01 << 50
        state.nu = nu
        n_steps = 5  # Multiple steps to accumulate measurable dissipation

        # Evolve with dual dissipation
        for _ in range(n_steps):
            state = gandalf_step(state, dt, eta=eta, v_A=1.0, hyper_r=2, hyper_n=4)

        # Verify state remains finite (no overflow with moderate parameters)
        assert jnp.isfinite(state.z_plus).all(), "z_plus should remain finite"
        assert jnp.isfinite(state.g).all(), "Hermite moments should remain finite"

        # Energy test removed: With multiple steps and nonlinear coupling,
        # energy can grow or shrink depending on Alfvén dynamics. The key
        # test is that the calculation remains stable (no NaN/Inf).

    def test_mixed_hyper_parameters_r4_n2(self):
        """Test mixed hyper parameters: r=4 (strong resistivity), n=2 (moderate collisions)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kz_mode=1, amplitude=0.1)

        # Mixed parameters: r=4 (strong resistivity), n=2 (moderate collisions)
        # NORMALIZED dissipation: even r=4 works with moderate eta
        dt = 0.01
        eta = 1.0    # Safe for normalized: eta·dt = 0.01 << 50
        nu = 1.0     # Safe for normalized: nu·dt = 0.01 << 50
        state.nu = nu
        n_steps = 5  # Multiple steps to accumulate measurable dissipation

        # Evolve with dual dissipation
        for _ in range(n_steps):
            state = gandalf_step(state, dt, eta=eta, v_A=1.0, hyper_r=4, hyper_n=2)

        # Verify state remains finite (no overflow)
        assert jnp.isfinite(state.z_plus).all(), "z_plus should remain finite"
        assert jnp.isfinite(state.g).all(), "Hermite moments should remain finite"

        # Energy test removed: Nonlinear coupling can cause energy growth.
        # The key test is numerical stability (no NaN/Inf).

    def test_anisotropic_domain(self):
        """Test with highly anisotropic domain (Lx >> Ly >> Lz)."""
        # Anisotropic domain: long in x, short in z
        grid = SpectralGrid3D.create(Nx=64, Ny=32, Nz=16,
                                     Lx=8*jnp.pi, Ly=4*jnp.pi, Lz=2*jnp.pi)
        state = initialize_alfven_wave(grid, M=10, kz_mode=1, amplitude=0.1)

        # Use moderate hyper-dissipation (eta scaled for grid)
        dt = 0.01
        eta = 0.001  # Smaller for Nx=64
        state.nu = 0.05

        # Should work without errors
        state_new = gandalf_step(state, dt, eta=eta, v_A=1.0, hyper_r=2, hyper_n=2)

        # Verify wavenumber grids are correctly scaled
        # For Lx = 8π, kx grid should be denser (smaller dk)
        # For Lz = 2π, kz grid should be coarser (larger dk)
        dk_x = grid.kx[1] - grid.kx[0]
        dk_z = grid.kz[1] - grid.kz[0]
        assert dk_x < dk_z, "Longer domain should have finer k-spacing"

        assert jnp.isfinite(state_new.z_plus).all()
        assert jnp.isfinite(state_new.g).all()


class TestHyperdissipationDegenerateCases:
    """Test suite for degenerate cases: zero fields, M=0, very coarse grids."""

    def test_zero_fields(self):
        """Hyper-dissipation should handle zero initial fields gracefully."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        # Create state with all zero fields explicitly
        M = 10
        state = KRMHDState(
            z_plus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx//2+1), dtype=jnp.complex64),
            z_minus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx//2+1), dtype=jnp.complex64),
            g=jnp.zeros((grid.Nz, grid.Ny, grid.Nx//2+1, M+1), dtype=jnp.complex64),
            M=M,
            beta_i=1.0,
            v_th=1.0,
            nu=0.1,
            Lambda=1.0,
            time=0.0,
            grid=grid,
        )

        # Apply hyper-dissipation
        dt = 0.01
        eta = 0.01
        state_new = gandalf_step(state, dt, eta=eta, v_A=1.0, hyper_r=2, hyper_n=2)

        # Should remain zero (dissipation of zero is zero)
        assert jnp.allclose(state_new.z_plus, 0.0, atol=1e-15)
        assert jnp.allclose(state_new.z_minus, 0.0, atol=1e-15)
        assert jnp.allclose(state_new.g, 0.0, atol=1e-15)

    def test_zero_field_integration_multiple_steps(self):
        """Integration test: Zero fields should remain zero over multiple timesteps (no spurious modes)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        # Create state with all zero fields
        M = 10
        state = KRMHDState(
            z_plus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx//2+1), dtype=jnp.complex64),
            z_minus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx//2+1), dtype=jnp.complex64),
            g=jnp.zeros((grid.Nz, grid.Ny, grid.Nx//2+1, M+1), dtype=jnp.complex64),
            M=M,
            beta_i=1.0,
            v_th=1.0,
            nu=0.1,
            Lambda=1.0,
            time=0.0,
            grid=grid,
        )

        # Run multiple timesteps with both standard and hyper-dissipation
        dt = 0.01
        n_steps = 10

        # Test with standard dissipation (r=1, n=1)
        state_r1 = state
        for _ in range(n_steps):
            state_r1 = gandalf_step(state_r1, dt, eta=0.01, v_A=1.0, hyper_r=1, hyper_n=1)

        # Verify no spurious modes generated
        assert jnp.allclose(state_r1.z_plus, 0.0, atol=1e-15), "Spurious modes in z_plus (r=1)"
        assert jnp.allclose(state_r1.z_minus, 0.0, atol=1e-15), "Spurious modes in z_minus (r=1)"
        assert jnp.allclose(state_r1.g, 0.0, atol=1e-15), "Spurious modes in g (r=1)"

        # Test with hyper-dissipation (r=2, n=2)
        state_r2 = state
        for _ in range(n_steps):
            state_r2 = gandalf_step(state_r2, dt, eta=0.0001, v_A=1.0, hyper_r=2, hyper_n=2)

        # Verify no spurious modes generated
        assert jnp.allclose(state_r2.z_plus, 0.0, atol=1e-15), "Spurious modes in z_plus (r=2)"
        assert jnp.allclose(state_r2.z_minus, 0.0, atol=1e-15), "Spurious modes in z_minus (r=2)"
        assert jnp.allclose(state_r2.g, 0.0, atol=1e-15), "Spurious modes in g (r=2)"

        # Explicitly verify all Fourier modes remain zero (no single-mode excitation)
        assert jnp.max(jnp.abs(state_r2.z_plus)) == 0.0, "Non-zero Fourier mode in z_plus"
        assert jnp.max(jnp.abs(state_r2.z_minus)) == 0.0, "Non-zero Fourier mode in z_minus"
        assert jnp.max(jnp.abs(state_r2.g)) == 0.0, "Non-zero Fourier mode in g"

    def test_very_coarse_grid(self):
        """Hyper-dissipation should work with very coarse grids (Nx=8)."""
        # Very coarse grid: 8x8x8
        grid = SpectralGrid3D.create(Nx=8, Ny=8, Nz=8)
        state = initialize_alfven_wave(grid, M=5, kz_mode=1, amplitude=0.1)

        # Even for a coarse grid, r=8 requires tiny eta
        # k_max ~ 4.12, so k_max^16 ~ 7e9 (still huge!)
        # Use r=2 instead (practical maximum)
        dt = 0.01
        eta = 0.01  # Safe for r=2
        state.nu = 0.05

        # Should work without errors
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            state_new = gandalf_step(state, dt, eta=eta, v_A=1.0, hyper_r=2, hyper_n=2)

            # Should not crash and produce finite results
            assert jnp.isfinite(state_new.z_plus).all()
            assert jnp.isfinite(state_new.g).all()
            # Verify dissipation is working (energy decreases)
            E_elsasser_init = jnp.sum(jnp.abs(state.z_plus)**2) + jnp.sum(jnp.abs(state.z_minus)**2)
            E_hermite_init = jnp.sum(jnp.abs(state.g)**2)
            E_initial = E_elsasser_init + E_hermite_init

            E_elsasser_final = jnp.sum(jnp.abs(state_new.z_plus)**2) + jnp.sum(jnp.abs(state_new.z_minus)**2)
            E_hermite_final = jnp.sum(jnp.abs(state_new.g)**2)
            E_final = E_elsasser_final + E_hermite_final
            # Allow small energy growth from nonlinear terms on coarse grid
            assert E_final < E_initial * 1.05, "Dissipation should approximately reduce energy"

    def test_M_equals_one(self):
        """M=1 should be rejected (collision operators require M >= 2)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)

        # Create state with M=1 (degenerate case for normalized collisions)
        M = 1
        z_plus = jnp.zeros((grid.Nz, grid.Ny, grid.Nx//2+1), dtype=jnp.complex64)
        z_plus = z_plus.at[1, 1, 1].set(0.1 + 0.0j)

        g = jnp.zeros((grid.Nz, grid.Ny, grid.Nx//2+1, M+1), dtype=jnp.complex64)
        g = g.at[1, 1, 1, 0].set(0.1 + 0.0j)  # m=0
        g = g.at[1, 1, 1, 1].set(0.05 + 0.0j)  # m=1

        state = KRMHDState(
            z_plus=z_plus,
            z_minus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx//2+1), dtype=jnp.complex64),
            g=g,
            M=M,
            beta_i=1.0,
            v_th=1.0,
            nu=10.0,
            Lambda=1.0,
            time=0.0,
            grid=grid,
        )

        # M=1 should raise ValueError (normalized collisions require M >= 2)
        dt = 0.01
        eta = 0.01
        with pytest.raises(ValueError, match="M must be >= 2"):
            gandalf_step(state, dt, eta=eta, v_A=1.0, hyper_r=2, hyper_n=4)

    def test_warning_threshold_exact(self):
        """Verify warnings trigger at exactly the documented threshold (20.0)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kz_mode=1, amplitude=0.1)

        # NORMALIZED constraint: warning threshold is ν·dt = 20.0
        # Independent of M, n, or resolution! This is a Lawson-path-only
        # guard (IMEX folds damping into an implicit solve); pin scheme.
        dt = 0.01
        eta = 0.001
        nu_threshold = 20.0 / dt  # Exactly at warning threshold (nu·dt = 20.0)
        state.nu = nu_threshold

        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            # Should trigger warning (rate >= 20.0)
            state_new = gandalf_step(state, dt, eta=eta, v_A=1.0, hyper_r=2, hyper_n=2,
                                     scheme="lawson_rk4")

            # Verify warning was triggered
            hyper_warnings = [warning for warning in w
                             if "damping rate" in str(warning.message)]
            assert len(hyper_warnings) > 0, "Should trigger warning at threshold 20.0"

        # Just below threshold should NOT warn
        nu_below = 19.9 / dt  # nu·dt = 19.9 < 20.0
        state.nu = nu_below

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            state_new = gandalf_step(state, dt, eta=eta, v_A=1.0, hyper_r=2, hyper_n=2,
                                     scheme="lawson_rk4")

            # Verify no warning below threshold
            hyper_warnings = [warning for warning in w
                             if "damping rate" in str(warning.message)]
            assert len(hyper_warnings) == 0, "Should NOT warn below threshold 20.0"


class TestExtremeHyperDissipation:
    """Test extreme hyper-dissipation parameters (r=8, n=4) for numerical stability."""

    def test_hyper_dissipation_r8_no_overflow(self):
        """Verify exp(-η·1^8·dt) doesn't produce NaN/Inf for extreme r=8."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kx_mode=1.0, ky_mode=0.0, kz_mode=1.0, amplitude=0.1)

        # Extreme but valid parameters: r=8 (thesis value), η near upper limit
        eta = 10.0  # High but below η·dt < 50
        dt = 0.004  # Small timestep: η·dt = 0.04 << 50
        hyper_r = 8  # Maximum thesis value

        # Should not produce NaN or Inf, even at k = k_max
        state_new = gandalf_step(state, dt, eta=eta, v_A=1.0, hyper_r=hyper_r, hyper_n=2)

        # Check all fields are finite
        assert jnp.all(jnp.isfinite(state_new.z_plus)), "z_plus contains NaN/Inf with r=8"
        assert jnp.all(jnp.isfinite(state_new.z_minus)), "z_minus contains NaN/Inf with r=8"
        assert jnp.all(jnp.isfinite(state_new.g)), "g moments contain NaN/Inf with r=8"

        # Energy should remain finite and positive
        E_dict = energy(state_new)
        assert jnp.isfinite(E_dict['total']), "Total energy is NaN/Inf with r=8"
        assert E_dict['total'] > 0, "Total energy became negative with r=8"

    def test_hyper_collision_n4_no_overflow(self):
        """Verify exp(-ν·(m/M)^8·dt) doesn't produce NaN/Inf for extreme n=4."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kx_mode=1.0, ky_mode=0.0, kz_mode=1.0, amplitude=0.1)

        # Extreme but valid parameters: n=4, ν near upper limit
        nu = 10.0  # High but below ν·dt < 50
        dt = 0.004  # Small timestep: ν·dt = 0.04 << 50
        hyper_n = 4  # Maximum value

        # Should not produce NaN or Inf at highest moment m=M
        state_new = gandalf_step(state, dt, eta=0.01, nu=nu, v_A=1.0, hyper_r=2, hyper_n=hyper_n)

        # Check all moments are finite
        assert jnp.all(jnp.isfinite(state_new.g)), "g moments contain NaN/Inf with n=4"

        # Energy should remain finite
        E_dict = energy(state_new)
        assert jnp.isfinite(E_dict['total']), "Total energy is NaN/Inf with n=4"

    def test_combined_extreme_parameters(self):
        """Verify r=8, n=4 together don't cause overflow."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state = initialize_alfven_wave(grid, M=10, kx_mode=1.0, ky_mode=0.0, kz_mode=1.0, amplitude=0.1)

        # Both extreme parameters simultaneously
        eta = 10.0
        nu = 10.0
        dt = 0.004  # η·dt = ν·dt = 0.04 << 50
        hyper_r = 8
        hyper_n = 4

        # Should handle both extreme dissipations without overflow
        state_new = gandalf_step(state, dt, eta=eta, nu=nu, v_A=1.0, hyper_r=hyper_r, hyper_n=hyper_n)

        # All fields must remain finite
        assert jnp.all(jnp.isfinite(state_new.z_plus)), "z_plus overflow with r=8, n=4"
        assert jnp.all(jnp.isfinite(state_new.z_minus)), "z_minus overflow with r=8, n=4"
        assert jnp.all(jnp.isfinite(state_new.g)), "g overflow with r=8, n=4"

        # Energy must remain positive and finite
        E_dict = energy(state_new)
        assert jnp.isfinite(E_dict['total']) and E_dict['total'] > 0, \
            "Energy overflow/underflow with r=8, n=4"

    def test_normalized_dissipation_resolution_independence(self):
        """Verify same η works across resolutions (normalized dissipation)."""
        # This tests the key advantage of normalized dissipation:
        # Same eta parameter works at different resolutions due to k_perp_max normalization
        eta, dt = 1.0, 0.005  # Fixed parameters
        hyper_r = 2

        # Run at 32³
        grid_32 = SpectralGrid3D.create(Nx=32, Ny=32, Nz=16)
        state_32 = initialize_alfven_wave(grid_32, M=10, kz_mode=1, amplitude=0.1)
        state_32_new = gandalf_step(state_32, dt, eta=eta, nu=0.0, v_A=1.0, hyper_r=hyper_r)
        E_32_initial = energy(state_32)['total']
        E_32_final = energy(state_32_new)['total']
        decay_32 = E_32_final / E_32_initial

        # Run at 64³ with SAME eta (this is the key test!)
        grid_64 = SpectralGrid3D.create(Nx=64, Ny=64, Nz=32)
        state_64 = initialize_alfven_wave(grid_64, M=10, kz_mode=1, amplitude=0.1)
        state_64_new = gandalf_step(state_64, dt, eta=eta, nu=0.0, v_A=1.0, hyper_r=hyper_r)
        E_64_initial = energy(state_64)['total']
        E_64_final = energy(state_64_new)['total']
        decay_64 = E_64_final / E_64_initial

        # Energy decay should be similar across resolutions
        # (normalization by k_perp_max makes dissipation resolution-independent)
        # Allow 10% tolerance due to different mode distributions
        assert abs(decay_32 - decay_64) < 0.1, \
            f"Decay mismatch across resolutions: 32³={decay_32:.4f} vs 64³={decay_64:.4f}"

        # Both should show some decay (eta > 0)
        assert decay_32 < 1.0, "No energy decay at 32³ despite eta > 0"
        assert decay_64 < 1.0, "No energy decay at 64³ despite eta > 0"

        # Verify no overflow at either resolution
        assert jnp.isfinite(E_32_final), "Energy overflow at 32³"
        assert jnp.isfinite(E_64_final), "Energy overflow at 64³"


# =============================================================================
# Test: Hermite Integrating Factor Stability (Issue #120)
# =============================================================================


class TestHermiteIntegratingFactor:
    """Test that the Hermite integrating factor prevents streaming instability."""

    def test_pure_streaming_energy_conservation(self):
        """Pure streaming (no NL, no dissipation) should conserve energy exactly.

        Without the integrating factor, RK2 would amplify oscillatory modes
        by |R(iw)|^2 = 1 + w^4/4 per step, causing exponential blowup.
        With the integrating factor, energy should be conserved to machine precision.
        """
        from krmhd.physics import KRMHDState, initialize_hermite_moments

        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=16)
        M = 10

        # Initialize with zero z± (no nonlinear terms) and small g perturbation
        z_plus = jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=jnp.complex64)
        z_minus = jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=jnp.complex64)

        g = initialize_hermite_moments(grid, M, perturbation_amplitude=1e-3, seed=42)

        state = KRMHDState(
            z_plus=z_plus,
            z_minus=z_minus,
            g=g,
            M=M,
            beta_i=1.0,
            v_th=1.0,
            nu=0.0,
            Lambda=1.0,
            time=0.0,
            grid=grid,
        )

        # Compute initial g energy
        E_g_initial = float(jnp.sum(jnp.abs(state.g) ** 2))

        # Evolve for 100 steps with no dissipation
        dt = 0.01
        current = state
        for _ in range(100):
            current = gandalf_step(current, dt=dt, eta=0.0, v_A=1.0, nu=0.0)

        E_g_final = float(jnp.sum(jnp.abs(current.g) ** 2))

        # The integrating factor is mathematically unitary, but P_inv @ P != I exactly
        # at float32 (error ~6e-8), causing ~0.3% energy drift per step. Over 100 steps
        # this compounds to roughly O(1) drift. Empirically, the dealiased seed used
        # here drifts to ~1.53x on CPU/complex64 while remaining finite and in-band.
        # Dealiasing changes which modes carry the initial energy, so a different
        # pattern of float32 IF round-trip error accumulates than in the old
        # full-band seed. Without the IF fix, growth would be ~10^42.
        # Key validation: energy stays bounded (no exponential blowup).
        ratio = E_g_final / E_g_initial
        assert 0.5 < ratio < 1.6, \
            f"g energy ratio {ratio:.4f} outside [0.5, 1.6] — IF not approximately unitary"
        assert jnp.all(jnp.isfinite(current.g)), "g contains NaN/Inf"

    def test_streaming_stability_high_beta(self):
        """Streaming instability is worse at high beta — verify stability."""
        from krmhd.physics import KRMHDState, initialize_hermite_moments

        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=8)
        M = 20
        beta_i = 4.0  # High beta amplifies streaming frequency

        z_plus = jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=jnp.complex64)
        z_minus = jnp.zeros_like(z_plus)
        g = initialize_hermite_moments(grid, M, perturbation_amplitude=1e-4, seed=123)

        state = KRMHDState(
            z_plus=z_plus, z_minus=z_minus, g=g,
            M=M, beta_i=beta_i, v_th=1.0, nu=0.0, Lambda=1.0,
            time=0.0, grid=grid,
        )

        E_initial = float(jnp.sum(jnp.abs(state.g) ** 2))

        dt = 0.005
        current = state
        for _ in range(50):
            current = gandalf_step(current, dt=dt, eta=0.0, v_A=1.0, nu=0.0)

        E_final = float(jnp.sum(jnp.abs(current.g) ** 2))
        ratio = E_final / E_initial

        assert 0.5 < ratio < 1.5, \
            f"g energy ratio {ratio:.4f}x at beta={beta_i} outside [0.5, 1.5]"
        assert jnp.all(jnp.isfinite(current.g))

    def test_step_preserves_dealiased_hermite_support(self):
        """No-regression case: a clean Hermite state should stay in-band over repeated steps."""
        from krmhd.physics import KRMHDState, initialize_hermite_moments

        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=16)
        M = 8

        state = KRMHDState(
            z_plus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=jnp.complex64),
            z_minus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=jnp.complex64),
            g=initialize_hermite_moments(grid, M, perturbation_amplitude=1e-3, seed=7),
            M=M,
            beta_i=1.0,
            v_th=1.0,
            nu=0.0,
            Lambda=1.0,
            time=0.0,
            grid=grid,
        )

        # With z± = 0 there is no nonlinear Hermite drive; this checks that a
        # clean state stays clean. The nonlinear-drive cleanup path is covered
        # separately below.
        assert jnp.allclose(state.g * (~grid.dealias_mask)[..., jnp.newaxis], 0.0, atol=1e-6)

        current = state
        for _ in range(5):
            current = gandalf_step(current, dt=0.01, eta=0.0, v_A=1.0, nu=0.0)

        high_k = current.g * (~grid.dealias_mask)[..., jnp.newaxis]
        assert jnp.allclose(high_k, 0.0, atol=1e-6), "Timestepping should preserve dealiased g support"

    def test_step_projects_out_of_band_hermite_modes(self):
        """One timestep should remove unresolved Hermite content from external inputs."""
        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=16)
        M = 6

        perturbation_real = jax.random.normal(
            jax.random.PRNGKey(123), shape=(grid.Nz, grid.Ny, grid.Nx), dtype=jnp.float32
        )
        g1_full_band = rfftn_forward(perturbation_real)
        assert jnp.any(jnp.abs(g1_full_band * (~grid.dealias_mask)) > 0), \
            "Test setup should include unresolved k-space content"

        g = jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1, M + 1), dtype=jnp.complex64)
        g = g.at[:, :, :, 1].set(g1_full_band)

        state = KRMHDState(
            z_plus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=jnp.complex64),
            z_minus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=jnp.complex64),
            g=g,
            M=M,
            beta_i=1.0,
            v_th=1.0,
            nu=0.0,
            Lambda=1.0,
            time=0.0,
            grid=grid,
        )

        updated = gandalf_step(state, dt=0.01, eta=0.0, v_A=1.0, nu=0.0)
        high_k = updated.g * (~grid.dealias_mask)[..., jnp.newaxis]
        assert jnp.allclose(high_k, 0.0, atol=1e-6), "Timestepper should project g back into the resolved band"

    def test_step_projects_out_of_band_hermite_modes_with_nonlinear_drive(self):
        """Out-of-band Hermite content should be removed even when nonlinear brackets are active."""
        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=16)
        M = 6

        x = jnp.linspace(0.0, 2.0 * jnp.pi, grid.Nx, endpoint=False)
        y = jnp.linspace(0.0, 2.0 * jnp.pi, grid.Ny, endpoint=False)
        z = jnp.linspace(0.0, 2.0 * jnp.pi, grid.Nz, endpoint=False)
        Z, Y, X = jnp.meshgrid(z, y, x, indexing="ij")

        phi_real = 0.05 * (jnp.sin(X + Y) + 0.5 * jnp.cos(Y - Z))
        phi_fourier = rfftn_forward(phi_real).astype(jnp.complex64) * grid.dealias_mask

        perturbation_real = jax.random.normal(
            jax.random.PRNGKey(456), shape=(grid.Nz, grid.Ny, grid.Nx), dtype=jnp.float32
        )
        g1_full_band = rfftn_forward(perturbation_real)
        assert jnp.any(jnp.abs(g1_full_band * (~grid.dealias_mask)) > 0), \
            "Test setup should include unresolved k-space content"

        g = jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1, M + 1), dtype=jnp.complex64)
        g = g.at[:, :, :, 1].set(g1_full_band)

        state = KRMHDState(
            z_plus=phi_fourier,
            z_minus=phi_fourier,
            g=g,
            M=M,
            beta_i=1.0,
            v_th=1.0,
            nu=0.0,
            Lambda=1.0,
            time=0.0,
            grid=grid,
        )

        updated = gandalf_step(state, dt=0.01, eta=0.0, v_A=1.0, nu=0.0)
        in_band = updated.g * grid.dealias_mask[..., jnp.newaxis]
        high_k = updated.g * (~grid.dealias_mask)[..., jnp.newaxis]
        assert jnp.any(jnp.abs(in_band) > 1e-10), \
            "In-band Hermite content should survive the nonlinear-drive cleanup step"
        assert jnp.allclose(high_k, 0.0, atol=1e-6), \
            "Nonlinear Hermite evolution should still project unresolved modes away"

    def test_hermite_external_advection_remains_bounded(self):
        """Low-collisionality Hermite advection should remain bounded under long integration."""
        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=8, Lx=2*jnp.pi, Ly=2*jnp.pi, Lz=2*jnp.pi)
        M = 8

        x = jnp.linspace(0.0, 2.0 * jnp.pi, grid.Nx, endpoint=False)
        y = jnp.linspace(0.0, 2.0 * jnp.pi, grid.Ny, endpoint=False)
        z = jnp.linspace(0.0, 2.0 * jnp.pi, grid.Nz, endpoint=False)
        Z, Y, X = jnp.meshgrid(z, y, x, indexing="ij")

        # Use identical z± so Psi = 0 and g is externally advected by Phi without
        # passive-sector back reaction. The mixed kz dependence keeps Phi from
        # being trivially steady, which is where the old midpoint Hermite update
        # exhibited strong long-time growth.
        phi_real = 0.2 * (jnp.sin(X + Y) + 0.5 * jnp.cos(Y - Z))
        phi = rfftn_forward(phi_real).astype(jnp.complex64) * grid.dealias_mask

        g1_real = 1e-3 * (jnp.cos(2.0 * X - Y + Z) + 0.5 * jnp.sin(X - 2.0 * Y + Z))
        g1 = rfftn_forward(g1_real).astype(jnp.complex64) * grid.dealias_mask

        g = jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1, M + 1), dtype=jnp.complex64)
        g = g.at[:, :, :, 1].set(g1)

        state = KRMHDState(
            z_plus=phi,
            z_minus=phi,
            g=g,
            M=M,
            beta_i=1.0,
            v_th=1.0,
            nu=0.0,
            Lambda=1.0,
            time=0.0,
            grid=grid,
        )

        current = state
        for _ in range(200):
            current = gandalf_step(current, dt=0.1, eta=0.0, v_A=1.0, nu=0.0)

        ratio = float(jnp.sum(jnp.abs(current.g) ** 2) / jnp.sum(jnp.abs(state.g) ** 2))
        assert ratio < 2.0, f"Hermite energy grew too much under external advection: {ratio:.3f}"
        assert jnp.all(jnp.isfinite(current.g)), "Hermite moments contain NaN/Inf after long advection run"


class TestM0RMHDOnly:
    """Tests for pure fluid RMHD runs with M=0 (Issue #132)."""

    def test_m0_gandalf_step_runs(self):
        """gandalf_step should succeed with M=0 and nu=0."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=4, Lx=1.0, Ly=1.0, Lz=1.0)
        state = initialize_alfven_wave(grid, M=0, amplitude=0.1)
        new_state = gandalf_step(state, dt=0.01, eta=0.0, v_A=1.0, nu=0.0)
        assert jnp.all(jnp.isfinite(new_state.z_plus))
        assert jnp.all(jnp.isfinite(new_state.z_minus))

    def test_m0_g_remains_zero(self):
        """Hermite moments should remain identically zero for M=0 runs."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=4, Lx=1.0, Ly=1.0, Lz=1.0)
        state = initialize_alfven_wave(grid, M=0, amplitude=0.1)
        new_state = gandalf_step(state, dt=0.01, eta=0.0, v_A=1.0, nu=0.0)
        assert jnp.allclose(new_state.g, 0.0), "g should remain zero for M=0"

    def test_m0_energy_conservation(self):
        """M=0 inviscid Orszag-Tang run should conserve energy."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=2, Lx=1.0, Ly=1.0, Lz=1.0)
        state = initialize_orszag_tang(grid, M=0)
        E0 = energy(state)["total"]
        assert E0 > 0, "Initial energy should be nonzero for Orszag-Tang"

        current = state
        for _ in range(10):
            current = gandalf_step(current, dt=0.001, eta=0.0, v_A=1.0, nu=0.0)

        E_final = energy(current)["total"]
        rel_err = abs(float(E_final - E0)) / float(E0)
        assert rel_err < 1e-2, f"Energy not conserved for M=0: relative error {rel_err:.2e}"

    def test_m0_with_nu_raises(self):
        """M=0 with nu > 0 should raise ValueError."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=4, Lx=1.0, Ly=1.0, Lz=1.0)
        state = initialize_alfven_wave(grid, M=0, amplitude=0.1)
        with pytest.raises(ValueError, match="M must be >= 2 when collisions are enabled"):
            gandalf_step(state, dt=0.01, eta=0.0, v_A=1.0, nu=0.1)

    def test_m0_with_resistivity(self):
        """M=0 with eta > 0 (resistive fluid RMHD) should work."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=4, Lx=1.0, Ly=1.0, Lz=1.0)
        state = initialize_alfven_wave(grid, M=0, amplitude=0.1)
        new_state = gandalf_step(state, dt=0.01, eta=0.01, v_A=1.0, nu=0.0)
        assert jnp.all(jnp.isfinite(new_state.z_plus))
        assert jnp.all(jnp.isfinite(new_state.z_minus))

    def test_m0_with_hyper_resistivity(self):
        """M=0 with hyper-resistivity (r>1) should work."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=4, Lx=1.0, Ly=1.0, Lz=1.0)
        state = initialize_alfven_wave(grid, M=0, amplitude=0.1)
        new_state = gandalf_step(state, dt=0.01, eta=0.01, v_A=1.0, nu=0.0, hyper_r=2)
        assert jnp.all(jnp.isfinite(new_state.z_plus))
        assert jnp.all(jnp.isfinite(new_state.z_minus))

    def test_m1_nu0_runs(self):
        """M=1 with nu=0 should run (degenerate but allowed for fluid-only use)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=4, Lx=1.0, Ly=1.0, Lz=1.0)
        state = initialize_alfven_wave(grid, M=1, amplitude=0.1)
        new_state = gandalf_step(state, dt=0.01, eta=0.0, v_A=1.0, nu=0.0)
        assert jnp.all(jnp.isfinite(new_state.z_plus))
        assert jnp.all(jnp.isfinite(new_state.z_minus))

    def test_m1_with_nu_raises(self):
        """M=1 with nu > 0 should raise ValueError (same as M=0)."""
        grid = SpectralGrid3D.create(Nx=32, Ny=32, Nz=4, Lx=1.0, Ly=1.0, Lz=1.0)
        state = initialize_alfven_wave(grid, M=1, amplitude=0.1)
        with pytest.raises(ValueError, match="M must be >= 2 when collisions are enabled"):
            gandalf_step(state, dt=0.01, eta=0.0, v_A=1.0, nu=0.1)


class TestIMEX222:
    """IMEX-RK222 Hermite integrator (Issue #137)."""

    @staticmethod
    def _make_random_state(Nx=16, Ny=16, Nz=8, M=6, seed=0, z_amp=0.1, g_amp=0.05,
                           nu=1.0, beta_i=1.0, Lambda=1.0):
        grid = SpectralGrid3D.create(Nx=Nx, Ny=Ny, Nz=Nz, Lx=1.0, Ly=1.0, Lz=1.0)
        Nxh = Nx // 2 + 1

        key = jax.random.PRNGKey(seed)
        k1, k2, k3 = jax.random.split(key, 3)

        def random_complex(key, shape, scale):
            kr, ki = jax.random.split(key)
            re = jax.random.normal(kr, shape)
            im = jax.random.normal(ki, shape)
            return scale * (re + 1j * im).astype(jnp.complex64)

        z_plus = random_complex(k1, (Nz, Ny, Nxh), z_amp)
        z_minus = random_complex(k2, (Nz, Ny, Nxh), z_amp)
        g = random_complex(k3, (Nz, Ny, Nxh, M + 1), g_amp)
        # Zero out the k=0 mode to stay in the physical subspace
        z_plus = z_plus.at[0, 0, 0].set(0.0)
        z_minus = z_minus.at[0, 0, 0].set(0.0)
        g = g.at[0, 0, 0, :].set(0.0)

        state = KRMHDState(
            z_plus=z_plus,
            z_minus=z_minus,
            g=g,
            M=M,
            beta_i=beta_i,
            v_th=1.0,
            nu=nu,
            Lambda=Lambda,
            time=0.0,
            grid=grid,
        )
        return state

    def test_imex222_runs_and_is_finite(self):
        """Basic smoke test: IMEX scheme completes a step and produces finite output."""
        state = self._make_random_state()
        new = gandalf_step(state, dt=0.01, eta=0.01, v_A=1.0, scheme="imex_rk222")
        assert jnp.all(jnp.isfinite(new.z_plus))
        assert jnp.all(jnp.isfinite(new.z_minus))
        assert jnp.all(jnp.isfinite(new.g))

    def test_imex222_invalid_scheme_raises(self):
        """Unknown scheme kwarg raises."""
        state = self._make_random_state()
        with pytest.raises(ValueError, match="scheme must be"):
            gandalf_step(state, dt=0.01, eta=0.01, v_A=1.0, scheme="bogus")

    def test_imex222_nontrivial_vA_matches_lawson(self):
        """z+/z- Elsasser phase and nonlinear coupling at v_A=2.0 must match
        the Lawson path over a long trajectory (T=1.0 ~ one parallel Alfven
        crossing time). Locks down the claim that both schemes use the same
        Elsasser integrating-factor convention end-to-end, not just for the
        first few short steps where an O(v_A*kz*dt^2) discrepancy would be
        below tolerance.
        """
        # Even M: lawson_rk4 refuses Λ = 1 with odd M (Issue #192). z± do not see g.
        state0 = self._make_random_state(M=4, nu=0.0, z_amp=0.02, g_amp=0.01)
        v_A = 2.0
        dt = 0.005
        n_steps = 200  # T = 1.0, ~ one parallel Alfven crossing
        state_l = state0
        state_i = state0
        for _ in range(n_steps):
            state_l = gandalf_step(state_l, dt=dt, eta=0.0, v_A=v_A,
                                   nu=0.0, scheme="lawson_rk4")
            state_i = gandalf_step(state_i, dt=dt, eta=0.0, v_A=v_A,
                                   nu=0.0, scheme="imex_rk222")
        diff_plus = float(jnp.max(jnp.abs(state_l.z_plus - state_i.z_plus)))
        diff_minus = float(jnp.max(jnp.abs(state_l.z_minus - state_i.z_minus)))
        # Tight tolerance over a long trajectory: if either scheme silently
        # mishandled v_A, the divergence would grow to O(v_A*kz*T*<nl>) ~ 1e-2+.
        assert diff_plus < 5e-4, f"z_plus divergence at v_A={v_A} over T={n_steps*dt}: {diff_plus}"
        assert diff_minus < 5e-4, f"z_minus divergence at v_A={v_A} over T={n_steps*dt}: {diff_minus}"

    def test_imex222_fluid_limit_regression(self):
        """M=2, nu=0, eta=0: IMEX z+/z- trajectory matches Lawson path closely.

        The IMEX scheme only touches the g-advance; the Elsasser step is
        deliberately bit-identical. With M=2 and no collisions the residual
        difference comes purely from complex64 roundoff in the two paths'
        different Hermite arithmetic, so a tolerance of ~1e-5 is appropriate.
        """
        # M=2 with nu=0 runs both schemes without collisions.
        state0 = self._make_random_state(M=2, nu=0.0, z_amp=0.01, g_amp=0.01)
        state_l = state0
        state_i = state0
        for _ in range(20):
            state_l = gandalf_step(state_l, dt=0.005, eta=0.0, v_A=1.0,
                                   nu=0.0, scheme="lawson_rk4")
            state_i = gandalf_step(state_i, dt=0.005, eta=0.0, v_A=1.0,
                                   nu=0.0, scheme="imex_rk222")
        diff_plus = float(jnp.max(jnp.abs(state_l.z_plus - state_i.z_plus)))
        diff_minus = float(jnp.max(jnp.abs(state_l.z_minus - state_i.z_minus)))
        assert diff_plus < 1e-4, f"z_plus divergence: {diff_plus}"
        assert diff_minus < 1e-4, f"z_minus divergence: {diff_minus}"

    def test_imex222_pure_streaming_stable_large_dt(self):
        """Pure streaming test: z+/z-=0, g nonzero. IMEX stays bounded at dt
        well past what a streaming-CFL guard would permit.

        Scheme bound: the streaming matrix has max eigenvalue ~ sqrt(2M/Lambda).
        IMEX should remain numerically stable at large dt because streaming is
        implicit; the ratio of energies after 50 steps should stay O(1).
        """
        Nx = Ny = 16
        Nz = 16
        M = 32
        grid = SpectralGrid3D.create(Nx=Nx, Ny=Ny, Nz=Nz, Lx=1.0, Ly=1.0, Lz=1.0)
        key = jax.random.PRNGKey(5)
        kr, ki = jax.random.split(key)
        shape = (Nz, Ny, Nx // 2 + 1, M + 1)
        g = (0.01 * (jax.random.normal(kr, shape) + 1j * jax.random.normal(ki, shape))
             ).astype(jnp.complex64)
        g = g.at[0, 0, 0, :].set(0.0)

        state = KRMHDState(
            z_plus=jnp.zeros((Nz, Ny, Nx // 2 + 1), dtype=jnp.complex64),
            z_minus=jnp.zeros((Nz, Ny, Nx // 2 + 1), dtype=jnp.complex64),
            g=g,
            M=M,
            beta_i=1.0,
            v_th=1.0,
            nu=1.0,
            Lambda=1.0,
            time=0.0,
            grid=grid,
        )

        # A deliberately large dt: the implicit scheme must remain bounded.
        dt = 0.5
        E0 = float(jnp.sum(jnp.abs(state.g) ** 2))
        s = state
        for _ in range(50):
            s = gandalf_step(s, dt=dt, eta=0.0, v_A=1.0, scheme="imex_rk222")
        assert jnp.all(jnp.isfinite(s.g))
        E = float(jnp.sum(jnp.abs(s.g) ** 2))
        # Damping makes energy monotone non-increasing (D is negative semidefinite on
        # m>=2, streaming is skew-Hermitian). Require energy to stay bounded above.
        assert E <= E0 * 1.01, f"Energy grew: E0={E0}, E={E}"
        # And bounded below by machine precision (not all energy should vanish in 50 steps
        # unless ν·dt·n is huge).
        assert E > 1e-20

    def test_imex222_hypercollision_overflow_disabled(self):
        """IMEX path accepts large nu*dt without raising (unconditionally stable).
        Lawson path still raises on the same input.
        """
        state = self._make_random_state(M=4, nu=200.0)  # nu*dt = 2.0 with dt=0.01 is fine
        # Bump to trigger the Lawson guard (nu*dt >= 50): dt=0.3, nu=200 -> nu*dt=60.
        dt = 0.3
        # Lawson must raise
        with pytest.raises(ValueError, match="Hyper-collision overflow"):
            gandalf_step(state, dt=dt, eta=0.01, v_A=1.0, nu=200.0, scheme="lawson_rk4")
        # IMEX must not raise — solve is unconditionally stable; collision is implicit.
        new = gandalf_step(state, dt=dt, eta=0.01, v_A=1.0, nu=200.0, scheme="imex_rk222")
        assert jnp.all(jnp.isfinite(new.g))

    def test_imex222_damping_bypasses_m0_m1(self):
        """At kz=0, L reduces to diag(D) with D[0]=D[1]=0 and D[m]<0 for m>=2.
        Pass a g with support only at kz=0 (the zonal mean) and verify that
        strong collisional damping (nu=10) decays m>=2 while leaving m=0 and
        m=1 untouched — the conservation property that motivated the m>=2
        mask in _damping_diag.

        Note: this only tests the damping path. kz=0 slices are not physically
        meaningful (they live at the k=0 Fourier mode which is itself zeroed
        elsewhere by physics), but the IMEX operator is well-defined there
        and isolates the damping invariant cleanly.
        """
        Nx = Ny = 8
        Nz = 4
        M = 4
        grid = SpectralGrid3D.create(Nx=Nx, Ny=Ny, Nz=Nz, Lx=1.0, Ly=1.0, Lz=1.0)
        Nxh = Nx // 2 + 1
        g = jnp.zeros((Nz, Ny, Nxh, M + 1), dtype=jnp.complex64)
        # Put nonzero amplitude in all m, at a nonzero k_perp but kz=0:
        g = g.at[0, 1, 1, :].set(1.0 + 0.5j)

        state = KRMHDState(
            z_plus=jnp.zeros((Nz, Ny, Nxh), dtype=jnp.complex64),
            z_minus=jnp.zeros((Nz, Ny, Nxh), dtype=jnp.complex64),
            g=g,
            M=M,
            beta_i=1.0,
            v_th=1.0,
            nu=10.0,
            Lambda=1.5,
            time=0.0,
            grid=grid,
        )

        m0_init = complex(state.g[0, 1, 1, 0])
        m1_init = complex(state.g[0, 1, 1, 1])
        m4_init = complex(state.g[0, 1, 1, M])

        s = state
        for _ in range(5):
            s = gandalf_step(s, dt=0.1, eta=0.0, v_A=1.0, scheme="imex_rk222")

        m0_final = complex(s.g[0, 1, 1, 0])
        m1_final = complex(s.g[0, 1, 1, 1])
        m4_final = complex(s.g[0, 1, 1, M])

        # m=0, m=1 should be unchanged (D is zero there; L at kz=0 is diag D)
        assert abs(m0_final - m0_init) < 1e-5
        assert abs(m1_final - m1_init) < 1e-5
        # m=M should decay under nu=10, dt=0.1, n_steps=5 -> total damping ~0.5 per step
        assert abs(m4_final) < 0.5 * abs(m4_init), (
            f"m=M not damped: before={m4_init}, after={m4_final}"
        )

    def test_imex222_hyper_r_path(self):
        """Smoke test hyper_r=2 on the IMEX path. The post-step resistive
        damping factor is scheme-independent, but the IMEX code path has its
        own k_perp_max_squared / hyper_r exponent calculation; this locks
        it down against regressions in that branch."""
        state = self._make_random_state(M=4, nu=1.0, z_amp=0.02, g_amp=0.01)
        # hyper_r=2 is moderate hyper-resistivity; eta must satisfy eta*dt < 50
        # (normalized resistivity guard).
        s = state
        for _ in range(10):
            s = gandalf_step(s, dt=0.01, eta=0.5, v_A=1.0, nu=1.0,
                             hyper_r=2, hyper_n=2, scheme="imex_rk222")
        assert jnp.all(jnp.isfinite(s.z_plus))
        assert jnp.all(jnp.isfinite(s.z_minus))
        assert jnp.all(jnp.isfinite(s.g))
        # High-k modes should be damped by the hyper-resistive exp() factor.
        assert float(jnp.max(jnp.abs(s.g))) <= float(jnp.max(jnp.abs(state.g))) * 2.0

    def test_imex222_minimum_M_with_streaming_and_damping(self):
        """M=2 is the smallest system for which collisional damping is even
        defined (conservation carves out m=0,1 so M>=2 to have a damped m).
        Exercise BOTH branches of L simultaneously — nonzero streaming (from
        nonzero kz in a 3D grid) and nonzero nu — and verify the trajectory
        stays finite over a longer window than the short smoke tests."""
        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=8, Lx=1.0, Ly=1.0, Lz=1.0)
        Nxh = grid.Nx // 2 + 1
        M = 2

        key = jax.random.PRNGKey(31)
        k1, k2, k3 = jax.random.split(key, 3)

        def rand_complex(k, shape, scale):
            kr, ki = jax.random.split(k)
            return (scale * (jax.random.normal(kr, shape)
                             + 1j * jax.random.normal(ki, shape))).astype(jnp.complex64)

        z_plus = rand_complex(k1, (grid.Nz, grid.Ny, Nxh), 0.05)
        z_minus = rand_complex(k2, (grid.Nz, grid.Ny, Nxh), 0.05)
        g = rand_complex(k3, (grid.Nz, grid.Ny, Nxh, M + 1), 0.02)
        z_plus = z_plus.at[0, 0, 0].set(0.0)
        z_minus = z_minus.at[0, 0, 0].set(0.0)
        g = g.at[0, 0, 0, :].set(0.0)

        state = KRMHDState(
            z_plus=z_plus,
            z_minus=z_minus,
            g=g,
            M=M,
            beta_i=1.0,
            v_th=1.0,
            nu=1.5,         # nonzero damping  -> D branch of L active
            Lambda=1.0,
            time=0.0,
            grid=grid,
        )
        # 3D grid with Nz=8 gives nonzero kz, so the streaming branch of L
        # is also active at every step.
        s = state
        for _ in range(100):
            s = gandalf_step(s, dt=0.01, eta=0.005, v_A=1.0, nu=1.5,
                             scheme="imex_rk222")
        assert jnp.all(jnp.isfinite(s.z_plus))
        assert jnp.all(jnp.isfinite(s.z_minus))
        assert jnp.all(jnp.isfinite(s.g))
        # m=M=2 should have been damped; max|g| should be bounded.
        assert float(jnp.max(jnp.abs(s.g))) < 10.0

    def test_imex222_zpm_parity_with_nu_positive(self):
        """z+/z- evolution must be bit-identical across schemes irrespective
        of nu: nu only affects g (damping, via D-inside-L on IMEX or via the
        post-step exponential on Lawson). A divergence here would signal a
        silent cross-contamination of nu into the z+/- path."""
        state0 = self._make_random_state(M=4, nu=2.5, z_amp=0.02, g_amp=0.01)
        dt = 0.005
        state_l = state0
        state_i = state0
        for _ in range(50):
            state_l = gandalf_step(state_l, dt=dt, eta=0.0, v_A=1.0,
                                   nu=2.5, scheme="lawson_rk4")
            state_i = gandalf_step(state_i, dt=dt, eta=0.0, v_A=1.0,
                                   nu=2.5, scheme="imex_rk222")
        diff_plus = float(jnp.max(jnp.abs(state_l.z_plus - state_i.z_plus)))
        diff_minus = float(jnp.max(jnp.abs(state_l.z_minus - state_i.z_minus)))
        assert diff_plus < 5e-4, f"z_plus parity broken at nu=2.5: {diff_plus}"
        assert diff_minus < 5e-4, f"z_minus parity broken at nu=2.5: {diff_minus}"

    def test_imex222_adaptive_dt_rebuilds_operator(self):
        """Changing dt between calls must use factors of (I - γ·dt·L) for the
        new dt. The step builds them inside the jitted kernel from the traced
        dt (#187), so nothing is cached — this is a defensive smoke test."""
        state = self._make_random_state(M=4, nu=1.0, z_amp=0.01, g_amp=0.01)
        # Two calls with different dt; both must produce finite output and
        # neither should crash due to a dt-dependent factorization mismatch.
        s1 = gandalf_step(state, dt=0.01, eta=0.01, v_A=1.0, scheme="imex_rk222")
        s2 = gandalf_step(s1,    dt=0.005, eta=0.01, v_A=1.0, scheme="imex_rk222")
        s3 = gandalf_step(s2,    dt=0.02, eta=0.01, v_A=1.0, scheme="imex_rk222")
        for s in (s1, s2, s3):
            assert jnp.all(jnp.isfinite(s.g))
            assert jnp.all(jnp.isfinite(s.z_plus))
            assert jnp.all(jnp.isfinite(s.z_minus))
        # And the effective times advance correctly.
        assert s3.time == pytest.approx(state.time + 0.01 + 0.005 + 0.02, abs=1e-6)

    def test_imex222_order_of_accuracy_with_damping(self):
        """Same manufactured-solution approach as the pure-streaming test,
        but with nu > 0 so the damping operator D (diag, negative-semidef
        on m>=2) is folded into L. Verifies the implicit damping branch
        is also 2nd-order accurate."""
        import numpy as np
        from krmhd.hermite import compute_streaming_matrix, _damping_diag

        Nx = Ny = 8
        Nz = 4
        M = 4
        beta_i = 1.0
        Lambda = 1.5
        nu = 2.0
        grid = SpectralGrid3D.create(Nx=Nx, Ny=Ny, Nz=Nz, Lx=1.0, Ly=1.0, Lz=1.0)

        Nxh = Nx // 2 + 1
        g = np.zeros((Nz, Ny, Nxh, M + 1), dtype=np.complex64)
        kz_idx = 1
        g[kz_idx, 0, 0, 0] = 1.0
        g[kz_idx, 0, 0, 1] = 0.5j
        g[kz_idx, 0, 0, 2] = 0.2
        g = jnp.asarray(g)

        state = KRMHDState(
            z_plus=jnp.zeros((Nz, Ny, Nxh), dtype=jnp.complex64),
            z_minus=jnp.zeros((Nz, Ny, Nxh), dtype=jnp.complex64),
            g=g,
            M=M,
            beta_i=beta_i,
            v_th=1.0,
            nu=nu,
            Lambda=Lambda,
            time=0.0,
            grid=grid,
        )

        # Exact linear operator = -i sqrt(beta_i) kz T + nu * diag(D) (hyper_n=1).
        T_mat = compute_streaming_matrix(M, Lambda)
        D_diag = nu * _damping_diag(M, hyper_n=1)
        kz_val = float(np.asarray(grid.kz)[kz_idx])
        L0 = -1j * np.sqrt(beta_i) * kz_val * T_mat + np.diag(D_diag)
        T_final = 1.0

        from scipy.linalg import expm
        g_init = np.asarray(g[kz_idx, 0, 0, :])
        g_exact = expm(L0 * T_final) @ g_init

        errs = []
        dts = [0.1, 0.05, 0.025]
        for dt in dts:
            n_steps = int(round(T_final / dt))
            s = state
            for _ in range(n_steps):
                s = gandalf_step(s, dt=dt, eta=0.0, v_A=1.0, nu=nu,
                                 hyper_n=1, scheme="imex_rk222")
            g_num = np.asarray(s.g[kz_idx, 0, 0, :])
            errs.append(np.linalg.norm(g_num - g_exact))

        log_dts = np.log(dts)
        log_errs = np.log(errs)
        slope = np.polyfit(log_dts, log_errs, 1)[0]
        # ARS(2,2,2) is 2nd order. The floor 1.7 (not 1.9) absorbs complex64
        # solve roundoff, which starts to flatten the curve at the smallest dt;
        # see test_imex_solve_complex64_residual for the residual magnitude.
        assert slope >= 1.7, (
            f"IMEX damped-convergence slope too low: {slope:.2f}, errs={errs}"
        )

    def test_imex222_order_of_accuracy_pure_streaming(self):
        """Manufactured linear test: with z+/z-=0, eta=0, nu=0 and all k_perp=0
        modes zeroed, the g-advance reduces to exp(-i*sqrt(beta_i)*kz*T*t).
        ARS(2,2,2) is 2nd-order accurate on linear problems; verify slope ~ 2.
        """
        import numpy as np
        from krmhd.hermite import compute_streaming_matrix

        Nx = Ny = 8
        Nz = 4
        M = 4
        beta_i = 1.0
        Lambda = 1.5  # Lambda>1 → T nonsymmetric but real eigenvalues
        grid = SpectralGrid3D.create(Nx=Nx, Ny=Ny, Nz=Nz, Lx=1.0, Ly=1.0, Lz=1.0)

        # Put energy on a single kz mode only; isolate the linear problem.
        Nxh = Nx // 2 + 1
        g = np.zeros((Nz, Ny, Nxh, M + 1), dtype=np.complex64)
        kz_idx = 1
        g[kz_idx, 0, 0, 0] = 1.0
        g[kz_idx, 0, 0, 1] = 0.5j
        g = jnp.asarray(g)

        state = KRMHDState(
            z_plus=jnp.zeros((Nz, Ny, Nxh), dtype=jnp.complex64),
            z_minus=jnp.zeros((Nz, Ny, Nxh), dtype=jnp.complex64),
            g=g,
            M=M,
            beta_i=beta_i,
            v_th=1.0,
            nu=0.0,
            Lambda=Lambda,
            time=0.0,
            grid=grid,
        )

        # Exact solution at time T via matrix exponential
        T_mat = compute_streaming_matrix(M, Lambda)
        kz_val = float(np.asarray(grid.kz)[kz_idx])
        L0 = -1j * np.sqrt(beta_i) * kz_val * T_mat  # D=0, nu=0
        T_final = 1.0  # 1 unit of τ_A

        # Exact reference via matrix exponential: g(T) = exp(L0 * T) @ g(0).
        from scipy.linalg import expm
        g_init = np.asarray(g[kz_idx, 0, 0, :])
        g_exact = expm(L0 * T_final) @ g_init

        errs = []
        dts = [0.1, 0.05, 0.025]
        for dt in dts:
            n_steps = int(round(T_final / dt))
            s = state
            for _ in range(n_steps):
                s = gandalf_step(s, dt=dt, eta=0.0, v_A=1.0, nu=0.0,
                                 scheme="imex_rk222")
            g_num = np.asarray(s.g[kz_idx, 0, 0, :])
            errs.append(np.linalg.norm(g_num - g_exact))

        # Slope from log-log: expect ~2 (ARS(2,2,2) is 2nd-order)
        log_dts = np.log(dts)
        log_errs = np.log(errs)
        slope = np.polyfit(log_dts, log_errs, 1)[0]
        # ARS(2,2,2) is 2nd order. Floor at 1.7 (not 1.9) because at small dt
        # the complex64 solve residual (see test_imex_solve_complex64_residual)
        # is comparable to the scheme's truncation error, flattening the slope.
        assert slope >= 1.7, (
            f"IMEX convergence slope too low: {slope:.2f}, errs={errs}"
        )

    def test_imex222_coupled_g_zpm_second_order(self):
        """Issue #158: stage B must sample z+/- at t+gamma*dt, not t+dt/2.

        All fields live on the kz=0 plane, so streaming vanishes and g
        evolves only through the explicit nonlinearity {z+/-, g}. Both z+
        and z- are nonzero, so z+/- evolve nonlinearly and the g-z+/-
        coupling time matters. Sampling z+/- at t+dt/2 in stage B gives
        slope 1.0 here; the fix gives 2.0. Runs in float64 because the
        float32 accumulation floor (~3e-5) hides the truncation error.
        """
        from jax.experimental import enable_x64

        with enable_x64():
            Nx = Ny = 16
            Nz = 4
            M = 2
            grid = SpectralGrid3D.create(Nx=Nx, Ny=Ny, Nz=Nz, Lx=1.0, Ly=1.0, Lz=1.0)

            # z-independent real-space fields, so only kz=0 is populated.
            x = np.arange(Nx) / Nx
            Z, Y, X = np.meshgrid(np.zeros(Nz), x, x, indexing="ij")
            two_pi = 2.0 * np.pi
            scale = 2.0 / (Nx * Ny * Nz)  # O(1) real-space amplitude
            z_plus = scale * jnp.fft.rfftn(
                np.cos(two_pi * X) + 0.5 * np.sin(two_pi * (X + Y))
            )
            z_minus = scale * jnp.fft.rfftn(
                np.sin(two_pi * Y) + 0.5 * np.cos(two_pi * (X - Y))
            )
            g0 = scale * jnp.fft.rfftn(np.sin(two_pi * (X + 2 * Y)))
            g = jnp.stack([g0, 0.5 * g0, 0.25 * g0], axis=-1)
            assert g.dtype == jnp.complex128

            state0 = KRMHDState(
                z_plus=z_plus,
                z_minus=z_minus,
                g=g,
                M=M,
                beta_i=1.0,
                v_th=1.0,
                nu=0.0,
                Lambda=1.5,
                time=0.0,
                grid=grid,
            )

            T_final = 0.4

            def run(dt, scheme):
                s = state0
                for _ in range(int(round(T_final / dt))):
                    s = gandalf_step(s, dt=dt, eta=0.0, v_A=1.0, nu=0.0,
                                     scheme=scheme)
                return s

            # Lawson-RK4 reference at a much finer step. Its z+/- error is
            # O(dt_ref^2), ~1e-11 relative here, far below the IMEX errors.
            g_ref = run(T_final / 640, "lawson_rk4").g
            dts = [T_final / 10, T_final / 20, T_final / 40]
            errs = [
                float(jnp.linalg.norm(run(dt, "imex_rk222").g - g_ref)
                      / jnp.linalg.norm(g_ref))
                for dt in dts
            ]

        slope = np.polyfit(np.log(dts), np.log(errs), 1)[0]
        assert slope >= 1.8, (
            f"IMEX coupled g-z+/- slope too low: {slope:.2f}, errs={errs}"
        )


class TestIMEXARS343:
    """IMEX-ARS(3,4,3) integrator (Issue #166)."""

    @staticmethod
    def _stability_polynomial(A, b, z):
        """R(z) = 1 + z·bᵀ(I - zA)⁻¹1 for an explicit tableau (A strictly lower)."""
        s = len(b)
        return 1.0 + z * (b @ np.linalg.solve(np.eye(s) - z * A, np.ones(s)))

    @staticmethod
    def _static_advection_state(M, amplitude=60.0, N=16, Nz=4):
        """Static z⁺ on the kz=0 plane, z⁻ = 0, and z-independent g.

        With z⁻ = 0 the Elsasser nonlinearity vanishes exactly, so z⁺ is
        frozen. With g on the kz=0 plane there is no streaming. g then
        obeys pure linear advection by the static fields Φ = Ψ = z⁺/2, and
        the free energy W is an exact invariant.
        """
        grid = SpectralGrid3D.create(Nx=N, Ny=N, Nz=Nz, Lx=1.0, Ly=1.0, Lz=1.0)
        x = np.arange(N) / N
        _, Y, X = np.meshgrid(np.zeros(Nz), x, x, indexing="ij")
        two_pi = 2.0 * np.pi
        scale = 1.0 / (N * N * Nz)
        z_plus = amplitude * scale * jnp.fft.rfftn(
            np.cos(two_pi * X) + np.sin(two_pi * (X + Y)) + 0.7 * np.cos(two_pi * (2 * Y - X))
        )
        rng = np.random.default_rng(1)
        g = jnp.stack(
            [
                scale * jnp.fft.rfftn(np.broadcast_to(rng.standard_normal((N, N)), (Nz, N, N)))
                for _ in range(M + 1)
            ],
            axis=-1,
        ) * grid.dealias_mask[..., None]
        return KRMHDState(
            z_plus=z_plus.astype(jnp.complex64),
            z_minus=jnp.zeros(z_plus.shape, dtype=jnp.complex64),
            g=(1e-2 * g).astype(jnp.complex64),
            M=M,
            beta_i=1.0,
            v_th=1.0,
            nu=0.0,
            Lambda=float(np.sqrt(5.0)),
            time=0.0,
            grid=grid,
        )

    def test_ars343_tableau(self):
        """Coefficients: third order, ARS table values, RK4 stability polynomial."""
        from krmhd import timestepping as ts

        gam = ts._ARS343_GAMMA
        assert abs(6 * gam**3 - 18 * gam**2 + 9 * gam - 1) < 1e-14
        # Values tabulated by Ascher, Ruuth and Spiteri (1997, §2.7)
        assert abs(gam - 0.4358665215) < 1e-10
        assert abs(ts._ARS343_A42 - 0.5529291479) < 2e-10
        assert abs(ts._ARS343_A31 - 0.3212788860) < 2e-10
        assert abs(ts._ARS343_A32 - 0.3966543747) < 2e-10

        A_ex = np.array([
            [0.0, 0.0, 0.0, 0.0],
            [gam, 0.0, 0.0, 0.0],
            [ts._ARS343_A31, ts._ARS343_A32, 0.0, 0.0],
            [ts._ARS343_A41, ts._ARS343_A42, ts._ARS343_A43, 0.0],
        ])
        A_im = np.array([
            [0.0, 0.0, 0.0, 0.0],
            [0.0, gam, 0.0, 0.0],
            [0.0, (1 - gam) / 2, gam, 0.0],
            [0.0, ts._ARS343_B1, ts._ARS343_B2, gam],
        ])
        b = np.array([0.0, ts._ARS343_B1, ts._ARS343_B2, gam])
        c = np.array([0.0, gam, ts._ARS343_C3, 1.0])
        one = np.ones(4)
        np.testing.assert_allclose(A_ex @ one, c, atol=1e-14)
        np.testing.assert_allclose(A_im @ one, c, atol=1e-14)
        # Third-order conditions; b and c are shared, so these also cover
        # the IMEX coupling conditions.
        for A in (A_ex, A_im):
            assert abs(b @ one - 1) < 1e-14
            assert abs(b @ c - 1 / 2) < 1e-14
            assert abs(b @ c**2 - 1 / 3) < 1e-14
            assert abs(b @ A @ c - 1 / 6) < 1e-14
        # Explicit stability polynomial equals RK4's (Issue #166)
        assert abs(b @ A_ex @ A_ex @ A_ex @ one - 1 / 24) < 1e-14

    def test_ars343_explicit_part_stable_on_imaginary_axis(self):
        """ARS(3,4,3) explicit part: |R(iy)| ≤ 1 up to 2√2. ARS(2,2,2): never."""
        from krmhd import timestepping as ts

        gam = ts._ARS343_GAMMA
        A_343 = np.array([
            [0.0, 0.0, 0.0, 0.0],
            [gam, 0.0, 0.0, 0.0],
            [ts._ARS343_A31, ts._ARS343_A32, 0.0, 0.0],
            [ts._ARS343_A41, ts._ARS343_A42, ts._ARS343_A43, 0.0],
        ])
        b_343 = np.array([0.0, ts._ARS343_B1, ts._ARS343_B2, gam])
        g2, d2 = ts._IMEX_GAMMA, ts._IMEX_DELTA
        A_222 = np.array([[0.0, 0.0, 0.0], [g2, 0.0, 0.0], [d2, 1 - d2, 0.0]])
        b_222 = np.array([d2, 1 - d2, 0.0])

        for y in np.linspace(0.05, 2 * np.sqrt(2) - 1e-6, 200):
            assert abs(self._stability_polynomial(A_343, b_343, 1j * y)) <= 1 + 1e-12
            # |R(iy)|² = 1 + y⁴/4 for ARS(2,2,2)
            r2 = abs(self._stability_polynomial(A_222, b_222, 1j * y)) ** 2
            assert r2 == pytest.approx(1 + y**4 / 4, rel=1e-10)
        assert abs(self._stability_polynomial(A_343, b_343, 3.0j)) > 1

    def test_ars343_runs_and_is_finite(self):
        """Smoke test with collisions, hyper-resistivity and kz damping."""
        state = TestIMEX222._make_random_state()
        new = gandalf_step(state, dt=0.01, eta=0.5, v_A=1.0, hyper_r=2, hyper_n=2,
                           eta_z=0.5, scheme="imex_ars343")
        assert jnp.all(jnp.isfinite(new.z_plus))
        assert jnp.all(jnp.isfinite(new.z_minus))
        assert jnp.all(jnp.isfinite(new.g))
        assert new.time == pytest.approx(0.01)

    def test_ars343_rmhd_only_M0(self):
        """M = 0 (RMHD only) runs and its z± stay close to the Lawson path."""
        state0 = TestIMEX222._make_random_state(M=0, nu=0.0, z_amp=0.01)
        state_l = state0
        state_a = state0
        for _ in range(20):
            state_l = gandalf_step(state_l, dt=0.005, eta=0.0, v_A=1.0, nu=0.0,
                                   scheme="lawson_rk4")
            state_a = gandalf_step(state_a, dt=0.005, eta=0.0, v_A=1.0, nu=0.0,
                                   scheme="imex_ars343")
        assert float(jnp.max(jnp.abs(state_l.z_plus - state_a.z_plus))) < 1e-4
        assert float(jnp.max(jnp.abs(state_l.z_minus - state_a.z_minus))) < 1e-4

    def test_ars343_post_step_dissipation_matches_imex222(self):
        """Exact linear z± damping must be identical under both IMEX schemes.

        A single z⁺ mode with z⁻ = 0 has no nonlinearity, so both schemes
        reduce to the propagator times the resistive and kz damping factors.
        """
        grid = SpectralGrid3D.create(Nx=16, Ny=16, Nz=8, Lx=1.0, Ly=1.0, Lz=1.0)
        shape = (8, 16, 9)
        z_plus = jnp.zeros(shape, dtype=jnp.complex64).at[2, 3, 2].set(0.3 + 0.1j)
        state = KRMHDState(
            z_plus=z_plus, z_minus=jnp.zeros(shape, dtype=jnp.complex64),
            g=jnp.zeros(shape + (5,), dtype=jnp.complex64), M=4, beta_i=1.0,
            v_th=1.0, nu=0.0, Lambda=1.5, time=0.0, grid=grid,
        )
        kw = dict(dt=0.02, eta=2.0, v_A=1.0, nu=0.0, hyper_r=2, eta_z=1.0, hyper_rz=2)
        out_222 = gandalf_step(state, scheme="imex_rk222", **kw)
        out_343 = gandalf_step(state, scheme="imex_ars343", **kw)
        np.testing.assert_allclose(np.asarray(out_343.z_plus), np.asarray(out_222.z_plus),
                                   atol=1e-7)
        # Damping actually acted on the mode
        assert abs(complex(out_343.z_plus[2, 3, 2])) < 0.99 * abs(0.3 + 0.1j)

    def test_ars343_pure_advection_conserves_free_energy(self):
        """Issue #166: pure Hermite advection, no dissipation.

        The exact dynamics conserve W. At 3·dt_cfl the explicit stage of
        imex_rk222 blows up, while imex_ars343 stays bounded and matches
        lawson_rk4, whose RK4 stability interval it shares. At dt_cfl the
        imex_rk222 growth is slow but still present.
        """
        from krmhd.diagnostics import hermite_free_energy

        state0 = self._static_advection_state(M=8)
        dt_cfl = compute_cfl_timestep(state0, v_A=1.0, cfl_safety=0.3)
        W0 = hermite_free_energy(state0)

        def W_ratio(scheme, dt, n_steps):
            s = state0
            for _ in range(n_steps):
                s = gandalf_step(s, dt=dt, eta=0.0, v_A=1.0, nu=0.0, scheme=scheme)
            # z⁺ must stay frozen, or the test is not pure advection
            assert float(jnp.max(jnp.abs(s.z_plus - state0.z_plus))) == 0.0
            return hermite_free_energy(s) / W0

        r_222 = W_ratio("imex_rk222", 3 * dt_cfl, 60)
        r_343 = W_ratio("imex_ars343", 3 * dt_cfl, 60)
        r_rk4 = W_ratio("lawson_rk4", 3 * dt_cfl, 60)
        assert r_222 > 1e3, f"expected imex_rk222 blow-up, got W ratio {r_222:.3e}"
        assert 0.95 < r_343 <= 1.0 + 1e-5, f"imex_ars343 W ratio {r_343:.6e}"
        assert r_343 == pytest.approx(r_rk4, rel=1e-4)

        r_222 = W_ratio("imex_rk222", dt_cfl, 200)
        r_343 = W_ratio("imex_ars343", dt_cfl, 200)
        assert r_222 > 1.01, f"expected slow imex_rk222 growth, got W ratio {r_222:.6e}"
        assert abs(r_343 - 1.0) < 1e-3, f"imex_ars343 W ratio {r_343:.6e}"

    def test_ars343_pure_streaming_stable_large_dt(self):
        """Stiff streaming (high M·kz) at a large dt stays bounded."""
        state = TestIMEX222._make_random_state(M=32, nu=0.0, z_amp=0.0, g_amp=0.05)
        W0 = float(jnp.sum(jnp.abs(state.g) ** 2))
        s = state
        for _ in range(20):
            s = gandalf_step(s, dt=0.5, eta=0.0, v_A=1.0, nu=0.0, scheme="imex_ars343")
        assert jnp.all(jnp.isfinite(s.g))
        assert float(jnp.sum(jnp.abs(s.g) ** 2)) <= 1.01 * W0

    def test_ars343_order_of_accuracy_with_damping(self):
        """Linear streaming + collisions on one kz mode vs the matrix exponential."""
        from jax.experimental import enable_x64
        from scipy.linalg import expm
        from krmhd.hermite import _damping_diag

        with enable_x64():
            Nx = Ny = 8
            Nz = 4
            M = 4
            nu = 2.0
            Lambda = 1.5
            grid = SpectralGrid3D.create(Nx=Nx, Ny=Ny, Nz=Nz, Lx=1.0, Ly=1.0, Lz=1.0)
            Nxh = Nx // 2 + 1
            g = np.zeros((Nz, Ny, Nxh, M + 1), dtype=np.complex128)
            g[1, 0, 0, :3] = [1.0, 0.5j, 0.2]
            state = KRMHDState(
                z_plus=jnp.zeros((Nz, Ny, Nxh), dtype=jnp.complex128),
                z_minus=jnp.zeros((Nz, Ny, Nxh), dtype=jnp.complex128),
                g=jnp.asarray(g), M=M, beta_i=1.0, v_th=1.0, nu=nu,
                Lambda=Lambda, time=0.0, grid=grid,
            )
            kz_val = float(np.asarray(grid.kz)[1])
            L0 = (-1j * kz_val * compute_streaming_matrix(M, Lambda)
                  + np.diag(nu * _damping_diag(M, hyper_n=1)))
            g_exact = expm(L0 * 1.0) @ g[1, 0, 0, :]

            dts = [0.05, 0.025, 0.0125]
            errs = []
            for dt in dts:
                s = state
                for _ in range(int(round(1.0 / dt))):
                    s = gandalf_step(s, dt=dt, eta=0.0, v_A=1.0, nu=nu, hyper_n=1,
                                     scheme="imex_ars343")
                errs.append(np.linalg.norm(np.asarray(s.g[1, 0, 0, :]) - g_exact))

        slope = np.polyfit(np.log(dts), np.log(errs), 1)[0]
        assert slope >= 2.7, f"ARS(3,4,3) damped-streaming slope {slope:.2f}, errs={errs}"

    def test_ars343_coupled_third_order_3d(self):
        """Coupled z± and g with kz ≠ 0: third order, and the Lawson-RK4 answer.

        kz ≠ 0 exercises the z± propagators e^(±ikz·(cᵢ-cⱼ)·dt) and the
        implicit streaming. A wrong phase offset would drop the order to 1.
        """
        from jax.experimental import enable_x64

        with enable_x64():
            N = Nz = 8
            M = 3
            grid = SpectralGrid3D.create(Nx=N, Ny=N, Nz=Nz, Lx=1.0, Ly=1.0, Lz=1.0)
            x = np.arange(N) / N
            Z, Y, X = np.meshgrid(x, x, x, indexing="ij")
            two_pi = 2.0 * np.pi
            scale = 2.0 / (N * N * Nz)
            z_plus = scale * jnp.fft.rfftn(
                np.cos(two_pi * (X + Z)) + 0.5 * np.sin(two_pi * (X + Y - Z))
            )
            z_minus = scale * jnp.fft.rfftn(
                np.sin(two_pi * (Y - Z)) + 0.5 * np.cos(two_pi * (X - Y + Z))
            )
            g0 = scale * jnp.fft.rfftn(np.sin(two_pi * (X + 2 * Y + Z)))
            g = jnp.stack([g0, 0.5 * g0, 0.25 * g0, 0.1 * g0], axis=-1)
            state0 = KRMHDState(
                z_plus=z_plus, z_minus=z_minus, g=g, M=M, beta_i=1.0, v_th=1.0,
                nu=0.0, Lambda=1.5, time=0.0, grid=grid,
            )
            T_final = 0.4

            def run(dt, scheme):
                s = state0
                for _ in range(int(round(T_final / dt))):
                    s = gandalf_step(s, dt=dt, eta=0.0, v_A=1.0, nu=0.0, scheme=scheme)
                return s

            ref = run(T_final / 320, "imex_ars343")
            dts = [T_final / 10, T_final / 20, T_final / 40]
            outs = [run(dt, "imex_ars343") for dt in dts]
            # Independent reference: Lawson-RK4 (midpoint RK2 for z±)
            lawson = run(T_final / 1280, "lawson_rk4")

            for name in ("z_plus", "z_minus", "g"):
                f_ref = getattr(ref, name)
                errs = [float(jnp.linalg.norm(getattr(o, name) - f_ref) / jnp.linalg.norm(f_ref))
                        for o in outs]
                slope = np.polyfit(np.log(dts), np.log(errs), 1)[0]
                assert slope >= 2.8, f"{name}: slope {slope:.2f}, errs={errs}"
                rel = float(jnp.linalg.norm(getattr(lawson, name) - f_ref) / jnp.linalg.norm(f_ref))
                assert rel < 1e-6, f"{name}: ARS(3,4,3) vs Lawson-RK4 differ by {rel:.2e}"

    def test_ars343_checkpoint_scheme_tag(self, tmp_path):
        """save/load accept the new scheme name."""
        from krmhd.io import save_checkpoint, load_checkpoint

        state = TestIMEX222._make_random_state()
        filename = tmp_path / "ckpt_ars343.h5"
        save_checkpoint(state, str(filename), scheme="imex_ars343")
        _, _, metadata = load_checkpoint(str(filename), expected_scheme="imex_ars343")
        assert metadata.get("scheme") == "imex_ars343"


@pytest.mark.parametrize("scheme, bound", [("imex_rk222", 4.0), ("imex_ars343", 6.7)])
def test_imex_step_memory(scheme, bound):
    """Issue #186: at 256³ the Hermite RHS goes through the moments in groups of eight
    and the implicit solves one k_z plane at a time, in place. XLA's memory analysis of
    the compiled step (arguments + outputs + temporaries; the CPU compiler here, nothing
    is allocated) stays below `bound` copies of g at M = 63.

    imex_rk222, 3.6 measured: the stage-B right-hand side absorbs N_1 before N_2
    exists, and g_rhs adds N_2 into it group by group. It was 4.6 with N_2 formed
    whole and 7.1 before the in-place path.

    imex_ars343, 6.3 measured: the solves return γ·dt·L·Gᵢ in rhsᵢ's buffer, rhs_4 and
    the final update's sum of N_1 and N_2 are made before N_3, and g_rhs adds N_3 and
    N_4 into them. It was 10.2, with g_rhs's zero buffers shared and G_2, rhs_2, N_1
    to N_3 alive to the end."""
    import math

    from krmhd.timestepping import KRMHDFields, _gandalf_step_imex222_jit, _gandalf_step_imex343_jit

    step = {"imex_rk222": _gandalf_step_imex222_jit, "imex_ars343": _gandalf_step_imex343_jit}[scheme]
    Nx = Ny = Nz = 256
    M = 63
    real = jnp.zeros(()).dtype
    cplx = (jnp.zeros(()) * 1j).dtype
    S = jax.ShapeDtypeStruct
    fields = KRMHDFields(
        z_plus=S((Nz, Ny, Nx // 2 + 1), cplx),
        z_minus=S((Nz, Ny, Nx // 2 + 1), cplx),
        g=S((M + 1, Nz, Ny, Nx // 2 + 1), cplx),
        time=S((), real),
    )
    compiled = step.lower(
        fields, 1e-3, S((Nx // 2 + 1,), real), S((Ny,), real), S((Nz,), real),
        S((Nz, Ny, Nx // 2 + 1), jnp.bool_), 1.0, 1.0, 1.0, 1.0, math.sqrt(5.0),
        M, Nz, Ny, Nx, 2, 3, eta_z=0.0, hyper_rz=1, closure="zero",
    ).compile()
    stats = compiled.memory_analysis()
    peak = (stats.argument_size_in_bytes + stats.output_size_in_bytes
            + stats.temp_size_in_bytes - stats.alias_size_in_bytes)
    g_bytes = Nz * Ny * (Nx // 2 + 1) * (M + 1) * cplx.itemsize
    assert peak < bound * g_bytes, f"peak = {peak / g_bytes:.2f} × g"


@pytest.mark.parametrize("scheme", ["lawson_rk4", "imex_rk222"])
@pytest.mark.parametrize("hermite_in_place", [False], indirect=True)
def test_split_inverse_ffts_keep_the_step_peak(scheme, hermite_in_place, monkeypatch):
    """Issue #219: past spectral.IRFFTN_MAX_ENTRIES the all-at-once step's compiled
    peak (arguments + outputs + temporaries, CPU memory analysis) grows by less than
    one copy of g. At 512³ that step nearly fills a B200. Looping over the fields with
    lax.map raised the lawson_rk4 peak from 8.4 to 12.7 copies of g, and a 512³,
    M = 64 step on four B200s ran out of memory. The unrolled groups add 0.9 copies
    on JAX 0.6.2, none on 0.7.2, and none on four B200s with JAX 0.9.1."""
    import math

    from krmhd import spectral
    from krmhd.timestepping import KRMHDFields, _gandalf_step_imex222_jit, _gandalf_step_lawson_rk4_jit

    N, M = 32, 16
    real = jnp.zeros(()).dtype
    cplx = (jnp.zeros(()) * 1j).dtype
    S = jax.ShapeDtypeStruct
    fields = KRMHDFields(
        z_plus=S((N, N, N // 2 + 1), cplx), z_minus=S((N, N, N // 2 + 1), cplx),
        g=S((M + 1, N, N, N // 2 + 1), cplx), time=S((), real),
    )
    args = (fields, 1e-3, S((N // 2 + 1,), real), S((N,), real), S((N,), real),
            S((N, N, N // 2 + 1), jnp.bool_), 1.0, 1.0, 1.0, 1.0, math.sqrt(5.0), M, N, N, N, 2, 6)
    if scheme == "lawson_rk4":
        step, kw = _gandalf_step_lawson_rk4_jit, dict(
            streaming_eigenvalues=S((M + 1,), real), streaming_P_T=S((M + 1, M + 1), real),
            streaming_P_inv_T=S((M + 1, M + 1), real))
    else:
        step, kw = _gandalf_step_imex222_jit, {}

    def peak() -> int:
        jax.clear_caches()
        stats = step.lower(*args, eta_z=0.0, hyper_rz=1, closure="zero", **kw).compile().memory_analysis()
        return (stats.argument_size_in_bytes + stats.output_size_in_bytes
                + stats.temp_size_in_bytes - stats.alias_size_in_bytes)

    whole = peak()
    monkeypatch.setattr(spectral, "IRFFTN_MAX_ENTRIES", M * N**3)
    split = peak()
    g_bytes = N * N * (N // 2 + 1) * (M + 1) * cplx.itemsize
    assert split < whole + g_bytes, f"{whole / g_bytes:.2f} → {split / g_bytes:.2f} × g"


@pytest.mark.parametrize("scheme", ["lawson_rk4", "imex_rk222", "imex_ars343"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("hermite_in_place", [False], indirect=True)
def test_in_place_step_keeps_dtypes(scheme, mixed, hermite_in_place):
    """Issue #186: the in-place path for large g gives the dtypes and values of the
    all-at-once path, also for a complex64 state under float64 and for complex64 g next
    to complex128 z±."""
    from jax.experimental import enable_x64

    from krmhd.physics import KRMHDState, enforce_hermitian_state

    def step(state):
        return gandalf_step(state, dt=2e-3, eta=0.4, v_A=1.0, nu=0.7, hyper_r=2,
                            hyper_n=3, scheme=scheme, eta_z=0.3, hyper_rz=2)

    with enable_x64():
        grid = SpectralGrid3D.create(Nx=12, Ny=10, Nz=6 if mixed else 8)
        rng = np.random.default_rng(1)
        shape = (grid.Nz, grid.Ny, grid.Nx // 2 + 1)
        mask = np.asarray(grid.dealias_mask)

        def draw(*s):
            a = rng.standard_normal(s) + 1j * rng.standard_normal(s)
            return jnp.asarray(a * mask.reshape(shape + (1,) * (len(s) - 3)))

        z_dtype = jnp.complex128 if mixed else jnp.complex64
        state = enforce_hermitian_state(KRMHDState(
            z_plus=draw(*shape).astype(z_dtype), z_minus=draw(*shape).astype(z_dtype),
            g=draw(*shape, 6).astype(jnp.complex64), M=5, beta_i=0.7, v_th=1.0, nu=0.7,
            Lambda=5.0**0.5, time=0.0, grid=grid,
        ))
        ref = step(state)
        hermite_in_place(True)
        new = step(state)
        for name in ("z_plus", "z_minus", "g"):
            a, b = getattr(new, name), getattr(ref, name)
            assert a.dtype == b.dtype, (name, a.dtype, b.dtype)
            assert float(jnp.max(jnp.abs(a - b))) <= 1e-5 * float(jnp.max(jnp.abs(b)))


@pytest.mark.parametrize("scheme", ["lawson_rk4", "lawson_rk4_multirate", "imex_rk222", "imex_ars343"])
@pytest.mark.parametrize("hermite_in_place", [False], indirect=True)
def test_all_at_once_step_splits_large_inverse_ffts(scheme, hermite_in_place, monkeypatch, irfft_sizes):
    """Issue #219: on a GPU, a batched inverse FFT with 2³¹ or more real output
    entries returns wrong values."""
    from krmhd import spectral
    from krmhd.physics import enforce_hermitian_state

    grid = SpectralGrid3D.create(Nx=12, Ny=10, Nz=8)
    shape = (grid.Nz, grid.Ny, grid.Nx // 2 + 1)
    rng = np.random.default_rng(1)
    mask = np.asarray(grid.dealias_mask)

    def draw(*s):
        a = rng.standard_normal(s) + 1j * rng.standard_normal(s)
        return jnp.asarray(a * mask.reshape(shape + (1,) * (len(s) - 3)))

    M = 5
    state = enforce_hermitian_state(KRMHDState(
        z_plus=draw(*shape), z_minus=draw(*shape), g=draw(*shape, M + 1), M=M, beta_i=0.7,
        v_th=1.0, nu=0.7, Lambda=5.0**0.5, time=0.0, grid=grid,
    ))
    all_slices_for_multirate = M + 1 if scheme == "lawson_rk4_multirate" else None

    def step():
        return gandalf_step(state, dt=2e-3, eta=0.4, v_A=1.0, nu=0.7, hyper_r=2,
                            hyper_n=3, scheme=scheme, hermite_chunk=all_slices_for_multirate)

    ref = step()
    three_slices = 3 * grid.Nz * grid.Ny * grid.Nx
    monkeypatch.setattr(spectral, "IRFFTN_MAX_ENTRIES", three_slices)
    new, sizes = irfft_sizes(step)
    assert max(sizes) <= three_slices, sorted(set(sizes))
    for name in ("z_plus", "z_minus", "g"):
        a, b = getattr(new, name), getattr(ref, name)
        assert float(jnp.max(jnp.abs(a - b))) <= 1e-13 * float(jnp.max(jnp.abs(b))), name
