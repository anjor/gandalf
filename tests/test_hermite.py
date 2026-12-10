"""
Comprehensive test suite for Hermite polynomial basis functions.

Tests cover:
1. Hermite polynomial recurrence relations
2. Orthogonality with Maxwellian weight: ∫ H_m·H_n·F_0 dv = δ_{mn}·2^m·m!
3. Normalization constants
4. Edge cases and numerical stability

All tests use high-resolution velocity grids for accurate integration.
"""

import pytest
import jax
import jax.numpy as jnp
import jax.scipy as jsp

from krmhd.hermite import (
    hermite_polynomial,
    hermite_normalization,
    hermite_basis_function,
)


# Test fixtures
@pytest.fixture
def velocity_grid_fine():
    """Fine velocity grid for accurate integration: [-10, 10] with 2001 points."""
    return jnp.linspace(-10.0, 10.0, 2001)


@pytest.fixture
def velocity_grid_standard():
    """Standard velocity grid: [-10, 10] with 1000 points."""
    return jnp.linspace(-10.0, 10.0, 1000)


@pytest.fixture
def thermal_velocity():
    """Standard thermal velocity."""
    return 1.0


# ============================================================================
# Test: Hermite Polynomial Recurrence Relations
# ============================================================================


def test_hermite_base_cases():
    """Test H_0(v) = 1 and H_1(v) = 2v."""
    v = jnp.array([-2.0, -1.0, 0.0, 1.0, 2.0])

    H_0 = hermite_polynomial(0, v)
    assert jnp.allclose(H_0, jnp.ones_like(v)), "H_0 should be all ones"

    H_1 = hermite_polynomial(1, v)
    assert jnp.allclose(H_1, 2.0 * v), "H_1 should equal 2v"


def test_hermite_recurrence_relation():
    """Verify H_{m+1} = 2v·H_m - 2m·H_{m-1} explicitly."""
    v = jnp.linspace(-3.0, 3.0, 50)

    eps = float(jnp.finfo(v.dtype).eps)

    for m in range(1, 10):
        H_m_minus_1 = hermite_polynomial(m - 1, v)
        H_m = hermite_polynomial(m, v)
        H_m_plus_1_computed = hermite_polynomial(m + 1, v)

        # Apply recurrence relation
        H_m_plus_1_recurrence = 2.0 * v * H_m - 2.0 * m * H_m_minus_1

        # Both sides are independent floating-point evaluations of the *same*
        # ill-conditioned expression: near a root of H_{m+1} the two terms
        # 2v*H_m and 2m*H_{m-1} cancel almost completely, so the absolute
        # uncertainty is set by the size of the terms being subtracted, not by
        # the size of the result.  An absolute atol is therefore meaningless.
        # On v in [-3, 3] those terms reach ~6.7e3 at m=4, so any float32
        # evaluation carries ~eps*6.7e3 = 8e-4 of absolute noise (verified
        # against a float64 reference), i.e. 800x the old atol=1e-6.  The old
        # assertion passed on macOS only because XLA happened to contract both
        # sides into the same FMA sequence; the x86-64 jaxlib build contracts
        # them differently, so Linux CI saw the (equally valid) difference.
        #
        # Scale the tolerance by the cancellation magnitude instead.  The factor
        # 32 covers the accumulated round-off of both evaluations (each a few
        # eps*scale) with ~5x headroom, while a genuine error in the recurrence
        # coefficients would show up at O(max|H_{m+1}|) -- larger than this
        # tolerance by 5 orders of magnitude at every m tested here.
        cancellation_scale = float(
            jnp.max(jnp.abs(2.0 * v * H_m) + jnp.abs(2.0 * m * H_m_minus_1))
        )
        tol = 32.0 * eps * cancellation_scale
        max_deviation = float(
            jnp.max(jnp.abs(H_m_plus_1_computed - H_m_plus_1_recurrence))
        )

        assert max_deviation <= tol, (
            f"Recurrence relation failed for m={m}: max deviation "
            f"{max_deviation:.3e} exceeds tolerance {tol:.3e} "
            f"(cancellation scale {cancellation_scale:.3e}, "
            f"max|H_{m + 1}| = {float(jnp.max(jnp.abs(H_m_plus_1_computed))):.3e})"
        )


def test_hermite_known_values():
    """Test against known Hermite polynomial values."""
    v = jnp.array([0.0, 1.0, -1.0])

    # H_2(v) = 4v² - 2
    H_2 = hermite_polynomial(2, v)
    expected_H_2 = 4.0 * v**2 - 2.0
    assert jnp.allclose(H_2, expected_H_2), "H_2 incorrect"

    # H_3(v) = 8v³ - 12v
    H_3 = hermite_polynomial(3, v)
    expected_H_3 = 8.0 * v**3 - 12.0 * v
    assert jnp.allclose(H_3, expected_H_3), "H_3 incorrect"

    # H_4(v) = 16v⁴ - 48v² + 12
    H_4 = hermite_polynomial(4, v)
    expected_H_4 = 16.0 * v**4 - 48.0 * v**2 + 12.0
    assert jnp.allclose(H_4, expected_H_4), "H_4 incorrect"


def test_hermite_negative_order_raises():
    """Ensure negative orders raise ValueError."""
    v = jnp.array([0.0, 1.0])

    with pytest.raises(ValueError, match="Hermite order must be non-negative"):
        hermite_polynomial(-1, v)


# ============================================================================
# Test: Normalization Constants
# ============================================================================


def test_hermite_normalization_values():
    """Check normalization constants 1/√(2^m · m! · √π)."""
    # N_m = 1 / √(2^m · m! · √π)
    pi_fourth = jnp.sqrt(jnp.sqrt(jnp.pi))

    assert jnp.isclose(
        hermite_normalization(0), 1.0 / pi_fourth, rtol=1e-6
    ), f"N_0 should be 1/π^(1/4) ≈ 0.751"

    assert jnp.isclose(
        hermite_normalization(1), 1.0 / (jnp.sqrt(2.0) * pi_fourth), rtol=1e-6
    ), f"N_1 should be 1/(√2·π^(1/4)) ≈ 0.531"

    assert jnp.isclose(
        hermite_normalization(2), 1.0 / (jnp.sqrt(8.0) * pi_fourth), rtol=1e-6
    ), f"N_2 should be 1/(√8·π^(1/4)) ≈ 0.266"

    assert jnp.isclose(
        hermite_normalization(3), 1.0 / (jnp.sqrt(48.0) * pi_fourth), rtol=1e-6
    ), f"N_3 should be 1/(√48·π^(1/4)) ≈ 0.108"


def test_hermite_normalization_scaling():
    """Verify normalization decreases with m."""
    norms = [hermite_normalization(m) for m in range(10)]

    # Should be monotonically decreasing
    for i in range(len(norms) - 1):
        assert norms[i] > norms[i + 1], f"Normalization not decreasing at m={i}"


# ============================================================================
# Test: Basis Functions with Maxwellian Weight
# ============================================================================


def test_hermite_basis_normalization(velocity_grid_fine):
    """Test that basis functions integrate to correct normalization."""
    v = velocity_grid_fine
    v_th = 1.0

    # ψ_0 should have norm 1: ∫ ψ_0² dv = 1
    psi_0 = hermite_basis_function(0, v, v_th)
    norm_sq_0 = jnp.trapezoid(psi_0**2, v)
    assert jnp.isclose(
        norm_sq_0, 1.0, rtol=1e-3
    ), f"||ψ_0||² = {norm_sq_0}, expected 1.0"

    # ψ_0 integrates to ∫ ψ_0 dv = √2 · π^(1/4)
    # Because ∫ exp(-v²/(2v_th²)) dv = √(2πv_th²)
    # And ψ_0 = N_0 · exp(-v²/(2v_th²)) where N_0 = 1/(π^(1/4)·√v_th)
    # So ∫ ψ_0 = √(2πv_th²) / (π^(1/4)·√v_th) = √2 · π^(1/4)
    integral_0 = jnp.trapezoid(psi_0, v)
    expected_int_0 = jnp.sqrt(2.0) * jnp.sqrt(jnp.sqrt(jnp.pi))
    assert jnp.isclose(
        integral_0, expected_int_0, rtol=1e-3
    ), f"∫ ψ_0 dv = {integral_0}, expected {expected_int_0}"

    # Odd basis functions should integrate to 0 (H_m is odd function)
    for m in [1, 3, 5]:
        psi_m = hermite_basis_function(m, v, v_th)
        integral_m = jnp.trapezoid(psi_m, v)
        assert jnp.isclose(
            integral_m, 0.0, atol=1e-5
        ), f"∫ ψ_{m} dv = {integral_m}, expected 0 (odd function)"


def test_hermite_basis_orthonormality(velocity_grid_fine):
    """Test ∫ ψ_m · ψ_n dv = δ_{mn}."""
    v = velocity_grid_fine
    v_th = 1.0
    M_max = 5

    for m in range(M_max + 1):
        psi_m = hermite_basis_function(m, v, v_th)
        for n in range(M_max + 1):
            psi_n = hermite_basis_function(n, v, v_th)

            integral = jnp.trapezoid(psi_m * psi_n, v)

            if m == n:
                expected = 1.0
            else:
                expected = 0.0

            assert jnp.isclose(integral, expected, atol=1e-5), (
                f"Basis orthonormality failed for m={m}, n={n}:\n"
                f"  Computed: {integral}\n"
                f"  Expected: {expected}"
            )


# ============================================================================
# Test: Edge Cases and Numerical Stability
# ============================================================================


def test_hermite_large_order():
    """Test Hermite polynomials remain stable at high orders."""
    v = jnp.array([0.0, 0.5, 1.0])

    # Should compute without overflow for reasonable orders
    for m in [10, 15, 20]:
        H_m = hermite_polynomial(m, v)
        assert jnp.all(jnp.isfinite(H_m)), f"H_{m} contains non-finite values"


def test_hermite_extreme_velocities():
    """Test behavior at large |v| values."""
    v_extreme = jnp.array([-50.0, -10.0, 0.0, 10.0, 50.0])

    # Should compute without overflow
    for m in range(5):
        H_m = hermite_polynomial(m, v_extreme)
        assert jnp.all(jnp.isfinite(H_m)), f"H_{m} fails at extreme velocities"


def test_zero_velocity():
    """Test all functions handle v=0 correctly."""
    v = jnp.array([0.0])
    v_th = 1.0

    # Hermite polynomials at v=0
    for m in range(10):
        H_m = hermite_polynomial(m, v)
        assert jnp.isfinite(H_m[0]), f"H_{m}(0) not finite"

    # Basis function at v=0
    psi_0 = hermite_basis_function(0, v, v_th)
    assert jnp.isfinite(psi_0[0]), "ψ_0(0) not finite"


# ============================================================================
# Test: JIT Compilation
# ============================================================================


def test_jit_compilation():
    """Verify all functions are JIT-compatible."""
    v = jnp.linspace(-5.0, 5.0, 100)
    v_th = 1.0

    # Test each function can be JIT-compiled and executed
    try:
        _ = jax.jit(hermite_polynomial, static_argnames=['m'])(5, v)
        _ = jax.jit(hermite_normalization)(5)
        _ = jax.jit(hermite_basis_function, static_argnames=['m'])(5, v, v_th)
    except Exception as e:
        pytest.fail(f"JIT compilation failed: {e}")


# ============================================================================
# Test: Streaming Matrix and Eigensystem
# ============================================================================


class TestStreamingMatrix:
    """Test Hermite streaming matrix construction and eigendecomposition."""

    def test_editing_the_returned_matrix_cannot_change_later_calls(self):
        from krmhd.hermite import compute_streaming_matrix

        T = compute_streaming_matrix(4, 2.0)
        try:
            T[0, 1] = 99.0
        except ValueError:
            pass
        assert compute_streaming_matrix(4, 2.0)[0, 1] == 0.5 ** 0.5

    def test_streaming_matrix_shape(self):
        """Streaming matrix should be (M+1) x (M+1)."""
        from krmhd.hermite import compute_streaming_matrix
        for M in [2, 5, 10, 20]:
            T = compute_streaming_matrix(M)
            assert T.shape == (M + 1, M + 1)

    def test_streaming_matrix_elements(self):
        """Verify specific matrix elements match Hermite recurrence."""
        import numpy as np
        from krmhd.hermite import compute_streaming_matrix

        M = 5
        T = np.array(compute_streaming_matrix(M, Lambda=1.0))

        # T[0,1] = sqrt(1/2)
        assert np.isclose(T[0, 1], np.sqrt(0.5))
        # T[1,0] = (1 - 1/Lambda) / sqrt(2) = 0 for Lambda=1
        assert np.isclose(T[1, 0], 0.0)
        # T[1,2] = sqrt(2/2) = 1
        assert np.isclose(T[1, 2], 1.0)
        # T[2,1] = sqrt(2/2) = 1
        assert np.isclose(T[2, 1], 1.0)
        # T[2,3] = sqrt(3/2)
        assert np.isclose(T[2, 3], np.sqrt(1.5))
        # T[3,2] = sqrt(3/2)
        assert np.isclose(T[3, 2], np.sqrt(1.5))
        # Off-tridiagonal elements should be zero
        assert T[0, 2] == 0.0
        assert T[3, 5] == 0.0

    def test_streaming_matrix_symmetric_for_large_lambda(self):
        """T should be symmetric when Lambda -> infinity (no kinetic correction)."""
        import numpy as np
        from krmhd.hermite import compute_streaming_matrix

        T = np.array(compute_streaming_matrix(10, Lambda=1e10))
        assert np.allclose(T, T.T, atol=1e-8)

    def test_streaming_matrix_asymmetric_for_lambda_1(self):
        """T should be asymmetric when Lambda = 1 (T[1,0] = 0 != T[0,1])."""
        import numpy as np
        from krmhd.hermite import compute_streaming_matrix

        T = np.array(compute_streaming_matrix(5, Lambda=1.0))
        # T[0,1] = sqrt(1/2) != T[1,0] = 0
        assert not np.isclose(T[0, 1], T[1, 0])

    def test_eigensystem_reconstruction(self):
        """P @ diag(eigenvalues) @ P_inv should reconstruct T."""
        import numpy as np
        from krmhd.hermite import compute_streaming_matrix, compute_streaming_eigensystem

        for M in [2, 5, 10, 20]:
            for Lambda in [1.0, 2.0, 1e10]:
                if Lambda == 1.0 and M % 2:
                    # T is defective: no P exists (Issue #192)
                    with pytest.raises(ValueError, match="defective"):
                        compute_streaming_eigensystem(M, Lambda)
                    continue
                T = np.array(compute_streaming_matrix(M, Lambda))
                _, eigenvalues, P, P_inv = compute_streaming_eigensystem(M, Lambda)
                eigenvalues = np.array(eigenvalues)
                P = np.array(P)
                P_inv = np.array(P_inv)

                T_reconstructed = P @ np.diag(eigenvalues) @ P_inv
                assert np.allclose(T_reconstructed, T, atol=1e-6), \
                    f"Eigensystem reconstruction failed for M={M}, Lambda={Lambda}"

    @pytest.mark.parametrize("Lambda", [1e6, 1e12, float("inf")])
    def test_eigensystem_reconstructs_T_to_round_off_at_large_lambda(self, Lambda):
        import numpy as np
        from jax.experimental import enable_x64
        from krmhd.hermite import compute_streaming_matrix, compute_streaming_eigensystem

        T = compute_streaming_matrix(10, Lambda)
        with enable_x64():
            _, eigenvalues, P, P_inv = (np.asarray(a) for a in compute_streaming_eigensystem(10, Lambda))

        np.testing.assert_allclose(P @ np.diag(eigenvalues) @ P_inv, T, rtol=0, atol=1e-14)

    def test_eigenvalues_real_for_symmetric_case(self):
        """Eigenvalues should be real when T is symmetric (Lambda -> inf)."""
        import numpy as np
        from krmhd.hermite import compute_streaming_eigensystem

        _, eigenvalues, _, _ = compute_streaming_eigensystem(10, Lambda=1e10)
        assert np.allclose(np.imag(eigenvalues), 0.0, atol=1e-10)

    def test_eigenvalues_real_for_physical_lambda(self):
        """Eigenvalues should be real for Lambda >= 1.

        For Lambda=1 (default), T[1,0]=0 making T block-diagonal with real eigenvalues.
        For Lambda>1, the asymmetry is mild enough that eigenvalues remain real.
        For Lambda<1, complex eigenvalues can appear (known limitation).
        Lambda=1 with odd M is defective and raises (Issue #192).
        """
        import numpy as np
        from krmhd.hermite import compute_streaming_eigensystem

        for Lambda in [1.0, 2.0, 5.0, 10.0]:
            for M in [2, 5, 10, 20]:
                if Lambda == 1.0 and M % 2:
                    continue
                _, eigenvalues, _, _ = compute_streaming_eigensystem(M, Lambda)
                assert np.allclose(np.imag(eigenvalues), 0.0, atol=1e-8), \
                    f"Complex eigenvalues for M={M}, Lambda={Lambda}: {eigenvalues}"

    def test_eigenvalue_magnitude_scales_with_sqrt_M(self):
        """Max eigenvalue should scale as ~sqrt(2M) for large M."""
        import numpy as np
        from krmhd.hermite import compute_streaming_eigensystem

        for M in [10, 20, 50]:
            _, eigenvalues, _, _ = compute_streaming_eigensystem(M, Lambda=1e10)
            max_eval = np.max(np.abs(eigenvalues))
            expected = np.sqrt(2 * M)
            # Should be within 20% of sqrt(2M)
            assert 0.8 * expected < max_eval < 1.2 * expected, \
                f"M={M}: max eigenvalue {max_eval} not near sqrt(2M)={expected}"


    def test_lambda_less_than_one_raises(self):
        """Lambda < 1 should raise ValueError due to complex eigenvalues."""
        from krmhd.hermite import compute_streaming_eigensystem

        with pytest.raises(ValueError, match="complex eigenvalues"):
            compute_streaming_eigensystem(5, Lambda=0.5)

    @pytest.mark.parametrize("x64_first", [False, True])
    def test_eigensystem_in_precision_of_each_call(self, x64_first):
        """Issue #194: the cache does not hand a later call the precision of the first one."""
        import numpy as np
        from jax.experimental import enable_x64
        from krmhd.hermite import compute_streaming_eigensystem

        args = (7, 2.5 if x64_first else 3.5, "zero")  # a key of its own: first call in this test

        def under_x64():
            with enable_x64():
                return compute_streaming_eigensystem(*args)

        if x64_first:
            arrays64, arrays32 = under_x64(), compute_streaming_eigensystem(*args)
        else:
            arrays32 = compute_streaming_eigensystem(*args)
            arrays64 = under_x64()
        assert all(a.dtype == jnp.float32 for a in arrays32)
        assert all(a.dtype == jnp.float64 for a in arrays64)
        np.testing.assert_allclose(np.asarray(arrays32[2]), np.asarray(arrays64[2]), atol=1e-6)


class TestIMEXOperator:
    """Tests for the IMEX implicit operator helpers (Issues #137, #187)."""

    def test_damping_diag_conservation_mask(self):
        """_damping_diag zeros out m=0,1 (conserves particle number, momentum)."""
        from krmhd.hermite import _damping_diag

        D = _damping_diag(M=10, hyper_n=3)
        assert D.shape == (11,)
        assert D[0] == 0.0
        assert D[1] == 0.0
        # m>=2 entries are negative (damping)
        assert all(D[2:] < 0.0)

    def test_damping_diag_normalization(self):
        """_damping_diag at m=M returns -1 (normalized damping rate)."""
        from krmhd.hermite import _damping_diag

        for M in [4, 32, 128]:
            for n in [1, 2, 3, 4, 6]:
                D = _damping_diag(M, n)
                assert D[M] == pytest.approx(-1.0, abs=1e-14)

    def test_damping_diag_power_law(self):
        """_damping_diag follows (m/M)^hyper_n for m>=2."""
        import numpy as np
        from krmhd.hermite import _damping_diag

        M, n = 8, 2
        D = _damping_diag(M, n)
        for m in range(2, M + 1):
            assert D[m] == pytest.approx(-((m / M) ** n), abs=1e-14)

    # (I - γ·dt·L) and L built densely from T and D, independently of the
    # tridiagonal code under test.
    @staticmethod
    def _dense_L(kz, beta_i, nu, M, Lambda, hyper_n, closure):
        import numpy as np
        from krmhd.hermite import compute_streaming_matrix, _damping_diag

        T = compute_streaming_matrix(M, Lambda, closure)
        D = np.diag(nu * _damping_diag(M, hyper_n))
        return -1j * np.sqrt(beta_i) * np.asarray(kz)[:, None, None] * T + D

    @staticmethod
    def _random_rhs(shape, seed):
        import numpy as np

        rng = np.random.default_rng(seed)
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    @pytest.mark.parametrize("closure", ["zero", "symmetric"])
    @pytest.mark.parametrize("Lambda", [1.0, 5.0**0.5, 39.1, -(5.0**0.5), 0.5])
    @pytest.mark.parametrize("M", [0, 1, 2, 3, 8, 128])
    @pytest.mark.parametrize("hermite_in_place", [False, True], indirect=True)
    def test_imex_solve_matches_dense_solve(self, closure, Lambda, M, hermite_in_place):
        """imex_solve equals a dense solve of (I - γ·dt·L) to float64 round-off.

        a = γ·dt·√β·k_z reaches 41. Λ = 0.5 lies in the range where a
        top-down elimination meets a zero pivot at a² = 2Λ/(1-Λ) = 2, and the
        k_z grid below hits a = √2 exactly. Both paths: all at once and one
        k_z plane at a time, as for large g (Issue #186).
        """
        import numpy as np
        from jax.experimental import enable_x64
        from krmhd.hermite import imex_factor, imex_solve

        if closure == "symmetric" and M < 2:
            pytest.skip("symmetric closure needs M >= 2")
        if M == 1 and 0.0 < Lambda < 1.0:
            pytest.skip("for M = 1 the a = √2 point makes A itself singular")
        gamma, dt, beta_i = 0.29, 0.5, 2.0
        a_sqrt2 = np.sqrt(2.0) / (gamma * dt * np.sqrt(beta_i))
        kz_np = np.array([0.0, a_sqrt2, -1.0, 3.7, 200.0])
        rhs_np = self._random_rhs((M + 1, kz_np.size, 3, 2), seed=M)
        for nu, hyper_n in [(0.0, 2), (1.3, 3)] if M >= 2 else [(0.0, 2)]:
            A = np.eye(M + 1) - gamma * dt * self._dense_L(
                kz_np, beta_i, nu, M, Lambda, hyper_n, closure
            )
            expected = np.einsum("zyxm->mzyx", np.linalg.solve(
                A[:, None, None], np.einsum("mzyx->zyxm", rhs_np)[..., None]
            )[..., 0])
            with enable_x64():
                factor = imex_factor(
                    jnp.asarray(kz_np), dt, gamma, beta_i, nu, Lambda, M, hyper_n, closure
                )
                x = np.asarray(imex_solve(factor, jnp.asarray(rhs_np)))
                x_d, d = map(np.asarray, imex_solve(factor, jnp.asarray(rhs_np), difference=True))
            err = np.abs(x - expected).max() / np.abs(expected).max()
            assert err < 1e-12, f"nu={nu}: relative error {err:.2e}"
            np.testing.assert_array_equal(x_d, x)
            np.testing.assert_array_equal(d, x - rhs_np)

    def test_imex_solve_complex64_residual(self):
        """In complex64 the residual |A·x - rhs| stays at float32 round-off."""
        import numpy as np
        from krmhd.hermite import imex_factor, imex_solve

        M, gamma, dt = 32, 0.29, 0.05
        kz_np = np.linspace(-40.0, 40.0, 5)
        rhs = jnp.asarray(self._random_rhs((M + 1, 5, 3, 3), seed=42), jnp.complex64)
        factor = imex_factor(jnp.asarray(kz_np, jnp.float32), dt, gamma, 1.0, 1.5, 1.0, M, 2)
        x = imex_solve(factor, rhs)
        assert x.dtype == jnp.complex64
        A = np.eye(M + 1) - gamma * dt * self._dense_L(kz_np, 1.0, 1.5, M, 1.0, 2, "zero")
        residual = np.einsum("zij,jzyx->izyx", A, np.asarray(x, np.complex128)) - np.asarray(rhs)
        assert np.abs(residual).max() < 5e-6

    @pytest.mark.parametrize("closure", ["zero", "symmetric"])
    @pytest.mark.parametrize("Lambda", [1.0, 5.0**0.5, -(5.0**0.5), 0.5])
    def test_apply_implicit_operator_matches_dense(self, closure, Lambda):
        """apply_implicit_operator(g) equals the dense L·g, with L = -i√β k_z T + ν D."""
        import numpy as np
        from jax.experimental import enable_x64
        from krmhd.hermite import apply_implicit_operator

        M, beta_i, nu, hyper_n = 6, 2.0, 2.5, 3
        kz_np = np.array([0.0, 1.0, -2.5])
        g_np = self._random_rhs((M + 1, 3, 2, 2), seed=3)
        expected = np.einsum(
            "zij,jzyx->izyx",
            self._dense_L(kz_np, beta_i, nu, M, Lambda, hyper_n, closure),
            g_np,
        )
        with enable_x64():
            L_g = apply_implicit_operator(
                jnp.asarray(g_np), jnp.asarray(kz_np), beta_i, nu, Lambda, M, hyper_n, closure
            )
        np.testing.assert_allclose(np.asarray(L_g), expected, rtol=0, atol=1e-13)

    def test_imex_factor_takes_traced_dt(self):
        """imex_factor runs under jit with dt (and Λ) traced, as a fori_loop step needs."""
        import numpy as np
        from krmhd.hermite import imex_factor, imex_solve

        M = 8
        kz = jnp.asarray([0.0, 2.0, -5.0], jnp.float32)
        rhs = jnp.asarray(self._random_rhs((M + 1, 3, 2, 2), seed=5), jnp.complex64)

        @jax.jit
        def solve(dt, Lambda):
            return imex_solve(imex_factor(kz, dt, 0.29, 1.0, 0.5, Lambda, M, 2), rhs)

        for dt in (0.01, 0.2):
            eager = imex_solve(imex_factor(kz, dt, 0.29, 1.0, 0.5, 3.0, M, 2), rhs)
            np.testing.assert_allclose(solve(dt, 3.0), eager, rtol=1e-6, atol=1e-6)

    def test_imex_solve_preserves_m0_m1_at_zero_streaming(self):
        """At kz=0, (I - dt*gamma*L) is identity on m=0,1; they pass through."""
        import numpy as np
        from krmhd.hermite import imex_factor, imex_solve

        Nz, Ny, Nxh, M = 1, 2, 2, 4
        dt = 0.1
        gamma = (2.0 - np.sqrt(2.0)) / 2.0

        factor = imex_factor(jnp.array([0.0]), dt, gamma, 1.0, 10.0, 1.0, M, 2)

        rng = np.random.default_rng(7)
        rhs_np = (rng.standard_normal((M + 1, Nz, Ny, Nxh))
                  + 1j * rng.standard_normal((M + 1, Nz, Ny, Nxh))).astype(np.complex64)
        rhs = jnp.asarray(rhs_np)
        x = imex_solve(factor, rhs)
        # m=0 and m=1 slices unchanged to roundoff
        assert jnp.allclose(x[0], rhs[0], atol=1e-6)
        assert jnp.allclose(x[1], rhs[1], atol=1e-6)


if __name__ == "__main__":
    # Allow running tests directly
    pytest.main([__file__, "-v"])


class TestAdvanceInPlace:
    """hermite.advance_in_place: in place only when the all-at-once step does not fit (Issue #186)."""

    class _Device:
        def __init__(self, platform, bytes_limit=None):
            self.platform = platform
            self._stats = None if bytes_limit is None else {"bytes_limit": bytes_limit}

        def memory_stats(self):
            return self._stats

    def _with_device(self, monkeypatch, device):
        from krmhd import hermite

        monkeypatch.setattr(hermite.jax, "local_devices", lambda: [device])
        return hermite

    def test_gpu_keeps_g_all_at_once_while_it_fits(self, monkeypatch):
        """On an 80 GB GPU, imex_rk222's 128³, M = 128 g (2.2 GiB) stays all at once,
        where in place is 4 times slower; 256³, M = 64 (8.2 GiB) goes in place."""
        hermite = self._with_device(monkeypatch, self._Device("gpu", 60 * 2**30))
        small = jax.ShapeDtypeStruct((128, 128, 65, 129), jnp.complex128)
        large = jax.ShapeDtypeStruct((256, 256, 129, 65), jnp.complex128)
        assert not hermite.advance_in_place(small)
        assert hermite.advance_in_place(large)
        # complex64 halves the bytes: 14 × 4.1 GiB fits 60 GiB
        assert not hermite.advance_in_place(jax.ShapeDtypeStruct(large.shape, jnp.complex64))

    def test_extra_bytes_count_against_the_limit(self, monkeypatch):
        hermite = self._with_device(monkeypatch, self._Device("gpu", 15 * 2**30))
        share = jax.ShapeDtypeStruct((2**26,), jnp.complex128)
        assert not hermite.advance_in_place(share)
        assert hermite.advance_in_place(share, extra_bytes=2 * 2**30)

    def test_cpu_goes_in_place_above_2_to_the_26_entries(self, monkeypatch):
        hermite = self._with_device(monkeypatch, self._Device("cpu"))
        assert not hermite.advance_in_place(jax.ShapeDtypeStruct((2**26,), jnp.complex128))
        assert hermite.advance_in_place(jax.ShapeDtypeStruct((2**26 + 1,), jnp.complex128))

    def test_device_without_memory_stats_uses_the_entry_rule(self, monkeypatch):
        hermite = self._with_device(monkeypatch, self._Device("gpu"))
        assert hermite.advance_in_place(jax.ShapeDtypeStruct((2**26 + 1,), jnp.complex128))

    @pytest.mark.parametrize("hermite_in_place, expected", [(True, True), (False, False)],
                             indirect=["hermite_in_place"])
    def test_an_entry_count_forces_the_path_on_any_device(self, monkeypatch, hermite_in_place, expected):
        hermite = self._with_device(monkeypatch, self._Device("gpu", 60 * 2**30 if expected else 2**10))
        g = jnp.zeros((4, 4, 3, 9), jnp.complex64)
        assert hermite.advance_in_place(g) is expected
        monkeypatch.setattr(hermite, "HERMITE_IN_PLACE_ENTRIES", None)
        assert hermite.advance_in_place(g) is not expected
