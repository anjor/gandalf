"""Parameter checks and suggestions that catch common instabilities before a run.

Overflow safety (η·dt, ν·dt < 50), the CFL condition and forcing stability
(Issue #82). See docs/ISSUE82_SUMMARY.md and docs/recommended_parameters.md.
Grid spacings assume a unit box.
"""

from dataclasses import dataclass
from typing import Optional, Dict, List
import warnings

import jax.numpy as jnp


OVERFLOW_SAFETY_THRESHOLD = 50.0  # η·dt and ν·dt
WARNING_THRESHOLD_RATIO = 0.8
INJECTION_DISSIPATION_RATIO_LIMIT = 10.0
DEFAULT_CFL_LIMIT = 1.0
CFL_WARNING_RATIO = 0.8

# Largest forcing amplitude at 128³ and 256³ (Issue #82)
HIGH_RES_AMPLITUDE_LIMIT_128 = 0.4
HIGH_RES_AMPLITUDE_LIMIT_256 = 0.3


@dataclass
class ValidationResult:
    """Result of parameter validation."""

    valid: bool
    warnings: List[str]
    errors: List[str]
    suggestions: List[str]

    def print_report(self):
        if self.valid and not self.warnings:
            print("✓ All parameters valid")
            return

        if self.errors:
            print("\n❌ ERRORS (must fix):")
            for err in self.errors:
                print(f"  • {err}")

        if self.warnings:
            print("\n⚠️  WARNINGS (recommended fixes):")
            for warn in self.warnings:
                print(f"  • {warn}")

        if self.suggestions:
            print("\n💡 SUGGESTIONS:")
            for sug in self.suggestions:
                print(f"  • {sug}")


def validate_overflow_safety(
    eta: float,
    dt: float,
    nu: Optional[float] = None,
    hyper_r: int = 1,
    hyper_n: int = 1,
    threshold: float = OVERFLOW_SAFETY_THRESHOLD
) -> ValidationResult:
    """Check η·dt < threshold and ν·dt < threshold (default 50) for the dissipation factors.

    With the normalized operators exp(-η·(k⊥²/k⊥²_max)^r·dt) and
    exp(-ν·(m/M)^n·dt) the bound is independent of resolution and hyper-order
    (original GANDALF damping_kernel.cu:50, timestep.cu:111). Warns above 80% of
    it. Overflow safety does not imply stability for r, n > 2 (Issue #82).
    """
    errors = []
    warnings_list = []
    suggestions = []

    eta_dt = eta * dt
    if eta_dt >= threshold:
        errors.append(
            f"Resistivity overflow: η·dt = {eta_dt:.2f} ≥ {threshold} "
            f"(CRITICAL: will cause exponential overflow)"
        )
        suggestions.append(
            f"Reduce η to < {threshold/dt:.4f} or reduce dt to < {threshold/eta:.4f}"
        )
    elif eta_dt > WARNING_THRESHOLD_RATIO * threshold:
        warnings_list.append(
            f"Resistivity near overflow: η·dt = {eta_dt:.2f} > {WARNING_THRESHOLD_RATIO*threshold:.1f} "
            f"(close to safety limit)"
        )
        suggestions.append(f"Consider reducing η or dt for better safety margin")

    if nu is not None:
        nu_dt = nu * dt
        if nu_dt >= threshold:
            errors.append(
                f"Collision overflow: ν·dt = {nu_dt:.2f} ≥ {threshold} "
                f"(CRITICAL: will cause exponential overflow)"
            )
            suggestions.append(
                f"Reduce ν to < {threshold/dt:.4f} or reduce dt to < {threshold/nu:.4f}"
            )
        elif nu_dt > WARNING_THRESHOLD_RATIO * threshold:
            warnings_list.append(
                f"Collision near overflow: ν·dt = {nu_dt:.2f} > {WARNING_THRESHOLD_RATIO*threshold:.1f}"
            )
            suggestions.append(f"Consider reducing ν or dt for better safety margin")

    if hyper_r > 2 or hyper_n > 2:
        suggestions.append(
            f"Using high hyper-orders (r={hyper_r}, n={hyper_n}): "
            f"Overflow safety is guaranteed, but numerical stability may require "
            f"additional tuning (see Issue #82)"
        )

    valid = len(errors) == 0
    return ValidationResult(valid, warnings_list, errors, suggestions)


def validate_cfl_condition(
    dt: float,
    dx: float,
    v_A: float = 1.0,
    cfl_limit: float = DEFAULT_CFL_LIMIT
) -> ValidationResult:
    """Check CFL = dt·v_A/dx <= cfl_limit; warn above 80% of it.

    dx is the smallest grid spacing. 0.3-0.5 is the recommended safety factor.
    """
    errors = []
    warnings_list = []
    suggestions = []

    if dx <= 0:
        errors.append(
            f"Invalid grid spacing: dx = {dx} (must be > 0)"
        )
        return ValidationResult(False, warnings_list, errors, suggestions)

    if v_A <= 0:
        errors.append(
            f"Invalid Alfvén velocity: v_A = {v_A} (must be > 0)"
        )
        return ValidationResult(False, warnings_list, errors, suggestions)

    cfl_actual = dt * v_A / dx

    if cfl_actual > cfl_limit:
        errors.append(
            f"CFL condition violated: CFL = {cfl_actual:.3f} > {cfl_limit} "
            f"(CRITICAL: numerical instability likely)"
        )
        dt_max = cfl_limit * dx / v_A
        suggestions.append(f"Reduce dt to < {dt_max:.4f} for CFL = {cfl_limit}")
    elif cfl_actual > CFL_WARNING_RATIO * cfl_limit:
        warnings_list.append(
            f"CFL near limit: CFL = {cfl_actual:.3f} > {CFL_WARNING_RATIO*cfl_limit:.2f}"
        )
        suggestions.append(
            f"Consider using dt with safety factor 0.3-0.5 for robustness"
        )
    else:
        suggestions.append(
            f"CFL = {cfl_actual:.3f} is safe (< {cfl_limit})"
        )

    valid = len(errors) == 0
    return ValidationResult(valid, warnings_list, errors, suggestions)


def validate_forcing_stability(
    force_amplitude: float,
    eta: float,
    resolution: int,
    hyper_r: int = 1,
    n_force_max: int = 2
) -> ValidationResult:
    """Warn about forcing that Issue #82 found can grow energy without bound.

    Checks amplitude limits at 128³ and 256³ (resolution = max(Nx, Ny)),
    injection ∝ amplitude² against a dissipation estimate η·(2π·n_force_max)²,
    and r >= 4 with forcing. Never returns errors. See docs/ISSUE82_SUMMARY.md.
    """
    warnings_list = []
    suggestions = []

    if resolution >= 128:
        if force_amplitude > HIGH_RES_AMPLITUDE_LIMIT_128:
            warnings_list.append(
                f"High forcing amplitude ({force_amplitude:.2f}) at {resolution}³ resolution: "
                f"May cause exponential energy growth (Issue #82)"
            )
            suggestions.append(
                f"Recommended: amplitude < {HIGH_RES_AMPLITUDE_LIMIT_128} for {resolution}³ resolution"
            )

    if resolution >= 256:
        if force_amplitude > HIGH_RES_AMPLITUDE_LIMIT_256:
            warnings_list.append(
                f"Forcing amplitude ({force_amplitude:.2f}) may be too strong for {resolution}³"
            )
            suggestions.append(f"Try reducing to < {HIGH_RES_AMPLITUDE_LIMIT_256} for stability")

    k_force = 2 * jnp.pi * n_force_max
    dissipation_estimate = eta * k_force**2
    injection_estimate = force_amplitude**2  # ε_inj ∝ amplitude²

    if injection_estimate > INJECTION_DISSIPATION_RATIO_LIMIT * dissipation_estimate:
        warnings_list.append(
            f"Energy injection >> dissipation: may not reach steady state"
        )
        suggestions.append(
            f"Increase η (currently {eta:.3f}) or reduce forcing amplitude"
        )

    if hyper_r >= 4:
        warnings_list.append(
            f"High hyper-order (r={hyper_r}) with forcing: "
            f"May have additional stability constraints (Issue #82)"
        )
        suggestions.append(
            "Monitor max(|z±|) during evolution - exponential growth indicates instability"
        )
        suggestions.append(
            "Consider using r=2 for forced turbulence until r=4 stability is better understood"
        )

    return ValidationResult(True, warnings_list, [], suggestions)


def suggest_parameters(
    Nx: int,
    Ny: int,
    Nz: int,
    simulation_type: str = "forced",
    target_cfl: float = 0.3
) -> Dict[str, float]:
    """Suggest dt, eta, nu, v_A, beta_i, force_amplitude, n_force_min/max, cfl_safety.

    simulation_type is "forced", "decaying" or "benchmark". Unit box, v_A = 1;
    see docs/recommended_parameters.md.
    """
    dx = 1.0 / Nx
    dy = 1.0 / Ny
    dz = 1.0 / Nz
    dx_min = min(dx, dy, dz)

    dt = target_cfl * dx_min / 1.0

    if Nx <= 64:
        eta_base = 0.02
        nu_base = 0.02
    elif Nx <= 128:
        eta_base = 0.01
        nu_base = 0.01
    else:
        eta_base = 0.005
        nu_base = 0.005

    if simulation_type == "forced":
        eta = eta_base
        nu = nu_base
        force_amplitude = 0.3 if Nx <= 128 else 0.2
        n_force_min = 1
        n_force_max = 2
    elif simulation_type == "decaying":
        # Lower dissipation for slower decay.
        eta = eta_base * 0.5
        nu = nu_base * 0.5
        force_amplitude = 0.0
        n_force_min = 0
        n_force_max = 0
    else:  # benchmark
        eta = 0.01
        nu = 0.01
        force_amplitude = 0.2
        n_force_min = 1
        n_force_max = 2

    params = {
        "dt": dt,
        "eta": eta,
        "nu": nu,
        "v_A": 1.0,
        "beta_i": 1.0,
        "force_amplitude": force_amplitude,
        "n_force_min": n_force_min,
        "n_force_max": n_force_max,
        "cfl_safety": target_cfl,
    }

    return params


def validate_parameters(
    dt: float,
    eta: float,
    nu: float,
    Nx: int,
    Ny: int,
    Nz: int,
    v_A: float = 1.0,
    force_amplitude: Optional[float] = None,
    hyper_r: int = 1,
    hyper_n: int = 1,
    n_force_max: int = 2
) -> ValidationResult:
    """Combine the overflow and CFL checks, and the forcing check if force_amplitude > 0."""
    all_warnings = []
    all_errors = []
    all_suggestions = []

    result_overflow = validate_overflow_safety(eta, dt, nu, hyper_r, hyper_n)
    all_warnings.extend(result_overflow.warnings)
    all_errors.extend(result_overflow.errors)
    all_suggestions.extend(result_overflow.suggestions)

    dx_min = min(1.0/Nx, 1.0/Ny, 1.0/Nz)  # unit box
    result_cfl = validate_cfl_condition(dt, dx_min, v_A)
    all_warnings.extend(result_cfl.warnings)
    all_errors.extend(result_cfl.errors)
    all_suggestions.extend(result_cfl.suggestions)

    if force_amplitude is not None and force_amplitude > 0:
        resolution = max(Nx, Ny)
        result_forcing = validate_forcing_stability(
            force_amplitude, eta, resolution, hyper_r, n_force_max
        )
        all_warnings.extend(result_forcing.warnings)
        all_errors.extend(result_forcing.errors)
        all_suggestions.extend(result_forcing.suggestions)

    valid = len(all_errors) == 0
    return ValidationResult(valid, all_warnings, all_errors, all_suggestions)


def validate_config_dict(config: Dict) -> ValidationResult:
    """validate_parameters on a flat dict, or nested grid/physics/forcing sections."""
    dt = config.get("dt", 0.01)
    eta = config.get("eta", 0.01)
    nu = config.get("nu", 0.01)
    Nx = config.get("Nx", config.get("grid", {}).get("Nx", 64))
    Ny = config.get("Ny", config.get("grid", {}).get("Ny", 64))
    Nz = config.get("Nz", config.get("grid", {}).get("Nz", 32))
    v_A = config.get("v_A", 1.0)
    force_amplitude = config.get("force_amplitude", config.get("forcing", {}).get("amplitude"))
    hyper_r = config.get("hyper_r", config.get("physics", {}).get("hyper_r", 1))
    hyper_n = config.get("hyper_n", config.get("physics", {}).get("hyper_n", 1))
    n_force_max = config.get("n_force_max", config.get("forcing", {}).get("n_max", 2))

    return validate_parameters(
        dt, eta, nu, Nx, Ny, Nz, v_A,
        force_amplitude, hyper_r, hyper_n, n_force_max
    )
