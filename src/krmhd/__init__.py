"""KRMHD: a JAX Fourier-spectral solver for kinetic reduced MHD turbulence.

A Python rewrite of the Fortran+CUDA GANDALF code. The Alfvénic sector (φ, A∥,
evolved as Elsasser fields z±) drives the cascade through the Poisson bracket
{f,g} = ẑ·(∇⊥f × ∇⊥g). The kinetic sector, Hermite moments g_m of the ion
compressive distribution G±, is advected passively and carries Landau damping
and phase mixing. The slow-mode observables (δn_e, δB∥) are derived from the
Λ± Hermite hierarchies (thesis; dne_dbpar.cu in the original GANDALF), not
evolved as fields.
"""

__version__ = "0.10.0"
__author__ = "anjor"
__email__ = "anjor@umd.edu"

from krmhd.spectral import (
    SpectralGrid3D,
    derivative_x,
    derivative_y,
    derivative_z,
    laplacian,
    dealias,
    enforce_hermitian,
    anti_hermitian_fraction,
)

from krmhd.hermite import (
    hermite_polynomial,
    hermite_normalization,
    hermite_basis_function,
)

from krmhd.physics import (
    KRMHDState,
    poisson_bracket_3d,
    physical_to_elsasser,
    z_plus_rhs,
    z_minus_rhs,
    initialize_hermite_moments,
    initialize_alfven_wave,
    initialize_random_spectrum,
    initialize_orszag_tang,
    enforce_hermitian_state,
    energy,
)

from krmhd.timestepping import (
    krmhd_rhs,
    gandalf_step,
    compute_cfl_timestep,
    slice_advection_radius,
)

from krmhd.diagnostics import (
    energy_spectrum_1d,
    energy_spectrum_perpendicular,
    energy_spectrum_parallel,
    EnergyHistory,
    plot_state,
    plot_energy_history,
    plot_energy_spectrum,
)

from krmhd.forcing import (
    gaussian_white_noise_fourier,
    gandalf_forcing_fourier,
    force_alfven_modes,
    force_alfven_modes_gandalf,
    force_alfven_modes_balanced,
    force_alfven_modes_specific,
    force_hermite_moments,
    force_hermite_moments_specific,
    compute_energy_injection_rate,
)

from krmhd.config import (
    GridConfig,
    PhysicsConfig,
    InitialConditionConfig,
    RandomSpectrumIC,
    AlfvenWaveIC,
    OrszagTangIC,
    ZeroIC,
    ForcingConfig,
    TimeIntegrationConfig,
    IOConfig,
    SimulationConfig,
    decaying_turbulence_config,
    driven_turbulence_config,
    orszag_tang_config,
)

from krmhd.io import (
    save_checkpoint,
    load_checkpoint,
    save_timeseries,
    load_timeseries,
)

from krmhd.validation import (
    ValidationResult,
    validate_overflow_safety,
    validate_cfl_condition,
    validate_forcing_stability,
    validate_parameters,
    validate_config_dict,
    suggest_parameters,
)

__all__ = [
    "__version__",
    "SpectralGrid3D",
    "derivative_x",
    "derivative_y",
    "derivative_z",
    "laplacian",
    "dealias",
    "enforce_hermitian",
    "anti_hermitian_fraction",
    "hermite_polynomial",
    "hermite_normalization",
    "hermite_basis_function",
    "KRMHDState",
    "poisson_bracket_3d",
    "physical_to_elsasser",
    "z_plus_rhs",
    "z_minus_rhs",
    "initialize_hermite_moments",
    "initialize_alfven_wave",
    "initialize_random_spectrum",
    "initialize_orszag_tang",
    "enforce_hermitian_state",
    "energy",
    "krmhd_rhs",
    "gandalf_step",
    "compute_cfl_timestep",
    "slice_advection_radius",
    "energy_spectrum_1d",
    "energy_spectrum_perpendicular",
    "energy_spectrum_parallel",
    "EnergyHistory",
    "plot_state",
    "plot_energy_history",
    "plot_energy_spectrum",
    "gaussian_white_noise_fourier",
    "force_alfven_modes",
    "force_alfven_modes_balanced",
    "force_hermite_moments",
    "force_hermite_moments_specific",
    "compute_energy_injection_rate",
    "GridConfig",
    "PhysicsConfig",
    "InitialConditionConfig",
    "RandomSpectrumIC",
    "AlfvenWaveIC",
    "OrszagTangIC",
    "ZeroIC",
    "ForcingConfig",
    "TimeIntegrationConfig",
    "IOConfig",
    "SimulationConfig",
    "decaying_turbulence_config",
    "driven_turbulence_config",
    "orszag_tang_config",
    "save_checkpoint",
    "load_checkpoint",
    "save_timeseries",
    "load_timeseries",
    "ValidationResult",
    "validate_overflow_safety",
    "validate_cfl_condition",
    "validate_forcing_stability",
    "validate_parameters",
    "validate_config_dict",
    "suggest_parameters",
]
