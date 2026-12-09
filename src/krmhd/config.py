"""Pydantic configuration for KRMHD runs, read from and written to YAML.

    config = SimulationConfig.from_yaml("config.yaml")
    grid = config.create_grid()
    state = config.create_initial_state(grid)
"""

from pathlib import Path
from typing import Literal, Optional
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
import numpy as np


class GridConfig(BaseModel):
    """Spectral grid configuration."""

    Nx: int = Field(64, ge=8, description="Grid points in x (perpendicular)")
    Ny: int = Field(64, ge=8, description="Grid points in y (perpendicular)")
    Nz: int = Field(32, ge=8, description="Grid points in z (parallel)")

    Lx: float = Field(2 * np.pi, gt=0, description="Domain size in x")
    Ly: float = Field(2 * np.pi, gt=0, description="Domain size in y")
    Lz: float = Field(2 * np.pi, gt=0, description="Domain size in z")

    @field_validator('Nx', 'Ny', 'Nz')
    @classmethod
    def check_power_of_two(cls, v: int) -> int:
        """Warn when a dimension is not a power of 2 (slower FFTs)."""
        if v & (v - 1) != 0:
            import warnings
            warnings.warn(
                f"Grid size {v} is not a power of 2. "
                "Powers of 2 are more efficient for FFTs.",
                UserWarning
            )
        return v


class PhysicsConfig(BaseModel):
    """Physical parameters for KRMHD.

    Hyper-dissipation overflow needs dt and the grid, so it is checked at run
    time by gandalf_step, and dt against the CFL limit by run_simulation.py.
    """

    v_A: float = Field(1.0, gt=0, description="Alfvén velocity")
    eta: float = Field(0.01, ge=0, description="Resistivity coefficient")
    nu: float = Field(0.01, ge=0, description="Collision frequency")
    beta_i: float = Field(1.0, gt=0, description="Ion plasma beta")
    Lambda: float = Field(
        1.0,
        description=(
            "Kinetic parameter Λ (thesis Eq. 2.9). Both compressive branches are "
            "allowed: Λ⁺ ≥ 1 and Λ⁻ < 0. 0 ≤ Λ < 1 is rejected."
        ),
    )

    # Hyper-dissipation (Issue #28); the allowed orders match gandalf_step.
    hyper_r: int = Field(1, description="Hyper-resistivity order (1, 2, 4, or 8)")
    hyper_n: int = Field(1, description="Hyper-collision order (1, 2, 3, 4, or 6)")

    # Parallel (kz) hyper-dissipation (original GANDALF dampz, damping_kernel.cu:4-33),
    # one coefficient shared by z± and all Hermite moments.
    eta_z: float = Field(
        0.0, ge=0, description="Parallel (kz) hyper-resistivity coefficient (0 = disabled)"
    )
    hyper_rz: int = Field(
        1, description="Parallel hyper-resistivity order (1, 2, 4, or 8)"
    )

    closure: Literal["zero", "symmetric"] = Field(
        "zero", description="Hermite closure: 'zero' (g_(M+1)=0) or 'symmetric' (g_(M+1)=g_(M-1))"
    )

    @field_validator('Lambda')
    @classmethod
    def check_Lambda(cls, v: float) -> float:
        """Reject 0 ≤ Λ < 1, where the Hermite hierarchy is linearly unstable.

        The free-energy weight on g₀ is 1 - 1/Λ. It is non-negative for Λ ≥ 1
        and positive for Λ < 0. For 0 < Λ < 1 it is negative, and the Penrose
        criterion on 1 - (1 + ζZ(ζ))/Λ gives an unstable root. Λ = 0 is singular.
        The second compressive branch Λ⁻ = -τ/Z + 1/β_i - √((1+τ/Z)² + 1/β_i²)
        is negative, so negative Λ must be accepted.
        """
        if 0.0 <= v < 1.0:
            raise ValueError(
                f"Lambda must satisfy Λ ≥ 1 or Λ < 0 (got {v}). "
                "For 0 < Λ < 1 the Hermite hierarchy is linearly unstable; Λ = 0 is singular."
            )
        return v

    @field_validator('hyper_r')
    @classmethod
    def check_hyper_r(cls, v: int) -> int:
        if v not in {1, 2, 4, 8}:
            raise ValueError(
                f"hyper_r must be 1, 2, 4, or 8 (got {v}). "
                "Use r=1 for standard dissipation, r=2 for typical turbulence studies."
            )
        return v

    @field_validator('hyper_rz')
    @classmethod
    def check_hyper_rz(cls, v: int) -> int:
        if v not in {1, 2, 4, 8}:
            raise ValueError(
                f"hyper_rz must be 1, 2, 4, or 8 (got {v}). "
                "Use rz=1 for standard parallel dissipation, rz=2 for a sharper kz cutoff."
            )
        return v

    @field_validator('hyper_n')
    @classmethod
    def check_hyper_n(cls, v: int) -> int:
        if v not in {1, 2, 3, 4, 6}:
            raise ValueError(
                f"hyper_n must be 1, 2, 3, 4, or 6 (got {v}). "
                "Use n=1 for standard collisions, n=2 for typical studies, "
                "n=3 to match original GANDALF alpha_m=3, n=6 for thesis Figure 3.3."
            )
        return v

    @model_validator(mode='after')
    def check_dissipation_overflow(self):
        """Warn that orders r > 2 or n > 2 may need very small coefficients."""
        if self.hyper_r > 2 or self.hyper_n > 2:
            import warnings
            warnings.warn(
                f"Hyper-dissipation orders r={self.hyper_r}, n={self.hyper_n} may "
                "require very small coefficients to avoid overflow. "
                "Recommended: r=2, n=2.",
                UserWarning
            )
        return self


class InitialConditionConfig(BaseModel):
    """Initial condition configuration."""

    type: Literal[
        "random_spectrum",
        "alfven_wave",
        "kinetic_alfven_wave",
        "orszag_tang",
        "zero"
    ] = Field("random_spectrum", description="Type of initial condition")

    # random_spectrum
    amplitude: float = Field(1.0, ge=0, description="Initial amplitude")
    alpha: float = Field(1.667, description="Spectral index (k^-alpha, 5/3 for Kolmogorov)")
    k_min: float = Field(1.0, gt=0, description="Minimum wavenumber")
    k_max: float = Field(10.0, gt=0, description="Maximum wavenumber")

    # alfven_wave, kinetic_alfven_wave
    k_wave: list[float] = Field(
        [0.0, 0.0, 1.0],
        description="Wave vector [kx, ky, kz]"
    )

    M: int = Field(20, ge=0, description="Number of Hermite moments")
    g_perturbation_amplitude: float = Field(
        0.0, ge=0,
        description="Amplitude of Hermite moment perturbations for kinetic physics seeding"
    )

    @field_validator('k_wave')
    @classmethod
    def check_k_wave_length(cls, v: list[float]) -> list[float]:
        """k_wave must have 3 finite components."""
        if len(v) != 3:
            raise ValueError(f"k_wave must have 3 components, got {len(v)}")

        import math
        for i, val in enumerate(v):
            if not math.isfinite(val):
                raise ValueError(
                    f"k_wave[{i}] must be finite (not NaN/Inf), got {val}"
                )
        return v


class ForcingConfig(BaseModel):
    """Forcing configuration for driven turbulence.

    k_min, k_max are physical wavenumbers; force_alfven_modes takes integer mode
    numbers, converted by run_simulation.py as n = round(k·L_min/2π) with
    L_min = min(Lx, Ly, Lz), at least 1 (Issue #97). With L = 1: k = 6.28 gives
    n = 1, 12.57 gives 2, and 2.0 rounds to 0 and is raised to 1.

    amplitude sets the injection rate at the run's initial dt. White noise injects
    at a rate ∝ amplitude²/dt², and run_simulation.py re-evaluates the CFL dt every
    step, so it scales the amplitude by dt/dt₀ (dt₀ the initial dt, saved in
    checkpoints as forcing_dt_ref) and the rate stays at its initial value. With
    dt_fixed the scaling is 1.
    """

    enabled: bool = Field(False, description="Enable forcing")

    amplitude: float = Field(
        0.3, ge=0, description="Forcing amplitude at the initial dt; scaled by dt/dt₀ as dt adapts"
    )
    k_min: float = Field(2.0, gt=0, description="Minimum forcing wavenumber (converted to mode number at runtime)")
    k_max: float = Field(5.0, gt=0, description="Maximum forcing wavenumber (converted to mode number at runtime)")

    seed: Optional[int] = Field(None, description="Random seed for forcing")

    @model_validator(mode='after')
    def check_k_range(self):
        if self.enabled and self.k_max <= self.k_min:
            raise ValueError(f"k_max ({self.k_max}) must be > k_min ({self.k_min})")
        return self


class TimeIntegrationConfig(BaseModel):
    """Time integration configuration."""

    n_steps: int = Field(100, ge=1, description="Number of timesteps")
    cfl_safety: float = Field(0.3, gt=0, le=1.0, description="CFL safety factor")

    dt_fixed: Optional[float] = Field(
        None,
        gt=0,
        description="Fixed timestep (overrides CFL if set)"
    )

    save_interval: int = Field(10, ge=1, description="Save diagnostics every N steps")
    checkpoint_interval: Optional[int] = Field(
        None,
        ge=1,
        description="Save checkpoint every N steps (reserved for HDF5 I/O, Issue #13). "
                    "Currently not implemented - will be silently ignored until Issue #13 is complete."
    )


class IOConfig(BaseModel):
    """Input/Output configuration."""

    output_dir: str = Field("output", description="Output directory")

    save_spectra: bool = Field(True, description="Save energy spectra")
    save_energy_history: bool = Field(True, description="Save energy time series")
    save_fields: bool = Field(False, description="Save full field snapshots (reserved for future use)")
    save_final_state: bool = Field(True, description="Save final state")

    overwrite: bool = Field(False, description="Overwrite existing output")

    @field_validator('output_dir')
    @classmethod
    def check_safe_output_path(cls, v: str) -> str:
        """Reject an absolute output_dir under a system directory (/etc, /usr, ...).

        /tmp, /var/tmp, /var/folders and /scratch (and their macOS /private forms)
        are allowed; paths are resolved through symlinks first. Warns on more than
        three '../'.
        """
        from pathlib import Path
        import os

        expanded = os.path.expanduser(v)
        path = Path(expanded)

        system_dirs = {'/etc', '/var', '/sys', '/proc', '/root', '/boot', '/bin', '/sbin', '/usr', '/lib'}

        allowed_prefixes = {
            '/tmp', '/private/tmp',
            '/var/tmp', '/private/var/tmp',
            '/var/folders', '/private/var/folders',
            '/scratch'
        }

        if path.is_absolute():
            try:
                resolved = path.resolve()
            except (OSError, RuntimeError):
                resolved = path

            is_allowed = any(
                str(resolved).startswith(prefix)
                for prefix in allowed_prefixes
            )

            if is_allowed:
                return v

            for sys_dir in system_dirs:
                sys_path = Path(sys_dir)
                # /etc -> /private/etc on macOS
                try:
                    sys_path_resolved = sys_path.resolve()
                except (OSError, RuntimeError):
                    sys_path_resolved = sys_path

                if resolved == sys_path_resolved or sys_path_resolved in resolved.parents:
                    raise ValueError(
                        f"output_dir cannot be under system directory {sys_dir}: {v}\n"
                        f"Use a path under your home directory, /tmp, or /scratch instead."
                    )

        if v.count('../') > 3:
            import warnings
            warnings.warn(
                f"output_dir contains {v.count('../')} parent directory references (../). "
                f"This may be unintentional. Consider using an absolute path instead.",
                UserWarning
            )

        return v


class SimulationConfig(BaseModel):
    """Complete simulation configuration."""

    name: str = Field("krmhd_simulation", description="Simulation name")
    description: str = Field("", description="Simulation description")

    grid: GridConfig = Field(default_factory=GridConfig)
    physics: PhysicsConfig = Field(default_factory=PhysicsConfig)
    initial_condition: InitialConditionConfig = Field(
        default_factory=InitialConditionConfig
    )
    forcing: ForcingConfig = Field(default_factory=ForcingConfig)
    time_integration: TimeIntegrationConfig = Field(
        default_factory=TimeIntegrationConfig
    )
    io: IOConfig = Field(default_factory=IOConfig)

    @classmethod
    def from_yaml(cls, filepath: str | Path) -> "SimulationConfig":
        """Load and validate a configuration from YAML.

        Raises:
            FileNotFoundError: if the file does not exist.
            yaml.YAMLError: if the YAML is malformed.
            pydantic.ValidationError: if the configuration is invalid.
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"Config file not found: {filepath}")

        with open(filepath, 'r') as f:
            data = yaml.safe_load(f)

        return cls(**data)

    def to_yaml(self, filepath: str | Path) -> None:
        """Write the configuration to YAML, omitting None fields."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        data = self.model_dump(mode='python', exclude_none=True)

        with open(filepath, 'w') as f:
            yaml.safe_dump(
                data,
                f,
                default_flow_style=False,
                sort_keys=False,
                indent=2
            )

    def create_grid(self):
        from krmhd import SpectralGrid3D

        return SpectralGrid3D.create(
            Nx=self.grid.Nx,
            Ny=self.grid.Ny,
            Nz=self.grid.Nz,
            Lx=self.grid.Lx,
            Ly=self.grid.Ly,
            Lz=self.grid.Lz
        )

    def create_initial_state(self, grid: "SpectralGrid3D") -> "KRMHDState":
        """Build the initial KRMHDState named by initial_condition.type."""
        from krmhd import (
            initialize_random_spectrum,
            initialize_alfven_wave,
            KRMHDState
        )
        import jax.numpy as jnp

        ic = self.initial_condition

        if ic.type == "random_spectrum":
            return initialize_random_spectrum(
                grid,
                M=ic.M,
                alpha=ic.alpha,
                amplitude=ic.amplitude,
                k_min=ic.k_min,
                k_max=ic.k_max,
                beta_i=self.physics.beta_i,
                nu=self.physics.nu,
                Lambda=self.physics.Lambda,
                g_perturbation_amplitude=ic.g_perturbation_amplitude,
            )

        elif ic.type == "alfven_wave":
            kx, ky, kz = ic.k_wave
            return initialize_alfven_wave(
                grid,
                M=ic.M,
                kx_mode=kx,
                ky_mode=ky,
                kz_mode=kz,
                amplitude=ic.amplitude,
                beta_i=self.physics.beta_i,
                nu=self.physics.nu,
                Lambda=self.physics.Lambda
            )

        elif ic.type == "orszag_tang":
            from krmhd.physics import initialize_orszag_tang
            return initialize_orszag_tang(
                grid,
                M=ic.M,
                beta_i=self.physics.beta_i,
                nu=self.physics.nu,
                Lambda=self.physics.Lambda
            )

        elif ic.type == "zero":
            nkx = grid.Nx // 2 + 1
            nky = grid.Ny
            nkz = grid.Nz
            M = ic.M

            zeros_3d = jnp.zeros((nkz, nky, nkx), dtype=jnp.complex128)
            zeros_moments = jnp.zeros((nkz, nky, nkx, M+1), dtype=jnp.complex128)

            return KRMHDState(
                z_plus=zeros_3d,
                z_minus=zeros_3d,
                g=zeros_moments,
                M=M,
                beta_i=self.physics.beta_i,
                v_th=1.0,
                nu=self.physics.nu,
                Lambda=self.physics.Lambda,
                time=0.0,
                grid=grid
            )

        else:
            raise ValueError(f"Unknown initial condition type: {ic.type}")

    def get_output_dir(self) -> Path:
        """Return io.output_dir as a Path, creating it.

        Raises:
            FileExistsError: if it exists, is non-empty and io.overwrite is False.
        """
        output_dir = Path(self.io.output_dir)

        if output_dir.exists() and not self.io.overwrite:
            if any(output_dir.iterdir()):
                raise FileExistsError(
                    f"Output directory exists and is non-empty: {output_dir}\n"
                    f"Use --output-dir to specify a different directory, "
                    f"or set overwrite: true in config to allow overwriting."
                )

        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    def summary(self) -> str:
        """Generate human-readable summary of configuration."""
        lines = [
            "=" * 70,
            f"KRMHD Simulation: {self.name}",
            "=" * 70,
        ]

        if self.description:
            lines.extend([
                "",
                self.description,
            ])

        lines.extend([
            "",
            "Grid Configuration:",
            f"  Resolution: {self.grid.Nx} × {self.grid.Ny} × {self.grid.Nz}",
            f"  Domain: [{self.grid.Lx:.2f}, {self.grid.Ly:.2f}, {self.grid.Lz:.2f}]",
            "",
            "Physics Parameters:",
            f"  Alfvén velocity: v_A = {self.physics.v_A}",
            f"  Resistivity: η = {self.physics.eta}",
            f"  Collision frequency: ν = {self.physics.nu}",
            f"  Ion plasma beta: β_i = {self.physics.beta_i}",
        ])

        if self.physics.hyper_r > 1 or self.physics.hyper_n > 1:
            lines.extend([
                f"  Hyper-dissipation: r = {self.physics.hyper_r}, n = {self.physics.hyper_n}",
            ])

        if self.physics.eta_z > 0:
            lines.extend([
                f"  Parallel (kz) dissipation: η_z = {self.physics.eta_z}, rz = {self.physics.hyper_rz}",
            ])

        if self.physics.closure != "zero":
            lines.append(f"  Hermite closure: {self.physics.closure}")

        lines.extend([
            "",
            "Initial Condition:",
            f"  Type: {self.initial_condition.type}",
            f"  Hermite moments: M = {self.initial_condition.M}",
        ])

        if self.initial_condition.type == "random_spectrum":
            lines.extend([
                f"  Spectral index: α = {self.initial_condition.alpha:.2f}",
                f"  Amplitude: {self.initial_condition.amplitude}",
                f"  Wavenumber range: k ∈ [{self.initial_condition.k_min}, {self.initial_condition.k_max}]",
            ])

        if self.forcing.enabled:
            lines.extend([
                "",
                "Forcing:",
                f"  Amplitude: {self.forcing.amplitude}",
                f"  Wavenumber range: k ∈ [{self.forcing.k_min}, {self.forcing.k_max}]",
            ])

        lines.extend([
            "",
            "Time Integration:",
            f"  Steps: {self.time_integration.n_steps}",
            f"  CFL safety: {self.time_integration.cfl_safety}",
            f"  Save interval: {self.time_integration.save_interval}",
            "",
            "Output:",
            f"  Directory: {self.io.output_dir}",
            f"  Save spectra: {self.io.save_spectra}",
            f"  Save energy history: {self.io.save_energy_history}",
            "=" * 70,
        ])

        return "\n".join(lines)


def decaying_turbulence_config(**kwargs) -> SimulationConfig:
    """Decaying turbulence from a k^(-5/3) spectrum, 64² × 32, M = 20.

    kwargs override top-level keys and replace whole sections: grid=GridConfig(Nx=128)
    resets the other grid fields to their defaults. To change one field, use
    config.model_copy(update={'grid': config.grid.model_copy(update={'Nx': 128})}).
    """
    config = SimulationConfig(
        name="decaying_turbulence",
        description="Decaying turbulence with k^(-5/3) initial spectrum",
        grid=GridConfig(Nx=64, Ny=64, Nz=32),
        physics=PhysicsConfig(v_A=1.0, eta=0.01, nu=0.01, beta_i=1.0),
        initial_condition=InitialConditionConfig(
            type="random_spectrum",
            amplitude=1.0,
            alpha=1.667,
            k_min=1.0,
            k_max=10.0,
            M=20
        ),
        forcing=ForcingConfig(enabled=False),
        time_integration=TimeIntegrationConfig(
            n_steps=100,
            cfl_safety=0.3,
            save_interval=10
        ),
        io=IOConfig(output_dir="output/decaying_turbulence")
    )

    if kwargs:
        config = SimulationConfig(**{**config.model_dump(), **kwargs})

    return config


def driven_turbulence_config(**kwargs) -> SimulationConfig:
    """Driven turbulence with white-noise forcing at k ∈ [2, 5], 64² × 32, M = 20.

    kwargs replace whole sections; see decaying_turbulence_config.
    """
    config = SimulationConfig(
        name="driven_turbulence",
        description="Driven turbulence with Gaussian white noise forcing",
        grid=GridConfig(Nx=64, Ny=64, Nz=32),
        physics=PhysicsConfig(v_A=1.0, eta=0.02, nu=0.02, beta_i=1.0),
        initial_condition=InitialConditionConfig(
            type="random_spectrum",
            amplitude=0.1,
            alpha=1.667,
            k_min=1.0,
            k_max=10.0,
            M=20
        ),
        forcing=ForcingConfig(
            enabled=True,
            amplitude=0.3,
            k_min=2.0,
            k_max=5.0
        ),
        time_integration=TimeIntegrationConfig(
            n_steps=200,
            cfl_safety=0.3,
            save_interval=5
        ),
        io=IOConfig(output_dir="output/driven_turbulence")
    )

    if kwargs:
        config = SimulationConfig(**{**config.model_dump(), **kwargs})

    return config


def orszag_tang_config(**kwargs) -> SimulationConfig:
    """Orszag-Tang vortex benchmark, 128² × 32, M = 20.

    kwargs replace whole sections; see decaying_turbulence_config.
    """
    config = SimulationConfig(
        name="orszag_tang",
        description="Orszag-Tang vortex benchmark",
        grid=GridConfig(Nx=128, Ny=128, Nz=32),
        physics=PhysicsConfig(v_A=1.0, eta=0.001, nu=0.001, beta_i=1.0),
        initial_condition=InitialConditionConfig(
            type="orszag_tang",
            M=20
        ),
        forcing=ForcingConfig(enabled=False),
        time_integration=TimeIntegrationConfig(
            n_steps=100,
            cfl_safety=0.3,
            save_interval=5
        ),
        io=IOConfig(output_dir="output/orszag_tang")
    )

    if kwargs:
        config = SimulationConfig(**{**config.model_dump(), **kwargs})

    return config
