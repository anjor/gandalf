"""HDF5 checkpoints and diagnostic time series for KRMHD runs.

    save_checkpoint(state, "ckpt.h5", metadata={"run_id": "turb_001"}, scheme="imex_rk222")
    state, grid, meta = load_checkpoint("ckpt.h5", expected_scheme="imex_rk222")

Checkpoint layout (complex arrays split into chunked float32 real/imag
datasets; the chunks outside the dealiased modes are left unallocated and read
as 0, see _write_fourier):
    /state/{z_plus,z_minus,g}_{real,imag}
    /state attributes: M, beta_i, v_th, nu, Lambda, time
    /grid attributes: Nx, Ny, Nz, Lx, Ly, Lz (wavenumbers are rebuilt on load)
    /metadata attributes: version, timestamp, optional scheme, user metadata

Timeseries files hold float64 /times, /E_magnetic, /E_kinetic, /E_total and
attributes version, timestamp, n_timesteps, t_start, t_end, user metadata.

Backward compatibility, with IO_FORMAT_VERSION unchanged because old files stay
readable: checkpoints from before the never-evolved B_parallel field was
removed also hold /state/B_parallel_{real,imag}, and old timeseries hold
/E_compressive; both are ignored on load. Checkpoints whose kx=0/Nyquist planes
carry an anti-Hermitian "ghost" (written before Issues #156/#165 were fixed)
are projected onto their Hermitian part on load with a UserWarning; real-space
fields are unchanged.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Any
from datetime import datetime
import warnings

import h5py
import numpy as np
import jax
import jax.numpy as jnp

from krmhd.physics import KRMHDState, enforce_hermitian_state
from krmhd.spectral import SpectralGrid3D, anti_hermitian_fraction
from krmhd.diagnostics import EnergyHistory, TurbulenceDiagnostics
from krmhd.timestepping import Scheme, SUPPORTED_SCHEMES

IO_FORMAT_VERSION = "1.0.0"

COMPRESSION_LEVEL = 4

# Anti-Hermitian power on the kx=0/Nyquist planes, as a share of a field's
# total stored power, above which load_checkpoint treats it as a ghost rather
# than round-off (Issue #165). Checkpoints are float32: a clean state has
# per-entry round-off ~1e-7, i.e. a power share ~1e-14, while ghosts written
# before the forcing fix (#156) are O(1e-2) or larger.
HERMITIAN_GHOST_TOLERANCE = 1e-10


def _runs(keep: np.ndarray) -> list[slice]:
    """The runs of True in a 1D boolean array, as slices."""
    edges = np.diff(np.concatenate([[0], keep.astype(np.int8), [0]]))
    return [slice(a, b) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


@jax.jit
def _nonzero_outside(field: jnp.ndarray, keep: jnp.ndarray) -> jnp.ndarray:
    """Whether field [Nz, Ny, Nx//2+1, ...] has an entry outside keep (one fused reduction)."""
    keep = keep.reshape(keep.shape + (1,) * (field.ndim - 3))
    return jnp.any(jnp.where(keep, 0, field) != 0)


def _write_fourier(group: h5py.Group, name: str, field: jnp.ndarray, keep: np.ndarray) -> None:
    """Write field [Nz, Ny, Nx//2+1, ...] as float32 datasets {name}_real and {name}_imag.

    When field is zero outside the dealiased modes keep [Nz, Ny, Nx//2+1], as a
    dealiased state is, only the kept blocks are copied from the device and
    written. The chunks outside them stay unallocated and read back as 0, so
    the file has the same datasets for any HDF5 reader.
    """
    keep_z, keep_y, keep_x = keep.any(axis=(1, 2)), keep.any(axis=(0, 2)), keep.any(axis=(0, 1))
    chunks = (1, min(8, field.shape[1]), _runs(keep_x)[0].stop) + field.shape[3:]
    real, imag = (group.create_dataset(f'{name}_{part}', shape=field.shape, dtype=np.float32, chunks=chunks)
                  for part in ('real', 'imag'))
    if bool(_nonzero_outside(field, keep)):
        blocks = [(slice(None),) * 3]
    else:
        blocks = [(z, y, x) for z in _runs(keep_z) for y in _runs(keep_y) for x in _runs(keep_x)]
    for block in blocks:
        values = np.asarray(field if block[0] == slice(None) else field[block])
        real[block] = values.real
        imag[block] = values.imag


def save_checkpoint(
    state: KRMHDState,
    filename: str,
    metadata: Optional[Dict[str, Any]] = None,
    overwrite: bool = False,
    scheme: Optional[Scheme] = None,
) -> None:
    """Save the state (z±, g, β_i, v_th, ν, Λ, t), its grid and metadata to HDF5.

    Fields are written as float32 (layout in the module docstring); parent
    directories are created. scheme is advisory: the gandalf_step integrator that
    produced the state (one of SUPPORTED_SCHEMES), stored as a metadata attribute
    so load_checkpoint can flag a silent integrator switch. It is validated before
    the file is touched, so a typo leaves no partial file. User metadata values
    HDF5 cannot store are written as str.

    Raises:
        FileExistsError: if the file exists and overwrite=False.
        ValueError: on an unknown scheme or non-complex fields.
    """
    filepath = Path(filename)

    if scheme is not None:
        _validate_scheme(scheme, kwarg_name="scheme")

    if filepath.exists() and not overwrite:
        raise FileExistsError(
            f"Checkpoint file '{filename}' already exists. "
            "Use overwrite=True to replace it."
        )

    filepath.parent.mkdir(parents=True, exist_ok=True)

    z_plus = jnp.asarray(state.z_plus)
    if not jnp.iscomplexobj(z_plus):
        raise ValueError(f"Expected complex array for z_plus, got {z_plus.dtype}")
    keep = np.asarray(state.grid.dealias_mask)

    with h5py.File(filename, 'w') as f:
        state_group = f.create_group('state')
        grid_group = f.create_group('grid')
        meta_group = f.create_group('metadata')

        for name, field in (('z_plus', z_plus), ('z_minus', state.z_minus), ('g', state.g)):
            _write_fourier(state_group, name, jnp.asarray(field), keep)

        state_group.attrs['M'] = state.M
        state_group.attrs['beta_i'] = state.beta_i
        state_group.attrs['v_th'] = state.v_th
        state_group.attrs['nu'] = state.nu
        state_group.attrs['Lambda'] = state.Lambda
        state_group.attrs['time'] = state.time

        grid_group.attrs['Nx'] = state.grid.Nx
        grid_group.attrs['Ny'] = state.grid.Ny
        grid_group.attrs['Nz'] = state.grid.Nz
        grid_group.attrs['Lx'] = state.grid.Lx
        grid_group.attrs['Ly'] = state.grid.Ly
        grid_group.attrs['Lz'] = state.grid.Lz

        meta_group.attrs['version'] = IO_FORMAT_VERSION
        meta_group.attrs['timestamp'] = datetime.now().isoformat()

        if scheme is not None:
            meta_group.attrs['scheme'] = scheme

        if metadata is not None:
            for key, value in metadata.items():
                try:
                    meta_group.attrs[key] = value
                except (TypeError, ValueError):
                    meta_group.attrs[key] = str(value)


def load_checkpoint(
    filename: str,
    validate_grid: bool = True,
    expected_scheme: Optional[Scheme] = None,
    enforce_hermitian: bool = True,
) -> Tuple[KRMHDState, SpectralGrid3D, Dict[str, Any]]:
    """Load a checkpoint: returns (state, grid, metadata).

    Fields load as float32 real/imag and are combined into complex. metadata
    holds version, timestamp, user data and scheme if one was saved; byte strings
    are decoded to str.

    expected_scheme: the scheme the caller will resume with. If the checkpoint
    recorded a different one, a UserWarning is raised: imex_rk222 and lawson_rk4
    share the Elsasser formula but differ in float32 arithmetic order (~1e-6 drift
    per step), and imex_ars343 differs at truncation-error level. None skips the
    check, as do checkpoints without a scheme tag.

    enforce_hermitian: if any field's anti-Hermitian share of total stored power
    on the kx=0/Nyquist planes exceeds HERMITIAN_GHOST_TOLERANCE, project it out
    with enforce_hermitian_state and warn. Clean checkpoints load bit for bit.
    False returns the arrays as stored.

    validate_grid checks the z± and g shapes against the stored grid and M.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: on an unknown expected_scheme or a shape mismatch.
        KeyError: if a required dataset or attribute is missing.
    """
    filepath = Path(filename)

    if expected_scheme is not None:
        _validate_scheme(expected_scheme, kwarg_name="expected_scheme")

    if not filepath.exists():
        raise FileNotFoundError(f"Checkpoint file '{filename}' not found")

    with h5py.File(filename, 'r') as f:
        version = f['metadata'].attrs.get('version', 'unknown')
        if version != IO_FORMAT_VERSION:
            warnings.warn(
                f"Checkpoint file version ({version}) differs from current "
                f"version ({IO_FORMAT_VERSION}). Loading may fail or produce "
                "unexpected results.",
                UserWarning
            )

        grid_attrs = f['grid'].attrs
        grid = SpectralGrid3D.create(
            Nx=int(grid_attrs['Nx']),
            Ny=int(grid_attrs['Ny']),
            Nz=int(grid_attrs['Nz']),
            Lx=float(grid_attrs['Lx']),
            Ly=float(grid_attrs['Ly']),
            Lz=float(grid_attrs['Lz']),
        )

        state_group = f['state']

        z_plus_real = jnp.array(state_group['z_plus_real'][:], dtype=jnp.float32)
        z_plus_imag = jnp.array(state_group['z_plus_imag'][:], dtype=jnp.float32)
        z_minus_real = jnp.array(state_group['z_minus_real'][:], dtype=jnp.float32)
        z_minus_imag = jnp.array(state_group['z_minus_imag'][:], dtype=jnp.float32)
        g_real = jnp.array(state_group['g_real'][:], dtype=jnp.float32)
        g_imag = jnp.array(state_group['g_imag'][:], dtype=jnp.float32)

        if validate_grid:
            expected_shape = (grid.Nz, grid.Ny, grid.Nx // 2 + 1)
            if z_plus_real.shape != expected_shape:
                raise ValueError(
                    f"z_plus shape {z_plus_real.shape} doesn't match grid "
                    f"{expected_shape}"
                )
            if z_minus_real.shape != expected_shape:
                raise ValueError(
                    f"z_minus shape {z_minus_real.shape} doesn't match grid "
                    f"{expected_shape}"
                )

            M = int(state_group.attrs['M'])
            expected_g_shape = (grid.Nz, grid.Ny, grid.Nx // 2 + 1, M + 1)
            if g_real.shape != expected_g_shape:
                raise ValueError(
                    f"g shape {g_real.shape} doesn't match expected {expected_g_shape}"
                )

        z_plus = z_plus_real + 1j * z_plus_imag
        z_minus = z_minus_real + 1j * z_minus_imag
        g = g_real + 1j * g_imag

        state = KRMHDState(
            z_plus=z_plus,
            z_minus=z_minus,
            g=g,
            M=int(state_group.attrs['M']),
            beta_i=float(state_group.attrs['beta_i']),
            v_th=float(state_group.attrs['v_th']),
            nu=float(state_group.attrs['nu']),
            Lambda=float(state_group.attrs['Lambda']),
            time=float(state_group.attrs['time']),
            grid=grid,
        )

        metadata = {k: _decode_attr(v) for k, v in f['metadata'].attrs.items()}

    if enforce_hermitian:
        state = _remove_hermitian_ghost(state, filename)

    stored_scheme = metadata.get('scheme')
    if (
        expected_scheme is not None
        and stored_scheme is not None
        and stored_scheme != expected_scheme
    ):
        warnings.warn(
            f"Checkpoint {filename!r}: stored scheme={stored_scheme!r} but "
            f"expected_scheme={expected_scheme!r}. imex_rk222 and lawson_rk4 "
            f"share the Elsasser formula but differ in float32 arithmetic "
            f"ordering, so a switch between them drifts ~1e-6/step. "
            f"imex_ars343 uses a different z+/- update, so a switch to or "
            f"from it differs at the truncation-error level. "
            f"To suppress: omit `expected_scheme` from your `load_checkpoint` "
            f"call. To reproduce: re-run under {stored_scheme!r}.",
            UserWarning,
            stacklevel=2,
        )

    return state, grid, metadata


def _remove_hermitian_ghost(state: KRMHDState, filename: str) -> KRMHDState:
    """Project out an anti-Hermitian ghost on the kx=0/Nyquist planes, with a warning.

    The share is measured against each field's total stored power, which stays
    robust when the paired planes hold little power, so round-off on a clean state
    is far below HERMITIAN_GHOST_TOLERANCE and the state is returned untouched.
    Arrays that do not match the grid (possible with validate_grid=False) are left
    alone.
    """
    Nx = state.grid.Nx
    fields = {"z_plus": state.z_plus, "z_minus": state.z_minus, "g": state.g}
    if any(arr.shape[2] != Nx // 2 + 1 for arr in fields.values()):
        return state

    ghost_share = {
        name: float(anti_hermitian_fraction(arr, Nx, relative_to="total"))
        for name, arr in fields.items()
    }
    if max(ghost_share.values()) <= HERMITIAN_GHOST_TOLERANCE:
        return state

    plane_share = {name: float(anti_hermitian_fraction(arr, Nx)) for name, arr in fields.items()}
    summary = ", ".join(
        f"{name} {ghost_share[name]:.3g} ({plane_share[name]:.3g} of kx=0/Nyquist power)"
        for name in fields
    )
    warnings.warn(
        f"Checkpoint {filename!r} has an anti-Hermitian part on the "
        f"kx=0/Nyquist planes (share of stored power: {summary}), "
        f"most likely written before the fixes for issues #156/#165. "
        f"irfftn never saw it, but Fourier-space diagnostics counted "
        f"it. It has been projected out; real-space fields are "
        f"unchanged. Pass enforce_hermitian=False to load the raw arrays.",
        UserWarning,
        stacklevel=3,  # point at load_checkpoint's caller
    )
    return enforce_hermitian_state(state)


def _validate_scheme(scheme: str, *, kwarg_name: str) -> None:
    """Reject typos / unknown integrators at the save/load boundary."""
    if scheme not in SUPPORTED_SCHEMES:
        raise ValueError(
            f"{kwarg_name}={scheme!r} is not a recognised gandalf_step "
            f"integrator. Expected one of {sorted(SUPPORTED_SCHEMES)}."
        )


def _decode_attr(value: Any) -> Any:
    """Coerce bytes -> str so HDF5 string attributes round-trip as str under h5py < 3.0."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def save_timeseries(
    history: EnergyHistory,
    filename: str,
    metadata: Optional[Dict[str, Any]] = None,
    overwrite: bool = False,
) -> None:
    """Save an EnergyHistory to HDF5 as float64 (layout in the module docstring).

    Raises:
        FileExistsError: if the file exists and overwrite=False.
        ValueError: if the history is empty.
    """
    filepath = Path(filename)

    if filepath.exists() and not overwrite:
        raise FileExistsError(
            f"Timeseries file '{filename}' already exists. "
            "Use overwrite=True to replace it."
        )

    if len(history.times) == 0:
        raise ValueError("Cannot save empty EnergyHistory")

    filepath.parent.mkdir(parents=True, exist_ok=True)

    times = np.array(history.times, dtype=np.float64)
    E_magnetic = np.array(history.E_magnetic, dtype=np.float64)
    E_kinetic = np.array(history.E_kinetic, dtype=np.float64)
    E_total = np.array(history.E_total, dtype=np.float64)

    with h5py.File(filename, 'w') as f:
        f.create_dataset('times', data=times, compression='gzip',
                        compression_opts=COMPRESSION_LEVEL)
        f.create_dataset('E_magnetic', data=E_magnetic, compression='gzip',
                        compression_opts=COMPRESSION_LEVEL)
        f.create_dataset('E_kinetic', data=E_kinetic, compression='gzip',
                        compression_opts=COMPRESSION_LEVEL)
        f.create_dataset('E_total', data=E_total, compression='gzip',
                        compression_opts=COMPRESSION_LEVEL)

        f.attrs['version'] = IO_FORMAT_VERSION
        f.attrs['timestamp'] = datetime.now().isoformat()
        f.attrs['n_timesteps'] = len(times)
        f.attrs['t_start'] = float(times[0])
        f.attrs['t_end'] = float(times[-1])

        if metadata is not None:
            for key, value in metadata.items():
                try:
                    f.attrs[key] = value
                except (TypeError, ValueError):
                    f.attrs[key] = str(value)


def load_timeseries(filename: str) -> Tuple[EnergyHistory, Dict[str, Any]]:
    """Load an EnergyHistory saved by save_timeseries: returns (history, metadata).

    Raises:
        FileNotFoundError: if the file does not exist.
    """
    filepath = Path(filename)

    if not filepath.exists():
        raise FileNotFoundError(f"Timeseries file '{filename}' not found")

    with h5py.File(filename, 'r') as f:
        version = f.attrs.get('version', 'unknown')
        if version != IO_FORMAT_VERSION:
            warnings.warn(
                f"Timeseries file version ({version}) differs from current "
                f"version ({IO_FORMAT_VERSION}). Loading may fail or produce "
                "unexpected results.",
                UserWarning
            )

        history = EnergyHistory(
            times=f['times'][:].tolist(),
            E_magnetic=f['E_magnetic'][:].tolist(),
            E_kinetic=f['E_kinetic'][:].tolist(),
            E_total=f['E_total'][:].tolist(),
        )

        metadata = dict(f.attrs)

    return history, metadata


def save_turbulence_diagnostics(
    diagnostics_list: list[TurbulenceDiagnostics],
    filename: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Save a list of TurbulenceDiagnostics (Issue #82) to HDF5, overwriting the file.

    One float dataset per TurbulenceDiagnostics field, with time stored as times.
    """
    times = np.array([d.time for d in diagnostics_list])
    max_velocity = np.array([d.max_velocity for d in diagnostics_list])
    cfl_number = np.array([d.cfl_number for d in diagnostics_list])
    max_nonlinear = np.array([d.max_nonlinear for d in diagnostics_list])
    energy_highk = np.array([d.energy_highk for d in diagnostics_list])
    critical_balance_ratio = np.array([d.critical_balance_ratio for d in diagnostics_list])
    energy_total = np.array([d.energy_total for d in diagnostics_list])

    with h5py.File(filename, 'w') as f:
        f.create_dataset('times', data=times, compression='gzip', compression_opts=COMPRESSION_LEVEL)
        f.create_dataset('max_velocity', data=max_velocity, compression='gzip', compression_opts=COMPRESSION_LEVEL)
        f.create_dataset('cfl_number', data=cfl_number, compression='gzip', compression_opts=COMPRESSION_LEVEL)
        f.create_dataset('max_nonlinear', data=max_nonlinear, compression='gzip', compression_opts=COMPRESSION_LEVEL)
        f.create_dataset('energy_highk', data=energy_highk, compression='gzip', compression_opts=COMPRESSION_LEVEL)
        f.create_dataset('critical_balance_ratio', data=critical_balance_ratio, compression='gzip', compression_opts=COMPRESSION_LEVEL)
        f.create_dataset('energy_total', data=energy_total, compression='gzip', compression_opts=COMPRESSION_LEVEL)

        f.attrs['format_version'] = IO_FORMAT_VERSION
        f.attrs['created_at'] = datetime.now().isoformat()
        f.attrs['n_samples'] = len(diagnostics_list)
        if len(diagnostics_list) > 0:
            f.attrs['time_start'] = float(times[0])
            f.attrs['time_end'] = float(times[-1])

        if metadata:
            for key, value in metadata.items():
                f.attrs[key] = value


def load_turbulence_diagnostics(filename: str) -> Tuple[list[TurbulenceDiagnostics], Dict[str, Any]]:
    """Load diagnostics saved by save_turbulence_diagnostics: returns (list, metadata).

    Raises:
        FileNotFoundError: if the file does not exist.
    """
    if not Path(filename).exists():
        raise FileNotFoundError(f"Turbulence diagnostics file not found: {filename}")

    with h5py.File(filename, 'r') as f:
        version = f.attrs.get('format_version', 'unknown')
        if version != IO_FORMAT_VERSION:
            warnings.warn(
                f"Turbulence diagnostics file version ({version}) differs from current "
                f"version ({IO_FORMAT_VERSION}). Loading may fail or produce "
                "unexpected results.",
                UserWarning
            )

        times = f['times'][:]
        max_velocity = f['max_velocity'][:]
        cfl_number = f['cfl_number'][:]
        max_nonlinear = f['max_nonlinear'][:]
        energy_highk = f['energy_highk'][:]
        critical_balance_ratio = f['critical_balance_ratio'][:]
        energy_total = f['energy_total'][:]

        diagnostics_list = [
            TurbulenceDiagnostics(
                time=float(times[i]),
                max_velocity=float(max_velocity[i]),
                cfl_number=float(cfl_number[i]),
                max_nonlinear=float(max_nonlinear[i]),
                energy_highk=float(energy_highk[i]),
                critical_balance_ratio=float(critical_balance_ratio[i]),
                energy_total=float(energy_total[i]),
            )
            for i in range(len(times))
        ]

        metadata = dict(f.attrs)

    return diagnostics_list, metadata
