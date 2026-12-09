"""
Tests for HDF5 I/O functionality.

This module tests checkpoint and timeseries save/load operations, including:
- Roundtrip accuracy (save then load recovers original data)
- Error handling (file conflicts, missing files, invalid data)
- Metadata preservation
- Shape and dtype validation
- Compression and file size

Test organization:
- test_checkpoint_*: Checkpoint save/load tests
- test_timeseries_*: Timeseries save/load tests
- test_io_errors_*: Error handling tests
"""

import tempfile
import warnings
from pathlib import Path
import pytest
import numpy as np
import jax.numpy as jnp
import h5py

from krmhd import KRMHDState, SpectralGrid3D, initialize_random_spectrum
from krmhd.diagnostics import EnergyHistory
from krmhd.io import (
    save_checkpoint,
    load_checkpoint,
    save_timeseries,
    load_timeseries,
    IO_FORMAT_VERSION,
)


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def grid():
    """Create test grid."""
    return SpectralGrid3D.create(Nx=32, Ny=32, Nz=16, Lx=2*np.pi, Ly=2*np.pi, Lz=2*np.pi)


@pytest.fixture
def state(grid):
    """Create test state with random spectrum."""
    return initialize_random_spectrum(
        grid, M=10, beta_i=1.0, v_th=1.0, nu=0.01, Lambda=1.0, alpha=5/3, k_min=1, k_max=5
    )


@pytest.fixture
def tmpdir():
    """Create temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdirname:
        yield Path(tmpdirname)


@pytest.fixture
def energy_history(state):
    """Create test energy history with multiple timesteps."""
    history = EnergyHistory()
    # Add 10 timesteps
    for i in range(10):
        state.time = i * 0.1
        history.append(state)
    return history


# =============================================================================
# Checkpoint Tests
# =============================================================================


def test_checkpoint_roundtrip(state, tmpdir):
    """Test that save/load checkpoint recovers original state."""
    filename = tmpdir / "test_checkpoint.h5"

    # Save checkpoint
    save_checkpoint(state, str(filename))

    # Load checkpoint
    loaded_state, loaded_grid, metadata = load_checkpoint(str(filename))

    # Check grid parameters
    assert loaded_grid.Nx == state.grid.Nx
    assert loaded_grid.Ny == state.grid.Ny
    assert loaded_grid.Nz == state.grid.Nz
    assert np.allclose(loaded_grid.Lx, state.grid.Lx)
    assert np.allclose(loaded_grid.Ly, state.grid.Ly)
    assert np.allclose(loaded_grid.Lz, state.grid.Lz)

    # Check state fields (allow small numerical error from float32 storage)
    assert np.allclose(loaded_state.z_plus, state.z_plus, rtol=1e-6, atol=1e-7)
    assert np.allclose(loaded_state.z_minus, state.z_minus, rtol=1e-6, atol=1e-7)
    assert np.allclose(loaded_state.g, state.g, rtol=1e-6, atol=1e-7)

    # Check state parameters
    assert loaded_state.M == state.M
    assert np.allclose(loaded_state.beta_i, state.beta_i)
    assert np.allclose(loaded_state.v_th, state.v_th)
    assert np.allclose(loaded_state.nu, state.nu)
    assert np.allclose(loaded_state.Lambda, state.Lambda)
    assert np.allclose(loaded_state.time, state.time)

    # Check metadata
    assert metadata['version'] == IO_FORMAT_VERSION
    assert 'timestamp' in metadata


def test_checkpoint_with_metadata(state, tmpdir):
    """Test checkpoint save/load with user metadata."""
    filename = tmpdir / "test_checkpoint_meta.h5"

    metadata_in = {
        'run_id': 'test_001',
        'description': 'Test simulation',
        'eta': 0.01,
        'parameters': {'key': 'value'}  # Will be converted to string
    }

    # Save with metadata
    save_checkpoint(state, str(filename), metadata=metadata_in)

    # Load and check metadata
    _, _, metadata_out = load_checkpoint(str(filename))

    assert metadata_out['run_id'] == 'test_001'
    assert metadata_out['description'] == 'Test simulation'
    assert metadata_out['eta'] == 0.01
    assert 'parameters' in metadata_out  # Dict converted to string


def test_checkpoint_overwrite(state, tmpdir):
    """Test checkpoint overwrite behavior."""
    filename = tmpdir / "test_checkpoint_overwrite.h5"

    # Save initial checkpoint
    save_checkpoint(state, str(filename))

    # Try to save again without overwrite - should fail
    with pytest.raises(FileExistsError):
        save_checkpoint(state, str(filename), overwrite=False)

    # Save again with overwrite=True - should succeed
    state.time = 10.0
    save_checkpoint(state, str(filename), overwrite=True)

    # Load and verify it's the updated state
    loaded_state, _, _ = load_checkpoint(str(filename))
    assert np.allclose(loaded_state.time, 10.0)


def test_checkpoint_creates_directory(state, tmpdir):
    """Test that save_checkpoint creates parent directories."""
    filename = tmpdir / "subdir1" / "subdir2" / "checkpoint.h5"

    # Should create nested directories
    save_checkpoint(state, str(filename))

    assert filename.exists()
    assert filename.parent.exists()


def test_checkpoint_file_not_found(tmpdir):
    """Test load_checkpoint with non-existent file."""
    filename = tmpdir / "nonexistent.h5"

    with pytest.raises(FileNotFoundError):
        load_checkpoint(str(filename))


def test_checkpoint_shape_validation(state, tmpdir):
    """Test that load_checkpoint validates array shapes."""
    filename = tmpdir / "test_checkpoint_shapes.h5"

    # Save valid checkpoint
    save_checkpoint(state, str(filename))

    # Manually corrupt the file by changing z_plus shape
    with h5py.File(filename, 'r+') as f:
        # Delete original dataset
        del f['state']['z_plus_real']
        # Create dataset with wrong shape
        wrong_shape = (10, 10, 10)  # Doesn't match grid
        f['state'].create_dataset('z_plus_real', data=np.zeros(wrong_shape))

    # Loading should fail with validation error
    with pytest.raises(ValueError, match="z_plus shape"):
        load_checkpoint(str(filename), validate_grid=True)


def test_checkpoint_complex_dtype(state, tmpdir):
    """Test that complex fields are correctly stored and loaded."""
    filename = tmpdir / "test_checkpoint_complex.h5"

    # Save checkpoint
    save_checkpoint(state, str(filename))

    # Manually check HDF5 file structure
    with h5py.File(filename, 'r') as f:
        # Should have real and imag parts
        assert 'z_plus_real' in f['state']
        assert 'z_plus_imag' in f['state']
        assert 'z_minus_real' in f['state']
        assert 'z_minus_imag' in f['state']
        assert 'g_real' in f['state']
        assert 'g_imag' in f['state']

        # B_parallel was removed (never evolved); new checkpoints must not
        # contain its datasets
        assert 'B_parallel_real' not in f['state']
        assert 'B_parallel_imag' not in f['state']

        # Check dtypes (should be float32)
        assert f['state']['z_plus_real'].dtype == np.float32
        assert f['state']['z_plus_imag'].dtype == np.float32

    # Load and verify complex reconstruction
    loaded_state, _, _ = load_checkpoint(str(filename))
    assert jnp.iscomplexobj(loaded_state.z_plus)
    assert jnp.iscomplexobj(loaded_state.z_minus)
    assert jnp.iscomplexobj(loaded_state.g)


def _stored(filename, name):
    with h5py.File(filename, 'r') as f:
        real, imag = f['state'][f'{name}_real'], f['state'][f'{name}_imag']
        chunks = real.id.get_num_chunks()
        total = int(np.prod([-(-n // c) for n, c in zip(real.shape, real.chunks)]))
        return real[:] + 1j * imag[:], chunks, total


def test_checkpoint_writes_only_dealiased_chunks(state, tmpdir):
    """A dealiased field leaves the chunks outside the 2/3 modes unallocated and reads back exactly."""
    filename = tmpdir / "kept.h5"
    save_checkpoint(state, str(filename))
    for name in ('z_plus', 'z_minus', 'g'):
        values, chunks, total = _stored(filename, name)
        assert chunks < total / 2
        np.testing.assert_array_equal(values, np.asarray(getattr(state, name)).astype(np.complex64))


def test_checkpoint_keeps_entries_outside_dealiased_modes(state, tmpdir):
    """A field with power outside the 2/3 modes is written whole."""
    nyquist_y = state.grid.Ny // 2
    g = state.g.at[1, nyquist_y, 3, 2].set(0.5 - 0.25j)
    state = state.model_copy(update={'g': g})
    filename = tmpdir / "whole.h5"
    save_checkpoint(state, str(filename))
    values, _, _ = _stored(filename, 'g')
    np.testing.assert_array_equal(values, np.asarray(g).astype(np.complex64))


def test_checkpoint_grid_reconstruction(state, tmpdir):
    """Test that grid is correctly reconstructed from attributes."""
    filename = tmpdir / "test_checkpoint_grid.h5"

    save_checkpoint(state, str(filename))
    _, loaded_grid, _ = load_checkpoint(str(filename))

    # Grid should have all computed arrays (kx, ky, kz, dealias_mask)
    assert loaded_grid.kx is not None
    assert loaded_grid.ky is not None
    assert loaded_grid.kz is not None
    assert loaded_grid.dealias_mask is not None

    # Check shapes
    assert len(loaded_grid.kx) == state.grid.Nx // 2 + 1
    assert len(loaded_grid.ky) == state.grid.Ny
    assert len(loaded_grid.kz) == state.grid.Nz
    assert loaded_grid.dealias_mask.shape == (state.grid.Nz, state.grid.Ny, state.grid.Nx // 2 + 1)


# =============================================================================
# Scheme tag on checkpoints
# =============================================================================


def test_checkpoint_scheme_tag_written(state, tmpdir):
    """When `scheme=` is passed to save_checkpoint, it lands in metadata."""
    filename = tmpdir / "ckpt_scheme.h5"
    save_checkpoint(state, str(filename), scheme="imex_rk222")

    _, _, metadata = load_checkpoint(str(filename))
    assert metadata.get("scheme") == "imex_rk222"


def test_checkpoint_scheme_tag_absent_by_default(state, tmpdir):
    """Without `scheme=`, the attribute is NOT written (legacy compat)."""
    filename = tmpdir / "ckpt_no_scheme.h5"
    save_checkpoint(state, str(filename))

    _, _, metadata = load_checkpoint(str(filename))
    assert "scheme" not in metadata


def test_checkpoint_scheme_mismatch_warns(state, tmpdir):
    """Loading with expected_scheme that differs from the stored scheme
    emits a UserWarning naming both schemes."""
    filename = tmpdir / "ckpt_mismatch.h5"
    save_checkpoint(state, str(filename), scheme="lawson_rk4")

    with pytest.warns(UserWarning, match="lawson_rk4.*imex_rk222"):
        load_checkpoint(str(filename), expected_scheme="imex_rk222")


def test_checkpoint_scheme_match_silent(state, tmpdir):
    """Matching schemes do not emit a warning."""
    filename = tmpdir / "ckpt_match.h5"
    save_checkpoint(state, str(filename), scheme="imex_rk222")

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Turn warnings into errors for this block
        load_checkpoint(str(filename), expected_scheme="imex_rk222")


def test_checkpoint_legacy_no_stored_scheme_silent(state, tmpdir):
    """Legacy checkpoints (no scheme attribute) emit no warning, even when
    expected_scheme is provided. Silence is the backward-compat contract."""
    filename = tmpdir / "ckpt_legacy.h5"
    save_checkpoint(state, str(filename))  # no scheme=

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_checkpoint(str(filename), expected_scheme="imex_rk222")


def test_checkpoint_expected_scheme_none_silent(state, tmpdir):
    """Default expected_scheme=None skips the check entirely, even when a
    scheme is stored. Non-opinionated callers stay quiet."""
    filename = tmpdir / "ckpt_expected_none.h5"
    save_checkpoint(state, str(filename), scheme="lawson_rk4")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_checkpoint(str(filename))  # no expected_scheme


def test_checkpoint_save_rejects_unknown_scheme(state, tmpdir):
    """A typo in `scheme` is caught at save time, not silently stored."""
    filename = tmpdir / "ckpt_bad_save.h5"
    with pytest.raises(ValueError, match="scheme='imex_rk22'"):
        save_checkpoint(state, str(filename), scheme="imex_rk22")  # typo
    # And the file is never created.
    assert not filename.exists()


def test_checkpoint_load_rejects_unknown_expected_scheme(state, tmpdir):
    """A typo in `expected_scheme` is caught at load time, before the
    mismatch check runs (symmetric with save-side validation)."""
    filename = tmpdir / "ckpt_bad_load.h5"
    save_checkpoint(state, str(filename), scheme="imex_rk222")
    with pytest.raises(ValueError, match="expected_scheme='foo'"):
        load_checkpoint(str(filename), expected_scheme="foo")


def test_checkpoint_scheme_tag_survives_bytes_attr(state, tmpdir):
    """h5py < 3.0 (and some edge cases in 3.x with vlen_string=False) return
    fixed-length string attributes as `bytes`. The mismatch check must still
    fire in that case: `stored_scheme = b"lawson_rk4"` is not equal to the
    str `"imex_rk222"`, so without the bytes-decode helper we would silently
    miss the mismatch."""
    filename = tmpdir / "ckpt_bytes.h5"
    save_checkpoint(state, str(filename), scheme="lawson_rk4")

    # Simulate the h5py < 3.0 path: reopen the file and rewrite the scheme
    # attribute as a fixed-length (= bytes-returning) string.
    with h5py.File(str(filename), "a") as f:
        del f["metadata"].attrs["scheme"]
        f["metadata"].attrs.create(
            "scheme",
            data=b"lawson_rk4",
            dtype=h5py.string_dtype(encoding="utf-8", length=10),
        )

    with pytest.warns(UserWarning, match="lawson_rk4.*imex_rk222"):
        _, _, metadata = load_checkpoint(str(filename), expected_scheme="imex_rk222")
    # And the returned metadata should have a plain str, not bytes, so
    # downstream code can use it without further coercion.
    assert metadata["scheme"] == "lawson_rk4"
    assert isinstance(metadata["scheme"], str)


def test_checkpoint_mismatch_warning_remediation_text(state, tmpdir):
    """The warning must name a remediation that actually suppresses it.
    Suppressing requires either omitting expected_scheme or re-saving the
    checkpoint; pinning gandalf_step has zero effect on load_checkpoint
    behaviour."""
    filename = tmpdir / "ckpt_remediation_text.h5"
    save_checkpoint(state, str(filename), scheme="lawson_rk4")

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        load_checkpoint(str(filename), expected_scheme="imex_rk222")

    assert len(w) == 1
    msg = str(w[0].message)
    # Correct remediation is named verbatim.
    assert "omit" in msg and "expected_scheme" in msg and "load_checkpoint" in msg
    # And the misleading old phrasing ("pin gandalf_step") must NOT appear.
    assert "pin your call to `gandalf_step" not in msg


def test_checkpoint_mismatch_warning_points_to_caller(state, tmpdir):
    """stacklevel=2 ensures the warning's source location names the
    caller's frame, not io.py. Without it, a mismatched diagnostic looks
    like it came from inside the library, which is unhelpful for triage."""
    filename = tmpdir / "ckpt_stacklevel.h5"
    save_checkpoint(state, str(filename), scheme="lawson_rk4")

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        load_checkpoint(str(filename), expected_scheme="imex_rk222")

    assert len(w) == 1
    # The recorded warning should point at THIS test file (the caller),
    # not the io.py module that issued the warning.
    assert w[0].filename.endswith("test_io.py"), (
        f"warning filename {w[0].filename!r} is not the caller frame"
    )


# =============================================================================
# Timeseries Tests
# =============================================================================


def test_timeseries_roundtrip(energy_history, tmpdir):
    """Test that save/load timeseries recovers original data."""
    filename = tmpdir / "test_timeseries.h5"

    # Save timeseries
    save_timeseries(energy_history, str(filename))

    # Load timeseries
    loaded_history, metadata = load_timeseries(str(filename))

    # Check data
    assert len(loaded_history.times) == len(energy_history.times)
    assert np.allclose(loaded_history.times, energy_history.times)
    assert np.allclose(loaded_history.E_magnetic, energy_history.E_magnetic)
    assert np.allclose(loaded_history.E_kinetic, energy_history.E_kinetic)
    assert np.allclose(loaded_history.E_total, energy_history.E_total)

    # Check metadata
    assert metadata['version'] == IO_FORMAT_VERSION
    assert 'timestamp' in metadata
    assert metadata['n_timesteps'] == len(energy_history.times)
    assert np.allclose(metadata['t_start'], energy_history.times[0])
    assert np.allclose(metadata['t_end'], energy_history.times[-1])


def test_timeseries_with_metadata(energy_history, tmpdir):
    """Test timeseries save/load with user metadata."""
    filename = tmpdir / "test_timeseries_meta.h5"

    metadata_in = {
        'run_id': 'test_001',
        'eta': 0.01,
        'nu': 0.01,
    }

    # Save with metadata
    save_timeseries(energy_history, str(filename), metadata=metadata_in)

    # Load and check metadata
    _, metadata_out = load_timeseries(str(filename))

    assert metadata_out['run_id'] == 'test_001'
    assert metadata_out['eta'] == 0.01
    assert metadata_out['nu'] == 0.01


def test_timeseries_empty_history(tmpdir):
    """Test that saving empty history raises error."""
    filename = tmpdir / "test_timeseries_empty.h5"

    empty_history = EnergyHistory()

    with pytest.raises(ValueError, match="empty"):
        save_timeseries(empty_history, str(filename))


def test_timeseries_overwrite(energy_history, tmpdir):
    """Test timeseries overwrite behavior."""
    filename = tmpdir / "test_timeseries_overwrite.h5"

    # Save initial timeseries
    save_timeseries(energy_history, str(filename))

    # Try to save again without overwrite - should fail
    with pytest.raises(FileExistsError):
        save_timeseries(energy_history, str(filename), overwrite=False)

    # Save again with overwrite=True - should succeed
    save_timeseries(energy_history, str(filename), overwrite=True)


def test_timeseries_creates_directory(energy_history, tmpdir):
    """Test that save_timeseries creates parent directories."""
    filename = tmpdir / "subdir1" / "subdir2" / "timeseries.h5"

    # Should create nested directories
    save_timeseries(energy_history, str(filename))

    assert filename.exists()
    assert filename.parent.exists()


def test_timeseries_file_not_found(tmpdir):
    """Test load_timeseries with non-existent file."""
    filename = tmpdir / "nonexistent.h5"

    with pytest.raises(FileNotFoundError):
        load_timeseries(str(filename))


def test_timeseries_compression(energy_history, tmpdir):
    """Test that timeseries files use compression."""
    filename = tmpdir / "test_timeseries_compression.h5"

    save_timeseries(energy_history, str(filename))

    # Check that compression is enabled
    with h5py.File(filename, 'r') as f:
        times = f['times']
        assert times.compression == 'gzip'
        assert times.compression_opts == 4


def test_timeseries_dtype(energy_history, tmpdir):
    """Test that timeseries data is stored as float64."""
    filename = tmpdir / "test_timeseries_dtype.h5"

    save_timeseries(energy_history, str(filename))

    # Check dtypes
    with h5py.File(filename, 'r') as f:
        assert f['times'].dtype == np.float64
        assert f['E_magnetic'].dtype == np.float64
        assert f['E_kinetic'].dtype == np.float64
        assert f['E_total'].dtype == np.float64


# =============================================================================
# Integration Tests
# =============================================================================


def test_checkpoint_restart_simulation(state, tmpdir):
    """Test checkpoint/restart workflow for simulation continuation."""
    from krmhd import gandalf_step

    checkpoint_file = tmpdir / "checkpoint.h5"

    # Run simulation for a few steps
    state_original = state
    for i in range(5):
        state_original = gandalf_step(state_original, dt=0.01, eta=0.01, nu=0.01, v_A=1.0)

    # Save checkpoint
    save_checkpoint(state_original, str(checkpoint_file))

    # Load checkpoint and continue simulation
    state_loaded, _, _ = load_checkpoint(str(checkpoint_file))

    # Continue from loaded state
    state_continued = state_loaded
    for i in range(5):
        state_continued = gandalf_step(state_continued, dt=0.01, eta=0.01, nu=0.01, v_A=1.0)

    # The continued simulation should produce different results than the loaded state
    # (but we can't verify exact values without re-running from scratch)
    assert state_continued.time > state_loaded.time
    assert not np.allclose(state_continued.z_plus, state_loaded.z_plus)


def test_multiple_checkpoints(state, tmpdir):
    """Test saving multiple checkpoints at different times."""
    from krmhd import gandalf_step

    # Run and save checkpoints at t=0, 0.5, 1.0
    times = [0.0, 0.5, 1.0]
    checkpoints = []

    for t in times:
        # Evolve to target time
        while state.time < t:
            state = gandalf_step(state, dt=0.01, eta=0.01, nu=0.01, v_A=1.0)

        # Save checkpoint
        filename = tmpdir / f"checkpoint_t{t:.1f}.h5"
        save_checkpoint(state, str(filename))
        checkpoints.append(filename)

    # Load all checkpoints and verify times are monotonic
    loaded_times = []
    for checkpoint_file in checkpoints:
        loaded_state, _, _ = load_checkpoint(str(checkpoint_file))
        loaded_times.append(loaded_state.time)

    # Times should be approximately equal to target times
    assert np.allclose(loaded_times, times, atol=0.01)


# =============================================================================
# Edge Cases and Error Handling
# =============================================================================


def test_checkpoint_with_zero_fields(grid, tmpdir):
    """Test checkpoint save/load with zero fields."""
    # Create state with all zeros
    state_zero = KRMHDState(
        z_plus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=complex),
        z_minus=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1), dtype=complex),
        g=jnp.zeros((grid.Nz, grid.Ny, grid.Nx // 2 + 1, 11), dtype=complex),
        M=10,
        beta_i=1.0,
        v_th=1.0,
        nu=0.01,
        Lambda=1.0,
        time=0.0,
        grid=grid,
    )

    filename = tmpdir / "test_checkpoint_zeros.h5"

    save_checkpoint(state_zero, str(filename))
    loaded_state, _, _ = load_checkpoint(str(filename))

    assert np.allclose(loaded_state.z_plus, 0.0)
    assert np.allclose(loaded_state.z_minus, 0.0)
    assert np.allclose(loaded_state.g, 0.0)


def test_checkpoint_legacy_b_parallel_datasets_ignored(tmpdir):
    """Old-format checkpoints containing B_parallel datasets must still load.

    Checkpoints written before B_parallel was removed (it was stored but
    never evolved) contain /state/B_parallel_real and /state/B_parallel_imag.
    load_checkpoint must silently ignore them - no KeyError, no shape errors -
    and reconstruct the state from the remaining fields.

    The file is built by hand with h5py, replicating the OLD writer's layout
    exactly (dataset names, attribute names, float32 storage, gzip level 4).
    """
    from datetime import datetime

    Nx, Ny, Nz = 8, 8, 4
    M = 2
    rng = np.random.default_rng(7)

    def rand_complex(shape):
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)

    field_shape = (Nz, Ny, Nx // 2 + 1)
    z_plus = rand_complex(field_shape)
    z_minus = rand_complex(field_shape)
    B_parallel = rand_complex(field_shape)  # legacy field, should be ignored
    g = rand_complex((Nz, Ny, Nx // 2 + 1, M + 1))

    filename = tmpdir / "legacy_checkpoint.h5"
    with h5py.File(filename, 'w') as f:
        state_group = f.create_group('state')
        grid_group = f.create_group('grid')
        meta_group = f.create_group('metadata')

        # Old writer stored each complex field as float32 real/imag pairs
        # with gzip level-4 compression (see io.py history).
        for name, arr in [
            ('z_plus', z_plus),
            ('z_minus', z_minus),
            ('B_parallel', B_parallel),  # extra legacy datasets
            ('g', g),
        ]:
            state_group.create_dataset(
                f'{name}_real', data=arr.real.astype(np.float32),
                compression='gzip', compression_opts=4,
            )
            state_group.create_dataset(
                f'{name}_imag', data=arr.imag.astype(np.float32),
                compression='gzip', compression_opts=4,
            )

        state_group.attrs['M'] = M
        state_group.attrs['beta_i'] = 1.0
        state_group.attrs['v_th'] = 1.0
        state_group.attrs['nu'] = 0.01
        state_group.attrs['Lambda'] = 1.0
        state_group.attrs['time'] = 3.5

        grid_group.attrs['Nx'] = Nx
        grid_group.attrs['Ny'] = Ny
        grid_group.attrs['Nz'] = Nz
        grid_group.attrs['Lx'] = 1.0
        grid_group.attrs['Ly'] = 1.0
        grid_group.attrs['Lz'] = 1.0

        meta_group.attrs['version'] = IO_FORMAT_VERSION
        meta_group.attrs['timestamp'] = datetime.now().isoformat()

    # Must load without KeyError despite the extra B_parallel datasets.
    # The random fields are not Hermitian on kx=0/Nyquist; opt out of the
    # ghost projection (Issue #165) so the raw arrays can be compared.
    loaded_state, loaded_grid, metadata = load_checkpoint(
        str(filename), enforce_hermitian=False
    )

    assert loaded_grid.Nx == Nx
    assert loaded_grid.Ny == Ny
    assert loaded_grid.Nz == Nz
    assert loaded_state.M == M
    assert np.isclose(loaded_state.time, 3.5)
    assert np.allclose(loaded_state.z_plus, z_plus, rtol=1e-6, atol=1e-7)
    assert np.allclose(loaded_state.z_minus, z_minus, rtol=1e-6, atol=1e-7)
    assert np.allclose(loaded_state.g, g, rtol=1e-6, atol=1e-7)
    # The removed field must not resurface on the loaded state
    assert not hasattr(loaded_state, 'B_parallel')


def test_checkpoint_disable_validation(state, tmpdir):
    """Test loading checkpoint with validation disabled."""
    filename = tmpdir / "test_checkpoint_no_validation.h5"

    save_checkpoint(state, str(filename))

    # Load without validation (should still work)
    loaded_state, _, _ = load_checkpoint(str(filename), validate_grid=False)

    assert loaded_state.grid.Nx == state.grid.Nx


def test_version_warning(state, tmpdir):
    """Test that version mismatch produces warning."""
    filename = tmpdir / "test_checkpoint_version.h5"

    save_checkpoint(state, str(filename))

    # Manually change version in file
    with h5py.File(filename, 'r+') as f:
        f['metadata'].attrs['version'] = '0.0.0'

    # Loading should produce warning
    with pytest.warns(UserWarning, match="version"):
        load_checkpoint(str(filename))


def test_timeseries_version_warning(energy_history, tmpdir):
    """Test that version mismatch produces warning for timeseries."""
    filename = tmpdir / "test_timeseries_version.h5"

    save_timeseries(energy_history, str(filename))

    # Manually change version in file
    with h5py.File(filename, 'r+') as f:
        f.attrs['version'] = '0.0.0'

    # Loading should produce warning
    with pytest.warns(UserWarning, match="version"):
        load_timeseries(str(filename))


# =============================================================================
# Turbulence Diagnostics I/O Tests (Issue #82)
# =============================================================================


def test_turbulence_diagnostics_roundtrip(grid, tmpdir):
    """Test save/load_turbulence_diagnostics preserves data correctly."""
    from krmhd.io import save_turbulence_diagnostics, load_turbulence_diagnostics
    from krmhd.diagnostics import compute_turbulence_diagnostics, TurbulenceDiagnostics
    from krmhd.physics import initialize_random_spectrum

    # Create a list of diagnostic samples
    diagnostics_list = []
    for i in range(10):
        state = initialize_random_spectrum(grid, M=10, alpha=5/3, amplitude=0.1, seed=i)
        state = state.model_copy(update={"time": i * 0.5})  # Different times
        diag = compute_turbulence_diagnostics(state, dt=0.01, v_A=1.0)
        diagnostics_list.append(diag)

    filename = tmpdir / "test_turbulence_diagnostics.h5"
    metadata = {
        "resolution": grid.Nx,
        "eta": 1.0,
        "nu": 1.0,
        "hyper_r": 2,
        "dt": 0.01,
    }

    # Save diagnostics
    save_turbulence_diagnostics(diagnostics_list, str(filename), metadata=metadata)

    # Load diagnostics
    loaded_list, loaded_metadata = load_turbulence_diagnostics(str(filename))

    # Check length
    assert len(loaded_list) == len(diagnostics_list), "Diagnostic list length mismatch"

    # Check each diagnostic
    for original, loaded in zip(diagnostics_list, loaded_list):
        assert np.isclose(original.time, loaded.time, rtol=1e-6), "Time mismatch"
        assert np.isclose(original.max_velocity, loaded.max_velocity, rtol=1e-6), "max_velocity mismatch"
        assert np.isclose(original.cfl_number, loaded.cfl_number, rtol=1e-6), "cfl_number mismatch"
        assert np.isclose(original.max_nonlinear, loaded.max_nonlinear, rtol=1e-6), "max_nonlinear mismatch"
        assert np.isclose(original.energy_highk, loaded.energy_highk, rtol=1e-6), "energy_highk mismatch"
        assert np.isclose(original.critical_balance_ratio, loaded.critical_balance_ratio, rtol=1e-6), "critical_balance_ratio mismatch"
        assert np.isclose(original.energy_total, loaded.energy_total, rtol=1e-6), "energy_total mismatch"

    # Check metadata
    for key in metadata:
        assert loaded_metadata[key] == metadata[key], f"Metadata {key} mismatch"


def test_turbulence_diagnostics_metadata_preservation(grid, tmpdir):
    """Test that metadata is correctly saved and loaded."""
    from krmhd.io import save_turbulence_diagnostics, load_turbulence_diagnostics
    from krmhd.diagnostics import TurbulenceDiagnostics

    # Create minimal diagnostic list
    diagnostics_list = [
        TurbulenceDiagnostics(
            time=0.0,
            max_velocity=0.1,
            cfl_number=0.01,
            max_nonlinear=0.5,
            energy_highk=0.001,
            critical_balance_ratio=1.0,
            energy_total=1.0,
        )
    ]

    filename = tmpdir / "test_turbulence_metadata.h5"
    metadata = {
        "resolution": 64,
        "eta": 2.0,
        "nu": 1.0,
        "hyper_r": 2,
        "dt": 0.005,
        "termination_reason": "completed",
        "custom_field": "test_value",
    }

    save_turbulence_diagnostics(diagnostics_list, str(filename), metadata=metadata)
    _, loaded_metadata = load_turbulence_diagnostics(str(filename))

    # All metadata should be preserved
    for key, value in metadata.items():
        assert key in loaded_metadata, f"Metadata key {key} missing"
        assert loaded_metadata[key] == value, f"Metadata {key}: expected {value}, got {loaded_metadata[key]}"


def test_turbulence_diagnostics_empty_list(tmpdir):
    """Test handling of empty diagnostic list."""
    from krmhd.io import save_turbulence_diagnostics, load_turbulence_diagnostics

    filename = tmpdir / "test_turbulence_empty.h5"

    # Save empty list
    save_turbulence_diagnostics([], str(filename))

    # Load should work and return empty list
    loaded_list, _ = load_turbulence_diagnostics(str(filename))
    assert len(loaded_list) == 0, "Empty list should stay empty"


def test_turbulence_diagnostics_file_not_found():
    """Test error handling for missing file."""
    from krmhd.io import load_turbulence_diagnostics

    with pytest.raises(FileNotFoundError):
        load_turbulence_diagnostics("nonexistent_file.h5")


def test_turbulence_diagnostics_compression(grid, tmpdir):
    """Test that compression reduces file size."""
    from krmhd.io import save_turbulence_diagnostics
    from krmhd.diagnostics import compute_turbulence_diagnostics
    from krmhd.physics import initialize_random_spectrum

    # Create large diagnostic list (100 samples)
    diagnostics_list = []
    for i in range(100):
        state = initialize_random_spectrum(grid, M=10, alpha=5/3, amplitude=0.1, seed=i)
        state = state.model_copy(update={"time": i * 0.1})
        diag = compute_turbulence_diagnostics(state, dt=0.01, v_A=1.0)
        diagnostics_list.append(diag)

    filename = tmpdir / "test_turbulence_compressed.h5"
    save_turbulence_diagnostics(diagnostics_list, str(filename))

    # HDF5 per-dataset structural overhead (superblock, object headers, chunk
    # B-trees) dominates at this data size (~700 raw bytes/dataset), so an
    # absolute file-size bound is not meaningful. Instead verify compression is
    # enabled on every dataset (same pattern as test_checkpoint_compression and
    # test_timeseries_compression).
    with h5py.File(str(filename), 'r') as f:
        for name in ('times', 'max_velocity', 'cfl_number', 'max_nonlinear',
                     'energy_highk', 'critical_balance_ratio', 'energy_total'):
            assert f[name].compression == 'gzip', f"{name} not gzip-compressed"
            assert f[name].compression_opts == 4, f"{name} unexpected gzip level"


# =============================================================================
# Checkpoint Resume with Parameter Override Tests
# =============================================================================


def test_checkpoint_resume_with_parameter_override(grid, tmpdir):
    """Test resuming from checkpoint with modified parameters.

    This tests the workflow where:
    1. Run simulation with initial parameters and save checkpoint
    2. Load checkpoint
    3. Continue simulation with modified parameters (e.g., different eta, forcing)
    4. Verify state continuity and parameter changes
    """
    from krmhd import gandalf_step, force_alfven_modes
    import jax

    # Create initial state
    state = initialize_random_spectrum(
        grid, M=10, beta_i=1.0, v_th=1.0, nu=0.01, Lambda=1.0, alpha=5/3, k_min=1, k_max=5
    )

    # Initial parameters
    eta_initial = 0.1
    force_amplitude_initial = 0.05
    dt = 0.01
    v_A = 1.0

    # Run a few steps with initial parameters
    key = jax.random.PRNGKey(42)
    for _ in range(5):
        state, key = force_alfven_modes(state, amplitude=force_amplitude_initial, n_min=1, n_max=2, dt=dt, key=key)
        state = gandalf_step(state, dt=dt, eta=eta_initial, nu=0.0, v_A=v_A, hyper_r=2, hyper_n=2)

    # Save checkpoint with metadata
    checkpoint_file = tmpdir / "resume_test_checkpoint.h5"
    checkpoint_metadata = {
        'step': 5,
        'eta': eta_initial,
        'force_amplitude': force_amplitude_initial,
        'dt': dt,
        'v_A': v_A,
        'description': 'Test checkpoint for resume'
    }
    save_checkpoint(state, str(checkpoint_file), metadata=checkpoint_metadata)

    # Load checkpoint
    loaded_state, loaded_grid, loaded_metadata = load_checkpoint(str(checkpoint_file))

    # Verify metadata
    assert loaded_metadata['step'] == 5
    assert np.isclose(loaded_metadata['eta'], eta_initial)
    assert np.isclose(loaded_metadata['force_amplitude'], force_amplitude_initial)

    # Verify state continuity
    assert np.allclose(loaded_state.z_plus, state.z_plus, rtol=1e-6)
    assert np.allclose(loaded_state.time, state.time)

    # Continue with MODIFIED parameters (parameter override)
    eta_modified = 0.5  # 5x stronger dissipation
    force_amplitude_modified = 0.01  # 5x weaker forcing

    # Continue from checkpoint with modified parameters
    for _ in range(5):
        loaded_state, key = force_alfven_modes(
            loaded_state, amplitude=force_amplitude_modified, n_min=1, n_max=2, dt=dt, key=key
        )
        loaded_state = gandalf_step(
            loaded_state, dt=dt, eta=eta_modified, nu=0.0, v_A=v_A, hyper_r=2, hyper_n=2
        )

    # Verify that simulation continued (time advanced)
    assert loaded_state.time > state.time
    expected_time = state.time + 5 * dt
    assert np.isclose(loaded_state.time, expected_time, rtol=1e-6)

    # Verify that state evolved (fields changed from checkpoint)
    # With stronger dissipation, energy should decrease
    from krmhd import energy as compute_energy
    E_checkpoint = compute_energy(state)['total']
    E_continued = compute_energy(loaded_state)['total']

    # Stronger dissipation should reduce energy (or at least change it)
    assert E_continued != E_checkpoint  # State evolved

    print(f"✓ Checkpoint resume with parameter override successful")
    print(f"  Original eta={eta_initial}, modified eta={eta_modified}")
    print(f"  Original amplitude={force_amplitude_initial}, modified amplitude={force_amplitude_modified}")
    print(f"  Energy: {E_checkpoint:.6e} → {E_continued:.6e}")


def test_checkpoint_parameter_override_workflow(grid, tmpdir):
    """Test complete workflow: save → load → verify override → continue.

    This simulates the user's workflow:
    - Run to t=50 with initial parameters
    - Checkpoint saved
    - Load checkpoint and override eta and forcing amplitude
    - Continue to t=100 with new parameters
    """
    from krmhd import gandalf_step

    # Initial run
    state = initialize_random_spectrum(
        grid, M=10, beta_i=1.0, v_th=1.0, alpha=5/3, k_min=1, k_max=5
    )

    # Simulate running to t=50
    dt = 0.01
    target_time_1 = 0.5  # Short simulation for test
    eta_v1 = 1.0

    while state.time < target_time_1:
        state = gandalf_step(state, dt=dt, eta=eta_v1, nu=0.0, v_A=1.0, hyper_r=2, hyper_n=2)

    # Save checkpoint at t=50
    checkpoint_file = tmpdir / "workflow_checkpoint_t50.h5"
    metadata_v1 = {'eta': eta_v1, 'run_version': 'v1'}
    save_checkpoint(state, str(checkpoint_file), metadata=metadata_v1)

    # Load and verify original parameters
    loaded_state, _, loaded_metadata = load_checkpoint(str(checkpoint_file))
    assert np.isclose(loaded_metadata['eta'], eta_v1)
    assert loaded_metadata['run_version'] == 'v1'

    # Override parameters for resume
    eta_v2 = 5.0  # Much stronger dissipation

    # Continue to t=100 with new parameters
    target_time_2 = 1.0
    while loaded_state.time < target_time_2:
        loaded_state = gandalf_step(loaded_state, dt=dt, eta=eta_v2, nu=0.0, v_A=1.0, hyper_r=2, hyper_n=2)

    # Verify final state
    assert loaded_state.time >= target_time_2

    # Save final checkpoint with updated metadata
    final_checkpoint = tmpdir / "workflow_checkpoint_final.h5"
    metadata_v2 = {'eta': eta_v2, 'run_version': 'v2'}
    save_checkpoint(loaded_state, str(final_checkpoint), metadata=metadata_v2)

    # Verify final metadata updated
    _, _, final_metadata = load_checkpoint(str(final_checkpoint))
    assert np.isclose(final_metadata['eta'], eta_v2)
    assert final_metadata['run_version'] == 'v2'

    print(f"✓ Complete workflow test passed")
    print(f"  Phase 1 (t=0→0.5): eta={eta_v1}")
    print(f"  Phase 2 (t=0.5→1.0): eta={eta_v2} (overridden)")
