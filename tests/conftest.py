"""Shared pytest fixtures."""

import itertools
import os
import re
from pathlib import Path
from typing import Any, Callable, Iterator

import jax
import numpy as np
import pytest

from krmhd import hermite

# Persistent compilation cache: a rerun loads most executables from disk
# instead of compiling them. JAX_COMPILATION_CACHE_DIR overrides the folder.
if "JAX_COMPILATION_CACHE_DIR" not in os.environ:
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    jax.config.update("jax_compilation_cache_dir", str(cache_home / "gandalf-jax-tests"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_compilation_cache_max_size", 2**29)  # LRU-evicted past 512 MiB


@pytest.fixture
def hermite_in_place(request, monkeypatch) -> Iterator[Callable[[bool], None]]:
    """Pin hermite.advance_in_place to one path: in place, or all at once with
    indirect parametrization to False. Returns a function that switches path.

    jit reads HERMITE_IN_PLACE_ENTRIES at trace time, so each switch and the
    teardown clear the caches: no call reuses a trace made under the other path.
    """

    def use(in_place: bool) -> None:
        monkeypatch.setattr(hermite, "HERMITE_IN_PLACE_ENTRIES", 0 if in_place else 2**62)
        jax.clear_caches()

    use(getattr(request, "param", True))
    yield use
    jax.clear_caches()


@pytest.fixture
def irfft_sizes(tmp_path) -> Callable[[Callable[[], Any]], tuple[Any, list[int]]]:
    """Run f() with JAX's IR dump on, after clearing the jit caches. Returns f's
    result and the real output size of every inverse FFT that f compiled (Issue #219)."""
    irfft_output = re.compile(r"stablehlo\.fft.*IRFFT.*->\s*tensor<([0-9x]+)xf")
    runs = itertools.count()

    def run(f: Callable[[], Any]) -> tuple[Any, list[int]]:
        folder = tmp_path / f"ir{next(runs)}"
        jax.clear_caches()
        jax.config.update("jax_dump_ir_to", str(folder))
        try:
            result = f()
        finally:
            jax.config.update("jax_dump_ir_to", "")
        sizes = [int(np.prod([int(n) for n in m.group(1).split("x")]))
                 for dump in folder.glob("*.mlir") for m in irfft_output.finditer(dump.read_text())]
        assert sizes, "f compiled no inverse FFT"
        return result, sizes

    return run
