#!/usr/bin/env python
"""
Lawson-RK4 step time and peak memory on one device against its slices sharded
over N devices (Issues #191, #218).

Setup: the P1 m_* physics (Λ = √5, β_i = 1, zero closure, η = 200 with r = 2,
ν = 30 with n = 6, white-noise forcing of Φ and g_0 on k⊥L/2π ∈ [1, 2], |n_z| = 1)
at --n³ and each --M, in DeviceLoop at a fixed dt, half the Courant limit. z±
start from a k⁻⁵ᐟ³ spectrum. g starts as white noise of amplitude 1e-2, drawn
on the devices already split along k_z; the draws do not depend on the split.

Each (M, device count) runs in its own process, one after the other: JAX cannot
reset its peak-memory counter, and a process takes its memory pool when it
starts. A run makes one compiling call of --steps steps, then --rounds timed
calls of --steps steps. --path forces how each device advances its slices:
"auto" is the default threshold (hermite.advance_in_place on each device's
share of g), "in_place" one slice at a time, "batched" all at once.

Reported per (N, M, devices, path):
- the median ms per step and its range over the rounds, and the speed-up
  against the reference: the run with the fewest devices at that N, M, dtype,
  --steps and --rounds;
- the peak device memory, the largest over the devices
  (memory_stats()["peak_bytes_in_use"]), in GiB and in shares of g (|g|/D),
  and the pool it had to fit (XLA_PYTHON_CLIENT_MEM_FRACTION sets it);
- the time of the step's two all-to-alls alone (a shard_map of the same
  block shape);
- the largest relative difference of g and z⁺ from the reference, over 15 k_z
  planes inside the dealiased range (n_z = 0 and ±1 among them) and moments 0, 1,
  M/2 and M. It should be round-off. A run that
  differs by more than 1e4 eps of its dtype gets the status "differs from
  reference": it is wrong, and its time meaningless;
- with --checkpoint, the time to copy the state to the host (np.asarray) and
  to write it with np.savez into --out, as a driver's restart file does.

Every run writes rows/<run>.json and samples/<run>.npz into --out. The table
(multidevice_benchmark.md) and multidevice_benchmark.json are built from every
row in --out, so invocations that share --out make one table, and running a
configuration again replaces its row.

On virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=N) all
"devices" share the same cores, so the times check overhead only; they are not
a speed-up, and there is no peak memory.

Usage:
    # Four B200s on the deployed app gandalf-krmhd-b200x4 (docs/multi_gpu_slices.md)
    python scripts/modal_submit.py script --app gandalf-krmhd-b200x4 --project-dir . \\
        --include scripts/multidevice_benchmark.py --script scripts/multidevice_benchmark.py \\
        --args "--n 512 --M 32 64 --devices 2 4 --steps 5 --rounds 3 --out {output_dir}" \\
        --output-subdir multigpu_512 \\
        --env "JAX_PLATFORMS=cuda,XLA_PYTHON_CLIENT_MEM_FRACTION=0.95"
    # CPU check
    XLA_FLAGS=--xla_force_host_platform_device_count=4 JAX_PLATFORMS=cpu \\
        uv run python scripts/multidevice_benchmark.py --n 32 --M 8 16 --steps 2 --out /tmp/mdb
"""

import argparse
import gc
import json
import math
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec  # noqa: E402

from krmhd import hermite  # noqa: E402
from krmhd.forcing import WhiteNoiseBand  # noqa: E402
from krmhd.physics import KRMHDState, initialize_random_spectrum  # noqa: E402
from krmhd.runloop import (  # noqa: E402
    DeviceLoop,
    FixedDt,
    Forcing,
    RunConfig,
    StepParams,
)
from krmhd.spectral import SpectralGrid3D  # noqa: E402
from krmhd.timestepping import _shard_map, compute_cfl_timestep  # noqa: E402

LAMBDA, BETA = math.sqrt(5.0), 1.0
ETA, HYPER_R, NU, HYPER_N = 200.0, 2, 30.0, 6
BAND = dict(n_min=1, n_max=2, band="perp_lowkz", max_nz=1, include_nz0=False)
FORCING = Forcing(alfven=WhiteNoiseBand(amplitude=0.05, **BAND),
                  hermite=WhiteNoiseBand(amplitude=0.05, **BAND), moments=(0,))
# hermite.HERMITE_IN_PLACE_ENTRIES for each path
PATHS = {"auto": None, "in_place": 0, "batched": 2**62}
SAMPLED_PLANES = 15
ROUND_OFF_EPS = 1e4
GIB = 2.0**30


def run_name(n: int, M: int, D: int, path: str) -> str:
    return f"n{n}_M{M}_D{D}_{path}"


def mesh_of(n_devices: int) -> Optional[Mesh]:
    return None if n_devices == 1 else Mesh(np.array(jax.devices()[:n_devices]), ("slices",))


def initial_state(grid: SpectralGrid3D, M: int, mesh: Optional[Mesh], dtype) -> KRMHDState:
    z = initialize_random_spectrum(grid, M=1, alpha=5 / 3, amplitude=0.5, k_min=1.0, k_max=8.0,
                                   beta_i=BETA, nu=NU, Lambda=LAMBDA, seed=1)
    shape = (grid.Nz, grid.Ny, grid.Nx // 2 + 1, M + 1)
    real = jnp.finfo(dtype).dtype

    def draw(key, mask):
        kr, ki = jax.random.split(key)
        noise = jax.random.normal(kr, shape, real) + 1j * jax.random.normal(ki, shape, real)
        return (1e-2 * noise * mask[..., None]).astype(dtype)

    split = None if mesh is None else NamedSharding(mesh, PartitionSpec(mesh.axis_names[0]))
    g = jax.jit(draw, out_shardings=split)(jax.random.PRNGKey(2), grid.dealias_mask)
    return KRMHDState(z_plus=z.z_plus.astype(dtype), z_minus=z.z_minus.astype(dtype), g=g, M=M,
                      beta_i=BETA, v_th=1.0, nu=NU, Lambda=LAMBDA, time=0.0, grid=grid)


def padded_slices(M: int, n_devices: int) -> int:
    return -(-(M + 1) // n_devices) * n_devices


def all_to_all_pair_ms(n: int, M: int, n_devices: int, dtype, reps: int) -> Optional[float]:
    """Median time of the step's two all-to-alls alone, on a g-sized array split along k_z."""
    if n_devices == 1:
        return None
    mesh = mesh_of(n_devices)
    axis = mesh.axis_names[0]
    spec = PartitionSpec(None, axis)

    def pair(x):
        y = jax.lax.all_to_all(x, axis, 0, 1, tiled=True) + 1.0
        return jax.lax.all_to_all(y, axis, 1, 0, tiled=True)

    fn = jax.jit(_shard_map(pair, mesh=mesh, in_specs=spec, out_specs=spec))
    shape = (padded_slices(M, n_devices), n, n, n // 2 + 1)
    x = jax.jit(lambda: jnp.zeros(shape, dtype), out_shardings=NamedSharding(mesh, spec))()
    jax.block_until_ready(fn(x))
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(x))
        times.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(times))


def peak_bytes(devices) -> Optional[List[int]]:
    stats = [d.memory_stats() for d in devices]
    return None if not all(stats) else [s["peak_bytes_in_use"] for s in stats]


def sampled(n: int, M: int):
    kept = (n - 1) // 3
    n_z = np.unique(np.r_[1, -1, np.linspace(-kept, kept, SAMPLED_PLANES - 2).round().astype(int)])
    return n_z % n, np.array(sorted({0, 1, M // 2, M}))


def run_one(args) -> int:
    n, M, D, path = args.n, args.M[0], args.devices[0], args.path
    dtype = np.complex64 if args.float32 else np.complex128
    name = run_name(n, M, D, path)
    row_file, sample_file = args.out / "rows" / f"{name}.json", args.out / "samples" / f"{name}.npz"
    sample_file.unlink(missing_ok=True)
    row = dict(n=n, M=M, devices=D, path=path, dtype=np.dtype(dtype).name, steps=args.steps,
               rounds=args.rounds, jax=jax.__version__, status="started")
    row_file.write_text(json.dumps(row))
    try:
        if jax.device_count() < D:
            raise ValueError(f"{D} devices asked for, {jax.device_count()} present")
        hermite.HERMITE_IN_PLACE_ENTRIES = PATHS[path]
        devices = jax.devices()[:D]
        grid = SpectralGrid3D.create(Nx=n, Ny=n, Nz=n, Lx=1.0, Ly=1.0, Lz=1.0)
        mesh = mesh_of(D)
        state = initial_state(grid, M, mesh, dtype)
        dt = 0.5 * float(compute_cfl_timestep(state, v_A=1.0, cfl_safety=0.3))
        config = RunConfig(
            step=StepParams(eta=ETA, v_A=1.0, nu=NU, hyper_r=HYPER_R, hyper_n=HYPER_N,
                            scheme="lawson_rk4", mesh=mesh),
            dt=FixedDt(dt), forcing=FORCING,
        )
        loop = DeviceLoop(state, config, key=jax.random.PRNGKey(0))
        del state
        share = jax.ShapeDtypeStruct((n // D, n, n // 2 + 1, M + 1), dtype)
        stats = devices[0].memory_stats()
        row.update(device_kind=devices[0].device_kind, dt=dt,
                   device_path="in_place" if hermite.advance_in_place(share) else "batched",
                   g_bytes=n * n * (n // 2 + 1) * (M + 1) * np.dtype(dtype).itemsize,
                   pool_bytes=stats["bytes_limit"] if stats else None,
                   init_peak_bytes=peak_bytes(devices))

        t0 = time.perf_counter()
        loop.advance(args.steps)
        jax.block_until_ready(loop.state.g)
        row["first_call_s"] = time.perf_counter() - t0
        times = []
        for _ in range(args.rounds):
            t0 = time.perf_counter()
            loop.advance(args.steps)
            jax.block_until_ready(loop.state.g)
            times.append((time.perf_counter() - t0) / args.steps)
        ms = 1e3 * np.asarray(times)
        row.update(ms_per_step_median=float(np.median(ms)), ms_min=float(ms.min()),
                   ms_max=float(ms.max()), peak_bytes=peak_bytes(devices))

        st = loop.state
        row["finite"] = bool(jnp.isfinite(st.g).all()) and bool(jnp.isfinite(st.z_plus).all())
        planes, moments = sampled(n, M)
        np.savez(sample_file, g=np.asarray(st.g[planes][..., moments]),
                 zp=np.asarray(st.z_plus[planes]), planes=planes, moments=moments)
        if args.checkpoint:
            t0 = time.perf_counter()
            zp, zm, g = (np.asarray(x) for x in (st.z_plus, st.z_minus, st.g))
            t1 = time.perf_counter()
            checkpoint = args.out / f"checkpoint_{name}.npz"
            np.savez(checkpoint, zp=zp, zm=zm, g=g)
            row.update(checkpoint_copy_s=t1 - t0, checkpoint_write_s=time.perf_counter() - t1,
                       checkpoint_bytes=checkpoint.stat().st_size)
            checkpoint.unlink()
            del zp, zm, g
        del st, loop
        gc.collect()
        row["all_to_all_pair_ms"] = all_to_all_pair_ms(n, M, D, dtype, reps=5)
        row["status"] = "ok"
    except Exception as exc:
        row["status"] = f"error: {type(exc).__name__}: {str(exc).splitlines()[0][:300]}"
        traceback.print_exc()
    row_file.write_text(json.dumps(row))
    print(json.dumps(row), flush=True)
    return 0 if row["status"] == "ok" else 1


def rel_diff(a, b) -> float:
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def compared_rows(out: Path) -> List[Dict]:
    rows = [json.loads(p.read_text()) for p in sorted((out / "rows").glob("*.json"))]
    rows.sort(key=lambda r: (r["n"], r["M"], r["devices"], r["path"] != "auto", r["path"]))
    same = lambda r: (r["n"], r["M"], r["dtype"], r["steps"], r["rounds"])  # noqa: E731
    sample = lambda r: out / "samples" / f"{run_name(r['n'], r['M'], r['devices'], r['path'])}.npz"  # noqa: E731
    for r in rows:
        if r["status"] != "ok" or not sample(r).exists():
            continue
        ref = next(q for q in rows if q["status"] == "ok" and same(q) == same(r) and sample(q).exists())
        r["reference"] = run_name(ref["n"], ref["M"], ref["devices"], ref["path"])
        r["speedup_vs_reference"] = ref["ms_per_step_median"] / r["ms_per_step_median"]
        a, b = np.load(sample(r)), np.load(sample(ref))
        r["g_rel_diff"], r["zp_rel_diff"] = rel_diff(a["g"], b["g"]), rel_diff(a["zp"], b["zp"])
        tol = ROUND_OFF_EPS * np.finfo(r["dtype"]).eps
        if not (r["finite"] and r["g_rel_diff"] <= tol and r["zp_rel_diff"] <= tol):
            r["status"] = "differs from reference"
    return rows


def table(rows: List[Dict]) -> str:
    lines = ["| N | M | devices | path | per-device path | peak GiB per device (shares of g/D) | pool GiB | "
             "ms/step (median, range) | speed-up vs reference | all-to-all pair ms | g rel diff | "
             "z⁺ rel diff | status |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "ms_per_step_median" not in r:
            lines.append(f"| {r['n']} | {r['M']} | {r['devices']} | {r['path']} | | | | | | | | | {r['status']} |")
            continue
        peak = "-"
        if r.get("peak_bytes"):
            p = max(r["peak_bytes"])
            peak = f"{p / GIB:.1f} ({p / (r['g_bytes'] / r['devices']):.1f})"
        pool = "-" if r.get("pool_bytes") is None else f"{r['pool_bytes'] / GIB:.1f}"
        comm = "-" if r.get("all_to_all_pair_ms") is None else f"{r['all_to_all_pair_ms']:.1f}"
        speed = "-" if "speedup_vs_reference" not in r else f"{r['speedup_vs_reference']:.2f} ({r['reference']})"
        diff = lambda k: "-" if k not in r else f"{r[k]:.1e}"  # noqa: E731
        lines.append(
            f"| {r['n']} | {r['M']} | {r['devices']} | {r['path']} | {r['device_path']} | {peak} | {pool} | "
            f"{r['ms_per_step_median']:.1f} ({r['ms_min']:.1f}-{r['ms_max']:.1f}) | {speed} | {comm} | "
            f"{diff('g_rel_diff')} | {diff('zp_rel_diff')} | {r['status']} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n", type=int, default=64, help="grid points per side (divisible by the device counts)")
    parser.add_argument("--M", type=int, nargs="+", default=[256, 512, 768])
    parser.add_argument("--devices", type=int, nargs="+", default=[1, 2, 4], help="device counts")
    parser.add_argument("--path", default="auto", choices=sorted(PATHS))
    parser.add_argument("--steps", type=int, default=20, help="steps per timed advance()")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--float32", action="store_true", help="complex64 state")
    parser.add_argument("--checkpoint", action="store_true",
                        help="time copying the state to the host and writing it with np.savez")
    parser.add_argument("--out", type=Path, required=True, help="folder for rows, samples and the table")
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    (args.out / "rows").mkdir(parents=True, exist_ok=True)
    (args.out / "samples").mkdir(parents=True, exist_ok=True)
    if args.one:
        sys.exit(run_one(args))

    # This process never starts a JAX backend: each run's process takes the devices' memory pool.
    flags = ["--path", args.path, "--steps", str(args.steps), "--rounds", str(args.rounds), "--out", str(args.out)]
    flags += ["--float32"] * args.float32 + ["--checkpoint"] * args.checkpoint
    for M in args.M:
        for D in sorted(args.devices):
            name = run_name(args.n, M, D, args.path)
            print(f"\n=== {name}", flush=True)
            row_file = args.out / "rows" / f"{name}.json"
            row_file.unlink(missing_ok=True)
            subprocess.run([sys.executable, "-u", __file__, "--one", "--n", str(args.n), "--M", str(M),
                            "--devices", str(D), *flags])
            row = (json.loads(row_file.read_text()) if row_file.exists()
                   else dict(n=args.n, M=M, devices=D, path=args.path, status="started"))
            if row["status"] == "started":
                row["status"] = "died"
                row_file.write_text(json.dumps(row))

    rows = compared_rows(args.out)
    (args.out / "multidevice_benchmark.json").write_text(json.dumps(rows, indent=1))
    text = table(rows)
    (args.out / "multidevice_benchmark.md").write_text(text + "\n")
    print("\n" + text, flush=True)


if __name__ == "__main__":
    main()
