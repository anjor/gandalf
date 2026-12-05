# Lawson-RK4 on several GPUs: sharding the Hermite slices

Issue #191, item 2. In the eigenbasis of the streaming matrix the M + 1 Hermite slices are independent between collision updates (#184), so `lawson_rk4` can advance them on different GPUs. This cuts wall time, not cost: the 64³, M = 768 run took 56 h on one B200. On four B200s the step is 4.1 times faster at M = 768 than on one, and 2.7 to 3.1 times faster at 256³ and at 512³, M = 32 (measured, see below). At 512³, M = 32 fits one B200 and M = 64 needs two (Issue #218).

## Usage

```python
import jax
from jax.sharding import Mesh
from krmhd import gandalf_step
from krmhd.runloop import DeviceLoop, RunConfig, StepParams

mesh = Mesh(jax.devices(), ("slices",))  # one axis, any name
state = gandalf_step(state, dt, eta, v_A, scheme="lawson_rk4", mesh=mesh)

config = RunConfig(step=StepParams(eta=eta, v_A=1.0, scheme="lawson_rk4", mesh=mesh), dt=...)
loop = DeviceLoop(state, config, key=key)
```

- The mesh needs `scheme="lawson_rk4"`, one axis, M ≥ 1 and Nz divisible by the number of devices. Otherwise `gandalf_step` and `DeviceLoop` raise `ValueError`.
- The state comes back with g split along k_z (Nz/D planes on each of D devices) and z± whole on every device. Diagnostics, checkpoints and accounting hooks use it as any `jax.Array`: XLA adds the reductions over the split axis, and `np.asarray` gathers it.
- Results match one device to round-off. Without a mesh the step traces exactly as before.
- `hermite_chunk` and the in-place rule (`hermite.advance_in_place`) apply to each device's share of g.

## Design

Between steps g stays in the Hermite basis, split along k_z. One step on device d:

1. Advance z± and compute the gradients of Φ and Ψ at the three stage times. Every device does this itself.
2. Project its k_z planes of g onto all slices, h = P⁻¹g. This is a matmul at each Fourier point and needs no communication.
3. All-to-all: device d keeps every k_z plane of its own ⌈(M+1)/D⌉ slices and sends the other slices away.
4. Advance its slices through the four RK4 stages, in place when its share is large.
5. All-to-all back, then g = P·C·h with the collision factors C. This is again local.

The two all-to-alls are the only collectives. The compiled step and the compiled forced, adaptive-dt `DeviceLoop` body each contain exactly two all-to-alls and no other collective (`tests/multidevice`). Zero slices pad M + 1 to a multiple of D: at most D − 1 slices, 0.9% at M = 768 on 8 GPUs.

**Why two exchanges.** The slice FFTs need every k_z plane of a slice. The projections and the collisions need every slice at a Fourier point. The data must therefore change hands twice per step. Keeping g in the slice basis between steps does not avoid this, because the collision matrix P⁻¹CP still couples all slices at every point at every step. One collective could apply it: each device multiplies its own slices into a whole-size partial result, and a reduce-scatter sums the partials. Each device then sends (D−1)/D·|g| per step instead of 2(D−1)/D²·|g|. That is the same at D = 2, twice as much at D = 4 and four times as much at D = 8, and it needs a buffer the size of g on every device. Through all-to-alls it needs the same two as this design. The slice basis would also hide the Hermite moments from the g_0 forcing and the per-m accounting.

**Why z± are replicated.** The compiled one-device step makes 36 FFTs of single 3D fields (the two Elsasser right-hand sides and the 12 gradient transforms) and 12 FFTs per slice. The z± work therefore costs about 3 slices: 0.4% of the step's FFTs at M = 768 and 1.2% at M = 256. Sharing it would need z± or the 12 gradient fields gathered on every device each step (25 MB at 64³), adding collectives and latency. Replicating it caps the speed-up at 1/(f + (1 − f)/D) with f ≈ 3/(M + 4): 7.3 at M = 256 and 7.8 at M = 768 on 8 GPUs.

## Bytes and memory per step

64³, complex128. |g| = 64·64·33·(M+1)·16 B. Each device sends 2(D−1)/D of its share per step (both all-to-alls).

| M | \|g\| | D | g per device | sent per device per step |
|---|---|---|---|---|
| 256 | 0.56 GB | 2 / 4 / 8 | 0.28 / 0.14 / 0.07 GB | 0.28 / 0.21 / 0.12 GB |
| 512 | 1.11 GB | 2 / 4 / 8 | 0.56 / 0.28 / 0.14 GB | 0.56 / 0.42 / 0.25 GB |
| 768 | 1.66 GB | 2 / 4 / 8 | 0.83 / 0.42 / 0.21 GB | 0.83 / 0.63 / 0.37 GB |

At 256³ and 512³, |g| is 4.5 and 35.6 GB at M = 32, and 8.8 and 70.1 GB at M = 64.

Between steps each device holds its share of g. The peak memory of a step per device, measured on B200s (Issue #218, `memory_stats()["peak_bytes_in_use"]`, complex128), in shares of g (|g|/D):

| path | grid, M | 1 GPU | 2 GPUs | 4 GPUs |
|---|---|---|---|---|
| all at once | 256³, M = 32 / 64 | 8.3 / 8.1 | 9.5 / 9.3 | 11.4 / 9.7 |
| all at once | 512³, M = 32 | | | 10.3 |
| in place | 512³, M = 32 / 64 | 3.5 / not run | 4.3 / 4.1 | not run / 4.3 |

- All at once, one GPU holds about 8 shares and a mesh 9.3 to 11.4. The exchanges add 1 to 3 shares: the copy padded to D·n_own slices, the all-to-all's input chunks and its output.
- In place, one GPU holds 3.5 shares and a mesh 4.1 to 4.3. Going from one GPU to two cuts the memory per GPU by 1.6 times (115.1 against 70.8 GiB at 512³, M = 32), and going from two to four cuts it by 1.9 times (135.1 against 70.6 GiB at M = 64).
- `hermite.advance_in_place` runs a GPU's share in place when 14 shares exceed the pool. That is above the measured 8 to 11.4, so the rule keeps some runs in place that would fit all at once: 512³, M = 32 on two GPUs and M = 64 on four, at 158 GiB of a 169 GiB pool. Before the fix for #219, forcing them all at once gave wrong g.
- At 512³ the in-place step costs no more per slice than the all-at-once step: 48 ms per slice per step at M = 64 on four GPUs in place (17 slices each) against 53 ms at M = 32 all at once (9 slices each). At 64³ in place was 2.6 to 2.9 times slower, because one 64³ slice does not fill a B200 and one 512³ slice does. The whole step agrees at M = 64 on four GPUs, where both paths ran correctly after #219: 821 ms per step in place against 834 ms all at once.

## CPU validation

`tests/test_multidevice.py` runs `tests/multidevice` in a subprocess with four virtual CPU devices (21 tests, about 20 s, on JAX 0.6.2 and 0.7.2). In float64, sharded steps match one device to < 1e-13. On CPU most came out bitwise equal, and the largest difference seen was 8e-16. The tests cover:

- 1, 2 and 4 devices
- M + 1 divisible by the device count or not, and fewer slices than devices
- M = 1, both closures, and ν = 0 and ν > 0
- the all-at-once path, the in-place path in groups of one and two, and the in-place path by size
- complex64
- a forced `DeviceLoop` with a CFL dt and an accounting hook

A mutation that gives every device the eigenvalues of slice group 0 fails every comparison on two or more devices. Without pinning the forcing draws to every device, XLA split the draws and gathered them back, adding 8 collective-permutes and 2 all-gathers per step. The collective-count test catches that.

The overhead check uses 32³, M = 64 on 4 virtual CPU devices that share the machine's 8 cores, with the machine loaded by other work. These are not speed-ups. One device ran 130–137 ms per step and kept 1.5 cores busy. Four devices ran 41–46 ms per step and kept 5.4–6.0 cores busy. CPU time per step was 199–202 ms on one device and 243–250 ms on four. The extra 23% is the z± work done on four devices (9 slice-equivalents more than one device's 68) and the padding from 65 to 68 slices. That is 18% by count, and the all-to-all copies take the rest. The all-to-all pair alone took 4.5 ms.

## Measured on B200s

### 64³, four B200s

`scripts/multidevice_benchmark.py` with its defaults ran on Modal on 2026-11-25 in 8.4 minutes. The results are in `gandalf-results:multigpu_slices_b200x4_20261125`. The table gives ms per step of `lawson_rk4` at 64³, complex128, in a forced `DeviceLoop`: the median of 5 rounds of 20 steps. Two and four GPUs ran all at once.

| M | 1 GPU, all at once | 1 GPU, in place | 2 GPUs | 4 GPUs | speed-up at 4 | all-to-all pair at 4 |
|---|---|---|---|---|---|---|
| 256 | 25.2 | 72.7 | 13.2 | 7.5 | 3.35× | 0.87 ms |
| 512 | 57.4 | 147 | 26.9 | 14.4 | 3.98× | 1.24 ms |
| 768 | 91.0 | 241 | 42.4 | 22.3 | 4.08× | 1.64 ms |

- At M = 768 the all-to-all pair takes 2.3 ms at D = 2 and 1.6 ms at D = 4, 5 to 7% of the step, so the speed-up is close to D: 2.14× at D = 2 and 4.08× at D = 4. The two exchanges run over NVLink. Over PCIe at 25–50 GB/s they would take 17–33 ms at D = 2 and cancel the gain.
- g is bitwise equal to one GPU's at every device count.
- In place, one GPU is 2.6 to 2.9 times slower than all at once, so a GPU runs in place only when all at once does not fit (#206).
- At 4.08×, the 56 h run of 64³, M = 768 would take about 14 h on four B200s.

### 256³ and 512³ (Issue #218)

`scripts/multidevice_benchmark.py` ran on `gandalf-krmhd-b200x4` (four B200s, JAX 0.9.1, `jax[cuda13]`) on 2026-12-05, with `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`, a pool of 169.4 GiB per GPU. The runs used complex128, the default (`auto`) path, and a forced `DeviceLoop`. Each configuration ran in its own process: one compiling call, then 3 timed calls of 10 steps at 256³ and 5 steps at 512³. The four calls took 14.4 minutes of four B200s in all. The results are in `gandalf-results:multigpu_218` (`multidevice_benchmark.md` holds every row).

| grid, M | GPUs | path per GPU | peak per GPU | ms per step (range) | speed-up | all-to-all pair |
|---|---|---|---|---|---|---|
| 256³, M = 32 | 1 | all at once | 34.5 GiB | 159.9 (159.8–160.0) | 1 | |
| | 2 | all at once | 19.8 GiB | 96.7 (96.6–96.7) | 1.65 | 7.1 ms |
| | 4 | all at once | 11.9 GiB | 58.2 (58.0–58.2) | 2.75 | 4.4 ms |
| 256³, M = 64 | 1 | all at once | 66.7 GiB | 304.6 (304.2–305.2) | 1 | |
| | 2 | all at once | 38.0 GiB | 178.7 (178.5–178.8) | 1.70 | 13.4 ms |
| | 4 | all at once | 19.8 GiB | 98.4 (98.4–98.7) | 3.10 | 7.7 ms |
| 512³, M = 32 | 1 | in place | 115.1 GiB | 1397 (1396–1399) | 1 | |
| | 2 | in place | 70.8 GiB | 799 (799–799) | 1.75 | 54.0 ms |
| | 4 | all at once | 85.6 GiB | 474 (474–474) | 2.95 | 31.3 ms |
| 512³, M = 64 | 1 | does not fit | | | | |
| | 2 | in place | 135.1 GiB | 1471 (1470–1473) | 1 | 105.4 ms |
| | 4 | in place | 70.6 GiB | 819 (819–819) | 1.80 against 2 GPUs | 55.8 ms |

- Every sharded run is bitwise equal to the run with the fewest GPUs at its grid and M, in g and z⁺ at moments 0, 1, M/2 and M: 2 and 4 GPUs against 1 at 256³ and at 512³, M = 32, and 4 against 2 at 512³, M = 64. The comparison sampled 16 k_z planes. g is nonzero on 11 of them and z⁺ only on k_z = 0. The benchmark now samples 15 planes inside the dealiased range, n_z = 0 and ±1 among them.
- 512³, M = 32 fits one B200, in place, at 115.1 GiB. That is inside JAX's default pool of 75% (134 GiB) as well.
- 512³, M = 64 does not fit one B200. At the 3.48 shares of one GPU in place, it would need about 227 GiB (inferred). On two GPUs it takes 135.1 GiB, which needs `XLA_PYTHON_CLIENT_MEM_FRACTION` of at least 0.76. On four it takes 70.6 GiB.
- The speed-up is below D for three reasons. The z± part runs on every GPU: 5.7% of a one-GPU step at 256³, M = 32 and 3.0% at M = 64, measured on the same B200 (`docs/multirate_slices_study.md`). Zero slices pad M + 1 to a multiple of D: 33 slices become 34 or 36. The all-to-all pair takes 6 to 8% of the step. A model with these three terms, T₁·(f + (1 − f)·padded slices/(M + 1)/D) plus the all-to-all pair, gives the 512³, M = 32 times to within 2%. At 256³ the measured steps are 3 to 7% slower than the model, and the three terms do not explain that.
- Each GPU sends 2(D−1)/D of its padded share of g in the all-to-all pair: 27.5 GB at 512³, M = 64 on four GPUs, in 55.8 ms, about 490 GB/s per GPU.
- Steps per τ_A turn these into the cost of a run. At the 9,800 steps per τ_A of krmhd-research study 05 at 512³ (from #218, not measured here), 60 τ_A is 590,000 steps: 5.6 days on four B200s at M = 64 (537 GPU-hours), 3.2 days on four at M = 32 (311 GPU-hours), and 9.5 days on one at M = 32 (229 GPU-hours). The benchmark's physics (β_i = 1) differs from the study's (β_i = 0.3). The step time depends on the grid, M, the path and the device count, not on these parameters.
- Forcing the all-at-once path at 512³, M = 32 on two GPUs and M = 64 on four (`--path batched`) fitted at 158 GiB per GPU but gave g wrong by factors of 4e165 and 9e165. A batched inverse FFT with 2³¹ or more real output entries is wrong on a GPU (#219). The benchmark marks such rows "differs from reference". At M = 64 on two GPUs all at once runs out of memory.
- With the fix for #219, the forced all-at-once step at 512³, M = 64 on four GPUs matches the in-place step to 3.1e-18 in g, at 158.7 GiB per GPU and 834 ms per step (`gandalf-results:issue219_multigpu`, from a checkout's `src` packed into the run with `PYTHONPATH=/root/project/src`).

## Running on several GPUs on Modal

A Modal deployment fixes the GPUs of its functions when it is deployed. Deploy a named app with the GPU count, from a GANDALF checkout at v0.9.1 or later:

```bash
JAX_VERSION=0.9.1 JAX_CUDA_VERSION=cuda13 MODAL_SCRIPT_GPU=B200:4 MODAL_SCRIPT_MEMORY_MB=163840 \
    modal deploy --name gandalf-krmhd-b200x4 modal_app.py
```

- `MODAL_SCRIPT_GPU=B200:4` gives `run_script_gpu` four B200s on one machine, joined by NVLink. Modal allows up to eight. A request for more than two GPUs usually waits longer for a machine.
- `--name` leaves other deployments alone. `gandalf-krmhd` and every other named app keep their GPUs.
- `MODAL_SCRIPT_MEMORY_MB` is the host memory. A driver that writes its restart file with `np.asarray(state.g)` copies the whole of g to the host. At 512³, g is 35.6 GB at M = 32 and 70.1 GB at M = 64 in complex128. 160 GiB holds the M = 64 copy and the file write. At 512³, M = 64 on two and four B200s, copying the state to the host took 24 to 30 s, and `np.savez` wrote the 72 GB file to the results volume in 99 to 106 s, about 0.7 GB/s. At one restart file every few hours, that is under 2% of the run.

Spawn the driver on the deployment:

```bash
python scripts/modal_submit.py script --app gandalf-krmhd-b200x4 --project-dir ../my-project \
    --include scripts,configs/run.yaml --script scripts/drive.py \
    --args "configs/run.yaml --out {output_dir} --resume --max-wall-hours 23" \
    --output-subdir my_run_512 --max-segments 30 \
    --env "JAX_PLATFORMS=cuda,XLA_PYTHON_CLIENT_MEM_FRACTION=0.95"
```

- A chained segment spawns on the deployment that runs its predecessor, so every segment of the run gets the four GPUs. The chain contract is in `docs/MODAL_GUIDE.md` ("Runs longer than 24 hours"). A driver with its own chain, such as krmhd-research's `modal_chain.py --app gandalf-krmhd-b200x4`, finds the function by the app name in the same way.
- `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95` lets JAX's pool take 95% of each GPU instead of the default 75%, which on a B200 is 134 GiB. The in-place rule reads the pool size (`hermite.advance_in_place`), so the fraction also decides which path each device takes.

In the driver, build the mesh from the devices the call has, and pass it to the step:

```python
import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

mesh = Mesh(np.array(jax.devices()), ("slices",)) if jax.device_count() > 1 else None
if mesh is not None:
    split = NamedSharding(mesh, PartitionSpec("slices"))
    state = state.model_copy(update={"g": jax.device_put(state.g, split)})
state = gandalf_step(state, dt, eta, v_A, scheme="lawson_rk4", mesh=mesh)
```

- The same driver then runs unchanged on one GPU or several. Nz must be divisible by the device count.
- The step also takes a g that is whole on one device and returns it split, but that device then holds the whole of g through the first step. At 512³, M = 64 on two GPUs, 65 GiB of whole g next to the step's 135 GiB would not fit (inferred). Build the state from host arrays, such as a restart file's, and split g before the first step as above.

## Rerunning the measurements

The 256³ and 512³ tables come from four calls on `gandalf-krmhd-b200x4`, all into one folder, so the benchmark builds one table. The last call forces the all-at-once path. On a deployment without the fix for #219 (v0.9.1 and earlier) it shows that bug:

```bash
B="python scripts/modal_submit.py script --app gandalf-krmhd-b200x4 --project-dir . \
    --include scripts/multidevice_benchmark.py --script scripts/multidevice_benchmark.py \
    --output-subdir multigpu_218 --env JAX_PLATFORMS=cuda,XLA_PYTHON_CLIENT_MEM_FRACTION=0.95"
$B --args "--n 256 --M 32 64 --devices 1 2 4 --steps 10 --rounds 3 --out {output_dir}"
$B --args "--n 512 --M 32 --devices 1 2 4 --steps 5 --rounds 3 --out {output_dir}"
$B --args "--n 512 --M 64 --devices 2 4 --steps 5 --rounds 3 --checkpoint --out {output_dir}"
$B --args "--n 512 --M 32 64 --devices 2 4 --path batched --steps 5 --rounds 3 --out {output_dir}"
modal volume get gandalf-results multigpu_218/multidevice_benchmark.md .
```

Run them one after the other: each call rewrites the table from every row in the folder. The 64³ table above came from the benchmark's defaults (`--n 64 --M 256 512 768`, devices 1, 2 and 4) before it ran each configuration in its own process.
