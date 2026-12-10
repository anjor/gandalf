# KRMHD Spectral Solver Project

## Context
You are implementing a **full Kinetic Reduced MHD (KRMHD)** solver using spectral methods for studying turbulent magnetized plasmas in astrophysical environments. This code is a modern rewrite of GANDALF (https://github.com/anjor/gandalf-original), a legacy Fortran+CUDA implementation.

**Scope:** This is a **kinetic** implementation using Hermite moment expansion in parallel velocity space (v∥). This captures Landau damping, phase mixing, and collisional effects. We are NOT implementing a simplified fluid closure.

The user is an expert plasma physicist familiar with gyrokinetics, Landau damping, and turbulence theory. No basic explanations needed.

## Physics Model

### KRMHD Hierarchy
- **Active (Alfvénic) sector**: 
  - Stream function φ (perpendicular flow)
  - Parallel vector potential A∥ (perpendicular magnetic field)
  - These drive the turbulent cascade
  
- **Passive (slow mode) sector**:
  - Electron density/pressure perturbations n_e, p_e (via Hermite moments)
  - These are advected by Alfvénic turbulence but don't back-react
  - The compressive/slow-mode observables (δn_e, δB∥) are derived from the
    Hermite hierarchies with the kinetic parameters Λ± (thesis; dne_dbpar.cu
    postprocessor in the original GANDALF) rather than evolved as independent
    fields

### Key Equations

```
∂A∥/∂t + {φ, A∥} = -∇∥φ + η∇²A∥
∂n_e/∂t + {φ, n_e} = -∇∥u∥ + Landau damping terms
```
where {f,g} = ẑ·(∇f × ∇g) is the Poisson bracket.

### Landau Closure
- Parallel electron pressure response includes kinetic effects
- Implemented via Hermite representation in v∥ or closure approximation
- Critical for proper damping at k∥v_te ~ ω

### RMHD Ordering and Validity

RMHD is an asymptotic expansion in the small parameter ε:
```
ε ~ δB⊥/B₀  << 1
```

**Ordering hierarchy:**
- δB ~ ε B₀ (magnetic perturbations, first order)
- k∥/k⊥ ~ ε (anisotropic cascade favoring k⊥ >> k∥)

**Physical consequences:**
- Field line wandering: δr⊥ ~ ε Lz (always << Lz in valid RMHD)
- Critical balance: k∥ ~ k⊥^(2/3) in turbulent cascade

### Normalization Convention

**Thesis Convention (Original GANDALF):**
- **Box size**: Lx = Ly = Lz = 1.0 (unit box). Perpendicular lengths are in units of ion
  gyroradius, parallel length is in units of a larger length scale.
- **Alfvén time**: τ_A = Lz/v_A = 1.0 (unit time)
- **Wavenumbers**: k = 2πn for integer mode number n
- **Energy**: Total energy (volume integral), not energy density

**Code Convention (This Implementation):**
- **Box size**: Can be arbitrary (Lx, Ly, Lz)
- **For Orszag-Tang benchmark**: Use Lx = Ly = Lz = 1.0 to match thesis
- **Alfvén time**: τ_A = Lz/v_A (parallel Alfvén crossing time). The normalization fixes
  v_A = 1, so it is not a parameter of any function or config (Issue #233)
- **Wavenumbers**: k = (2π/L) × n for mode number n
- **Energy**: Computed via Parseval's theorem with proper FFT normalization

**Field Normalization:**
- **Magnetic field**: B = B₀ẑ + δB where δB comes from perturbations
  - Perpendicular: δB⊥ = ∇ × (Ψ ẑ) with Ψ = (z⁺ - z⁻)/2
  - Parallel: Bz = 1 (δB∥ is a derived diagnostic, not an evolved field)
- **Field line following**: Requires full B field, so B₀ must be added in real space
- **Important**: Never add constants in Fourier space - only k=0 mode is affected!

## Technical Stack

### Numerical Methods
- **Spatial dimensions**: 3D Fourier spectral (x, y, z) with z ∥ B₀
  - Perpendicular (x,y): Standard 2D FFT with 2/3 dealiasing
  - Parallel (z): 1D FFT for ∂/∂z operations and field line following
  - Grid structure: Nz × Ny × (Nx//2+1) in Fourier space (rfft in x)
- **Parallel velocity**: Hermite moments g_0..g_M; truncation closure for g_(M+1)
  selectable via `closure="zero"` (default, g_(M+1)=0) or `"symmetric"` (g_(M+1)=g_(M-1))
- **Time stepping**:
  - Elsasser z±: integrating factor (exact linear propagation) + Lawson midpoint RK2
  - Hermite g: `scheme="imex_rk222"` (default; ARS(2,2,2), streaming + hyper-collisions
    implicit, advection explicit), `"imex_ars343"` (ARS(3,4,3); z± advanced with the same
    explicit stages; Issue #166) or `"lawson_rk4"`
    (integrating factor + RK4, run in the eigenbasis of the streaming matrix, where
    streaming and advection are both diagonal; Issue #184)
  - `lawson_rk4` and `lawson_rk4_multirate` need real, well-conditioned eigenvectors of T.
    At Λ = 1 with odd M, T is defective, so both raise a ValueError (cond(P) > 1e3;
    Issue #192). Use an IMEX scheme or Λ ≠ 1 there.
  - The explicit stage of `imex_rk222` amplifies advected modes at every dt. It relies on
    hyper-collisions and hyper-resistivity, so dt_cfl alone does not guarantee stability.
  - `imex_ars343` advects z± and g on k_z = 0 stably for dt·ρ ≤ 2√2 without dissipation. Once
    g streams, it also amplifies advected modes at every dt (Issue #200) and relies on
    hyper-collisions and hyper-resistivity, 3 to 17 times less than `imex_rk222` in the worst
    case. docs/numerical_methods.md gives the damping it needs.
  - Memory: when `hermite.advance_in_place(g)` holds, g is advanced in place: `lawson_rk4`
    one slice at a time (`hermite_chunk`), `g_rhs` in groups of eight moments and `imex_solve`
    one k_z plane at a time (Issue #186). On a GPU that is when 14 g-sized buffers exceed the
    device's memory, since in place is about 4 times slower there; on the CPU, above 2^26
    entries. `hermite.HERMITE_IN_PLACE_ENTRIES = <int>` forces an entry threshold. jit reads it
    when it traces a step, so set it before the first step or call `jax.clear_caches()`. In place,
    `imex_rk222` adds its stage-B N_2 into the right-hand side as `g_rhs` makes it (`acc=`), so
    at 256³, M = 64 it peaks at 37.7 GiB on an A100 and fits the default 75% pool of an 80 GB
    GPU. On a B200 at 256³, M = 64 in complex128, in place, `imex_rk222` peaks at 33.8 GiB,
    `imex_ars343` at 50.1 GiB (6.1 copies of g) and `lawson_rk4` at 10.9 GiB.
  - Multi-GPU: `lawson_rk4`, `imex_rk222` and `imex_ars343` take a one-axis
    `jax.sharding.Mesh` (`gandalf_step(mesh=...)`, `StepParams(mesh=...)`; Issue #191). g is
    split along k_z and z± are replicated. `lawson_rk4` makes two all-to-alls of g's size per
    step. The IMEX schemes solve on their own k_z planes and regroup g by moments for each
    advection, so `imex_rk222` makes four and `imex_ars343` eight. On a mesh the IMEX schemes
    run all at once and raise when a share of g would need the in-place path. This cuts wall
    time, not cost. See docs/multi_gpu_slices.md.
  - Multirate: `scheme="lawson_rk4_multirate"` (krmhd/multirate.py; Issue #191) steps z± at
    their own Courant limit (`compute_cfl_timestep(mode="multirate")`) and each slice with
    its own number of Lawson-RK4 substeps, Φ and Ψ interpolated in time. About 2× cheaper
    at M = 64; needs hyper-resistivity. See docs/multirate_slices_study.md.
- **Poisson solver**: k²φ = ∇²⊥A∥ in Fourier space
- **Field line following**: Requires full 3D for interpolation across z-planes

## Code Architecture

### Design Principles
1. **Physics transparency**: Variable names match physics notation
2. **UV for package management**: Use uv for package management and/or running ad hoc
scripts
3. **Commit quick**: Commit logical changes quickly and often to ensure there are
checkpoints to return to.

## Implementation Guidelines

### Spectral Operations
- Maintain reality condition: `f(-k) = f*(k)`
- Apply dealiasing after EVERY nonlinear operation
- Use rfftn/irfftn for 3D real fields to save memory (rfft in x-direction only)
- Preserve ∇·B = 0 constraint (automatically satisfied with spectral methods)

### Performance Targets
- 128³ resolution should run efficiently on M1 Pro (matches original GANDALF)

### Energy Conservation
- Alfven energy E = E_magnetic + E_kinetic
- GANDALF formulation conserves perpendicular gradient energy exactly
- Inviscid (η=0) runs: ~0.0086% relative error (200× better than simplified formulation)
- Viscous (η>0) runs: Exponential energy decay E(t) = E₀ exp(-2ηk⊥²t)
- Monitor energy with diagnostics.EnergyHistory for tracking E(t)

### Hyper-dissipation (Issue #28)

Hyper-dissipation operators provide selective damping of small-scale modes while preserving large-scale turbulent dynamics. This is critical for preventing spectral pile-up at grid Nyquist scales without over-dissipating the inertial range.

**Physics:**
- **Standard dissipation** (r=1): -η∇²⊥ ~ -ηk⊥² (uniform damping across scales)
- **Hyper-dissipation** (r>1): -η∇^(2r)⊥ ~ -ηk⊥^(2r) (concentrated at high-k)
- **Hyper-collisions** (n>1): -νm^n for Hermite moments (damps high-m modes)
  - **IMPORTANT**: Uses m^n (not m^(2n)) to match original GANDALF alpha_m parameter
  - Spatial hyper-dissipation uses k^(2r) because ∇² ~ k², but moment collisions use m^n directly

**Normalized Dissipation (Matching Original GANDALF):**
This implementation uses **normalized hyper-dissipation** matching the original GANDALF:
- **Resistivity**: exp(-η·(k⊥²/k⊥²_max)^r·dt) instead of exp(-η·k⊥^(2r)·dt)
- **Collisions**: exp(-ν·(m/M)^n·dt) instead of exp(-ν·m^n·dt)
  - Original GANDALF: alpha_m parameter (typically 3, default 2)
  - JAX implementation: hyper_n parameter (same exponent, no factor of 2)

**Key advantages:**
- **Resolution-independent constraints**: η·dt < 50 and ν·dt < 50 (independent of N, M, r, n!)
- **Practical parameter range**: η ~ 0.5-1.0, ν ~ 0.5-1.0 (matching thesis)
- **High-order overflow-safe**: r=4, r=8 satisfy overflow constraint at ANY resolution
- **No overflow issues**: Normalized dissipation rate at k_max or M is simply the coefficient
- **IMPORTANT**: Overflow safety ≠ numerical stability. High-order (r≥4) may require
  additional parameter tuning or exhibit instabilities in forced turbulence (see Issue #82)

**Implementation details:**
- **Hyper-resistivity**: Applied via multiplicative factor exp(-η·(k⊥²/k⊥²_max)^r·dt) to z± in Fourier space
  - Normalization by k⊥²_max at 2/3 dealiasing boundary (matches damping_kernel.cu:50)
  - idxmax = (Nx-1)//3, idymax = (Ny-1)//3 following original GANDALF
- **Hyper-collisions**: Applied via multiplicative factor exp(-ν·(m/M)^n·dt) to Hermite moments (m≥2)
  - Normalization by M (max moment) matching timestep.cu:111 (alpha_m parameter)
  - Exponent is n (not 2n) to match original GANDALF directly
  - m=0,1 exempt (conserves particles and momentum)
- **Reality condition**: Preserved (dissipation factors are real and uniform across modes)
- **Energy conservation**: Modified to E(t) = E₀·exp(-2η⟨(k⊥²/k⊥²_max)^r⟩·t) for hyper-viscous decay
- **References**:
  - Original GANDALF: damping_kernel.cu:50 (resistivity), timestep.cu:111 (collisions)
  - This implementation: `_gandalf_step_lawson_rk4_jit` / `_gandalf_step_imex222_jit` /
    `_gandalf_step_imex343_jit` in timestepping.py

## Critical Checks
- Slow modes must remain passive (no spurious coupling)
- Phase mixing in v∥ (if using Hermite representation)
- CFL condition: dt < min(dx/v_A, dx²/η)

## Common Pitfalls

1. **Hermite truncation**: Need enough moments to resolve Landau resonance
2. **Dealiasing**: Forgetting it causes spurious energy growth
3. **Parallel gradient**: ∇∥ = ik∥ only valid for periodic boundary conditions
4. **Initial conditions**: Must satisfy ∇·B = 0 and reality conditions
5. **Slow mode coupling**: Any back-reaction indicates coding error
6. **Hermitian symmetry on kx=0/Nyquist planes**: When setting entries directly in Fourier space (forcing, initial conditions), the kx=0 and kx=Nyquist planes need Hermitian pairs f(kx,-ky,-kz) = f*(kx,ky,kz). Taking the real part of each entry is NOT enough. Use `spectral.enforce_hermitian(field, Nx)` (works on [Nz, Ny, Nx//2+1] and Hermite [..., M+1] arrays) or `physics.enforce_hermitian_state(state)`, and check with `spectral.anti_hermitian_fraction`. The projection halves the expected power of independent draws on those planes, so rescale if the kx=0 modes must match the kx>0 spectrum. irfftn silently drops the anti-Hermitian part, but it stays in the Fourier state and pollutes diagnostics (Issues #156, #165). `io.load_checkpoint` removes it from old checkpoints with a warning (`enforce_hermitian=False` opts out).
7. **Batched inverse FFTs on a GPU**: one `jnp.fft.irfftn` call whose real output has 2³¹ or more entries returns wrong but finite values on a GPU, such as 16 slices of 512³ (Issue #219, measured on JAX 0.9.1 in complex64 and complex128). The forward transform is right. Inverse-transform a batch of 3D fields with `spectral.irfftn_batched`, which splits it below that size. A `jax.vmap` over fields hides the batch from it, so map field-wise FFT code with `jax.lax.map` instead (`diagnostics.hermite_flux`).

## Reference Parameters
Typical astrophysical parameters:
- β (plasma beta): 0.01 - 100
- τ (T_i/T_e): 1 - 10
- Resolution: 128³ to 512³ (3D spatial grid)

### Note on k∥ Independence
For straight, uniform B₀ = B₀ẑ, different k∥ modes evolve independently through the
perpendicular Poisson bracket {f,g} = ẑ·(∇⊥f × ∇⊥g). However, we use full 3D grids for:
1. **Field line following**: Interpolation across z-planes couples k∥ modes
2. **Parallel structure**: Track energy distribution in k∥ space
3. **Initial conditions**: Allow z-dependent structures (wave packets, etc.)
4. **Landau physics**: Need k∥ distribution for proper kinetic damping

## Agent skills

### Issue tracker

Issues live in GitHub Issues for anjor/gandalf, managed with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default triage labels, under their default names: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root, created only when needed. See `docs/agents/domain.md`.
