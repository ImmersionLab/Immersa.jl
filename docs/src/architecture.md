# Code architecture

This page explains how `src/` is organized: what each folder is responsible for,
how the pieces fit together, and the path a single time step takes through the
code. The [API reference](@ref) follows the same layout, with one page per folder.

## Folder layout

```
src/
├── Immersa.jl               module definition, exports, include order
├── utils/                   self-contained helpers (no dependency on the solver)
│   ├── fft_r2r.jl           real-to-real FFTs (DST/DCT) on CPU and GPU
│   ├── offset_tuples.jl     tuples indexed from an arbitrary offset
│   ├── utilities.jl         vector helpers, @loop kernel macro, logging
│   ├── array_pools.jl       reusable scratch memory
│   └── preconditioner.jl    preconditioners for the CG coupling solve
├── fluid_domain/            the Eulerian side: grids and fluid operators
│   ├── eulerian_grid.jl     staggered grid, locations, coordinates, allocators
│   └── fluid_ops/
│       ├── kinematic_ops.jl     curl, rot, nonlinear, divergence, gradient, Laplacian
│       ├── laplacian_solver.jl  spectral (FFT) Poisson solver
│       ├── multi_domain.jl      multi-level coarsen / interpolate / Poisson driver
│       └── stretched_domain.jl  StretchedGrid and its metric-aware operators (IBPM, IMAP)
├── body_domain/             the Lagrangian side: bodies and structural models
│   ├── lagrangian_grid.jl   AbstractBody, BodyPoints (marker container)
│   └── body_ops/
│       ├── prescribed_bodies.jl    static and prescribed-motion bodies
│       ├── structural_bodies.jl    geometrically nonlinear beam (FSI)
│       ├── spring_mass_bodies.jl   lumped spring-mass chain
│       ├── membrane_kinematics.jl  Gaussian-membrane geometry
│       └── membrane_bodies.jl      spring-mass + membrane composed body
├── interface-coupling/      the link between the two sides
│   ├── interface_coupling.jl    delta functions, Reg, interpolation E / spreading Eᵀ
│   └── force_redistribution.jl  f ↔ f̃ conversion and redistribution
├── init/                    problem definition and solver construction
│   ├── problems.jl          formulations, IBProblem, couplers, the CNAB struct
│   └── state.jl             formulation-specific unknowns (FastIBPMState, IBPMState, IMAPState)
├── time_stepping/           advancing the solution in time
│   ├── ops_common.jl        operators shared by several formulations
│   ├── ops_fastibpm.jl      operator building blocks (A⁻¹, B, Q, P), one file
│   ├── ops_ibpm.jl            per formulation
│   ├── ops_imap.jl
│   ├── cnab_common.jl       step!, the clock, and the generic stage entry points
│   ├── cnab_fastibpm.jl     the stages of a time step, one file per formulation
│   ├── cnab_ibpm.jl
│   └── cnab_imap.jl
├── post_proc/
│   └── post_proc.jl         surface forces, checkpoint save / load!
└── config/                  case files (case.toml → running simulation)
    ├── schema.jl            parse and validate the TOML into a CaseConfig
    ├── geometry.jl          marker generators (cylinder, plate, NACA, sphere, file)
    ├── motion.jl            built-in and user-defined prescribed motions
    ├── builders.jl          CaseConfig → grid, bodies, IBProblem, CNAB
    ├── output.jl            history.csv, solution.h5, restarts
    └── driver.jl            run_case and the `bin/immersa` entry point
```

## Responsibilities

**`utils/`** contains generic building blocks that know nothing about immersed
boundaries. `fft_r2r`, `offset_tuples`, `utilities` and `array_pools` are
submodules. The `@loop` macro in `utilities.jl` is how every grid kernel is written,
and it is what lets the same code run on CPU and GPU.

**`fluid_domain/`** is everything that lives on the Eulerian grid. `eulerian_grid.jl`
defines the staggered grid, *where* each quantity lives on it (`Loc_u`, `Loc_ω`,
`Loc_p`) and the index ranges. The `fluid_ops/` files act on fields defined on that
grid. The spectral Laplacian and the multi-domain solver serve the
streamfunction–vorticity path. The forward stencils and the stretched grid serve the
primitive-variable path.

**`body_domain/`** is everything that lives on the Lagrangian markers. Every body is
an `AbstractBody`. It can be prescribed (`StaticBody`, `MovingBody`) or structural
(`AbstractStructuralBody`). Structural models implement a common interface (mass,
stiffness, internal force, how structure displacements map to marker positions), so
a new model plugs into the FSI coupler without changes elsewhere.

**`interface-coupling/`** connects the two domains. The `Reg` operator stores the
discrete delta-function weights, used to interpolate grid velocity onto the markers
(`E`) and to spread marker forces onto the grid (`Eᵀ`). It is split in two files
only because of include order: `Reg` must exist before `CNAB` is defined, and the
redistribution helpers dispatch on `CNAB`.

**`init/`** assembles a problem. An [`IBProblem`](@ref Immersa.IBProblem) groups the
grid, the body, the Reynolds number, the freestream and the formulation tag.
[`CNAB`](@ref Immersa.CNAB) is the time integrator built from it. It holds the
clock, the coupler and the memory pools, and keeps the formulation-specific unknowns
in `sol.state`, defined in `state.jl`.

**`time_stepping/`** advances the solution. The `cnab_*.jl` files hold
the stepping logic and the `ops_*.jl` files the operators it needs (viscous inverse
`A⁻¹`, coupling operator `B`, `Q = [G Eᵀ]`, the IMAP projector `P`). Each formulation
has its own pair of files, and the `*_common.jl` files hold what they share.

**`post_proc/`** recovers physical surface forces from the solver state and
reads/writes binary checkpoints.

**`config/`** is the user-facing layer. It turns a `case.toml` into the objects
above and runs them. It only uses the public constructors of the other folders, so
everything a case file can do can also be done from a Julia script.

## Formulations

The formulation is a type tag stored in `IBProblem`, and most solver functions
dispatch on it:

| Tag                                | Unknowns              | Poisson solve               | Grids                    |
|:-----------------------------------|:----------------------|:----------------------------|:-------------------------|
| [`FastIBPM`](@ref Immersa.FastIBPM) | vorticity ω, streamfunction ψ | FFT, multi-domain    | uniform `Grid`           |
| [`IBPM`](@ref Immersa.IBPM)         | velocity q, pressure φ | CG on `B = QᵀBᴺQ`          | `Grid` or `StretchedGrid` |
| [`IMAP`](@ref Immersa.IMAP)         | velocity q, pressure φ | CG on `B = GᵀBᴺPG`         | `Grid` or `StretchedGrid` |

[`IMAP`](@ref Immersa.IMAP) (Interface Manifold Aware Projection) does not solve for a
boundary force. The projector `P = I - R(RᵀR)⁻¹Rᵀ` keeps the velocity on the no-slip
manifold `Rᵀu = 0`, so the iterative solve involves the pressure only, and the force is
recovered afterwards. `P` is built once from the body geometry, so `IMAP` supports
**static bodies only** for now: prescribed motion and FSI raise an error.

## Anatomy of a time step

[`step!`](@ref Immersa.step!) advances the clock and dispatches on the formulation:

```
step!(sol)
 └─ _step!(sol, formulation)
     ├─ prediction_step!   advection (Adams–Bashforth 2) + diffusion (Crank–Nicolson)
     ├─ coupling_step!     solve for the body force enforcing no-slip on the markers
     │                     (B⁻¹ from coupling_Binv: precomputed Cholesky for a static
     │                      body with FastIBPM, iterative CG/BiCGStab otherwise;
     │                      for structural bodies, the implicit FSI iteration
     │                      of Goza & Colonius, 2017)
     ├─ projection_step!   remove the body-force contribution from the predicted field
     └─ apply_vorticity!   (FastIBPM) ∇²ψ = −ω on all levels, then u = ∇×ψ
        recover_velocity!  (IBPM)     velocity from the projected q
```

`IMAP` runs its own sequence, since it has no force to solve for:

```
step!(sol)
 └─ _step!(sol, ::IMAP)
     ├─ prediction_step!   as above, with the momentum terms projected by P
     ├─ pressure_step!     solve for the pressure enforcing incompressibility (CG)
     ├─ correction_step!   subtract the projected pressure gradient
     ├─ recover_force!     boundary force, from what the projections removed (output only)
     └─ recover_velocity!  velocity from the corrected q
```

On a `StretchedGrid`, the `IBPM` stages are replaced by their metric-aware
counterparts in `cnab_ibpm.jl` (`_prediction_stretched!`, and so on), and the `IMAP`
stages by the `StretchedGrid` methods in `cnab_imap.jl`.

## Include order

`Immersa.jl` includes the files in dependency order. Two constraints are worth
knowing before moving code:

1. `interface-coupling/interface_coupling.jl` and `utils/preconditioner.jl` come
   **before** `init/problems.jl`, because the `CNAB` struct has type parameters
   bound by `Reg` and `AbstractPreconditioner`.
2. `init/state.jl`, `interface-coupling/force_redistribution.jl` and everything in
   `time_stepping/` come **after** `init/problems.jl`, because they dispatch on `CNAB`.

## Writing docstrings

The API pages are built with `@autodocs` blocks filtered by source file. A docstring
added to any file in `src/` therefore appears on its folder's page automatically.
Two rules:

- The docstring must sit **directly** above the definition. A blank line or a `#`
  comment between the closing `"""` and the code detaches it, and Julia drops it
  silently. Put `# TODO` notes above the docstring instead.
- A new **file** needs a new section on its folder's page in `docs/src/API/`.
