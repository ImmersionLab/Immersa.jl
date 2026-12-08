# [Case files](@id api-config)

`src/config/` turns a `case.toml` into a running simulation. It is the user-facing
layer, and it uses only the public constructors of the other folders. For the format
of the file itself, see the [Case files](@ref) guide.

```
config/
├── schema.jl     parse + validate      case.toml   → CaseConfig
├── geometry.jl   marker generators     shape keys  → (x, ds)
├── motion.jl     prescribed motion     [body.motion] → updater
├── builders.jl   object construction   CaseConfig  → CaseSetup → CNAB
├── output.jl     results on disk       history.csv, solution.h5, restarts
└── driver.jl     end-to-end run        run_case, bin/immersa
```

The pipeline:

```
run_case(path)
 ├─ load_case(path)      → CaseConfig   every key checked, defaults filled in
 ├─ build_case(cfg)      → CaseSetup    grid, bodies, IBProblem, output layout
 ├─ build_solver(setup)  → CNAB         + initial condition, + restart file
 └─ time loop: step!, write history / snapshots / restarts
```

## Parsing and validation

**`config/schema.jl`**: reads the TOML and checks every key: its type, the allowed
values, whether it is required, and unknown keys, with a "did you mean" suggestion
for typos. The result is a [`CaseConfig`](@ref Immersa.CaseConfig), a plain tree of
named tuples with all defaults filled in. Angles are converted from degrees to
radians here. Any problem raises a
[`CaseConfigError`](@ref Immersa.CaseConfigError) that names the section and the key.

```@autodocs
Modules = [Immersa]
Pages   = ["config/schema.jl"]
```

## Geometry

**`config/geometry.jl`**: marker generators for the `shape` key: cylinder, plate,
NACA 4-digit airfoil, sphere, or points read from a file. Each one returns the
marker positions and quadrature weights. The marker spacing is `spacing × h`.

```@autodocs
Modules = [Immersa]
Pages   = ["config/geometry.jl"]
```

## Motion

**`config/motion.jl`**: builds the updater that moves a body's markers each step,
either from a built-in rigid motion (`translate`, `oscillate`, `pitch_heave`) or
from a user Julia file defining `rigid_motion`, `motion!` or `surface_velocity!`.

```@autodocs
Modules = [Immersa]
Pages   = ["config/motion.jl"]
```

## Builders

**`config/builders.jl`**: creates the backend, grid, bodies and
[`IBProblem`](@ref Immersa.IBProblem) from a `CaseConfig`
([`build_case`](@ref Immersa.build_case)), then the integrator
([`build_solver`](@ref Immersa.build_solver)).

```@autodocs
Modules = [Immersa]
Pages   = ["config/builders.jl"]
```

## Output

**`config/output.jl`**: writes the results of a case run. Files are created in the
case's `output/` folder:

| File                 | Contents                                                       |
|:---------------------|:---------------------------------------------------------------|
| `history.csv`        | forces and coefficients per body and in total                  |
| `solution.h5`        | body markers, force history, field snapshots (layout at the top of the source file) |
| `restart_<step>.bin` | checkpoints, read back with `[solver] restart_from`             |
| `case.toml`          | copy of the input                                              |

The functions in this file are internal and have no docstrings.

## Driver

**`config/driver.jl`**: [`run_case`](@ref Immersa.run_case) runs a case end to end,
and `Immersa.main` is the entry point used by `bin/immersa`.

```@autodocs
Modules = [Immersa]
Pages   = ["config/driver.jl"]
```
