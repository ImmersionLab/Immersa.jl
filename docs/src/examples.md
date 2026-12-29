# Examples

Each example is a folder in
[`examples/`](https://github.com/ImmersionLab/Immersa.jl/tree/main/examples)
with a `case.toml` case file. Every key is documented in
[`examples/case_template.toml`](https://github.com/ImmersionLab/Immersa.jl/blob/main/examples/case_template.toml),
which is also the starting point for a new case (see [Case files](@ref)).

| Case                       | Dim | Formulation | Description                                                           |
|:---------------------------|:---:|:------------|:----------------------------------------------------------------------|
| `cylinder_Re200`           | 2D  | FastIBPM    | Static cylinder in a freestream, Re = 200 (vortex shedding)           |
| `cylinder_Re40`            | 2D  | FastIBPM    | Static cylinder, Re = 40 (steady wake)                                |
| `cylinder_Re40_PV`         | 2D  | IBPM        | Same as above, primitive variables                                    |
| `cylinder_Re40_IMAP`       | 2D  | IMAP        | Static cylinder, Re = 40, manifold projection, compact uniform grid   |
| `cylinder_Re40_IMAP_stretched` | 2D | IMAP     | Same as above, far-field stretched grid                               |
| `moving_cylinder_Re40`     | 2D  | FastIBPM    | Impulsively started cylinder translating through fluid at rest       |
| `moving_cylinder_Re40_PV`  | 2D  | IBPM        | Same as above, primitive variables                                    |
| `flag`                     | 2D  | FastIBPM    | Flexible flag in a freestream (strongly coupled FSI)                  |
| `naca0012`                 | 2D  | FastIBPM    | Rigid NACA 0012 airfoil in a freestream                               |
| `plate`                    | 2D  | FastIBPM    | Rigid flat plate in a freestream                                      |
| `plate_actuation`          | 2D  | FastIBPM    | Rigid plate with a prescribed surface velocity (`actuation.jl`)       |
| `osc_plate`                | 2D  | FastIBPM    | Oscillating rigid plate                                               |
| `tandem_airfoils`          | 2D  | FastIBPM    | Two airfoils in tandem                                                |
| `sphere_Re100`             | 3D  | FastIBPM    | Static sphere, Re = 100                                               |
| `moving_sphere_Re100`      | 3D  | FastIBPM    | Translating sphere, Re = 100                                          |

Check the `[solver] formulation` key of each `case.toml` for the formulation it uses.

## Running a case

From the repository root:

```bash
bin/immersa --check examples/cylinder_Re200/case.toml   # validate + setup summary, no run
bin/immersa examples/cylinder_Re200/case.toml           # run
```

`bin/immersa` uses 8 Julia threads by default; set `JULIA_NUM_THREADS` to change it
(`JULIA_NUM_THREADS=auto` uses every core). The same run from the REPL:

```julia
using Immersa
run_case("examples/cylinder_Re200/case.toml")
```

## Walk-through: cylinder at Re = 200

The whole simulation is described by `examples/cylinder_Re200/case.toml`:

- `[flow]` sets `Re = 200` and a unit freestream along `x`. Since the freestream has
  two components, the case is 2D.
- `[grid]` defines a uniform multi-domain grid: the finest level covers the cylinder
  and the near wake, and each coarser level doubles the extent.
- `[[body]]` is a circle of radius 0.5. Its markers are spaced `2h` apart, `h` being
  the finest grid step.
- `[solver]` picks the formulation, the time step and the final time.
- `[initial_condition]` adds a small vorticity blob upstream of the cylinder so that
  shedding starts quickly instead of waiting for round-off to break the symmetry.
- `[reference]` sets the velocity and length used for the force coefficients, and
  `[output]` how often forces and snapshots are written.

Internally, [`run_case`](@ref Immersa.run_case) calls
[`load_case`](@ref Immersa.load_case) (parse and validate),
[`build_case`](@ref Immersa.build_case) (grid, bodies, problem) and
[`build_solver`](@ref Immersa.build_solver) (the [`CNAB`](@ref Immersa.CNAB)
integrator), then calls [`step!`](@ref Immersa.step!) until `t_final`. You can make
the same calls yourself if you want to drive the time loop from Julia:

```julia
using Immersa
setup = build_case("examples/cylinder_Re200/case.toml")
sol   = build_solver(setup)
for _ in 1:1000
    step!(sol)
end
surface_force_sum(sol)   # total force on the body
```

## Output

Each run writes to the `output/` folder next to its `case.toml`:

| File                 | Contents                                                              |
|:---------------------|:----------------------------------------------------------------------|
| `history.csv`        | forces and force coefficients per body (and total), every `history_every` steps |
| `solution.h5`        | force history, body markers and field snapshots (vorticity, velocity, …) |
| `restart_<step>.bin` | checkpoints written every `restart_every` steps, for `[solver] restart_from` |
| `case.toml`          | a copy of the case file that produced the run                         |

The full layout of `solution.h5` is described at the top of `src/config/output.jl`.

## Post-processing in ParaView

The scripts in `examples/post_proc` convert `solution.h5` into files that
[ParaView](https://www.paraview.org/) can open. They are written to `output/paraview/`.

```bash
julia --project=examples -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'   # once
julia --project=examples examples/post_proc/fluid_time_series.jl examples/cylinder_Re200/output/solution.h5
julia --project=examples examples/post_proc/body_time_series.jl  examples/cylinder_Re200/output/solution.h5
```
