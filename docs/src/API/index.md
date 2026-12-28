# API reference

The reference is split by source folder, mirroring `src/` (see
[Code architecture](@ref) for what each folder is responsible for). Each page has
one section per file, and each section lists every docstring defined in that file.

| Page                                       | Folder                    | Contents                                                     |
|:-------------------------------------------|:--------------------------|:-------------------------------------------------------------|
| [Fluid domain](@ref api-fluid)             | `src/fluid_domain/`       | Eulerian grids, fluid operators, Poisson solvers             |
| [Body domain](@ref api-body)               | `src/body_domain/`        | Lagrangian markers, prescribed bodies, structural models     |
| [Interface coupling](@ref api-coupling)    | `src/interface-coupling/` | Delta functions, interpolation / spreading, redistribution   |
| [Problem setup and state](@ref api-init)   | `src/init/`               | Formulations, `IBProblem`, couplers, `CNAB`, solver state    |
| [Time stepping](@ref api-time)             | `src/time_stepping/`      | `step!`, CNAB stages, assembly operators                     |
| [Post-processing](@ref api-post)           | `src/post_proc/`          | Surface forces, checkpoints                                  |
| [Case files](@ref api-config)              | `src/config/`             | `load_case`, `build_case`, `run_case`                        |
| [Utilities](@ref api-utils)                | `src/utils/`              | FFTs, offset tuples, kernels, array pools, preconditioners   |

## Main entry points

The functions most users need:

| Task                              | Function                                                       |
|:----------------------------------|:---------------------------------------------------------------|
| Run a case file                   | [`run_case`](@ref Immersa.run_case)                            |
| Parse / validate a case file      | [`load_case`](@ref Immersa.load_case)                          |
| Build the problem from a case     | [`build_case`](@ref Immersa.build_case), [`build_solver`](@ref Immersa.build_solver) |
| Define a problem in Julia         | [`Grid`](@ref Immersa.Grid), [`StaticBody`](@ref Immersa.StaticBody), [`UniformFlow`](@ref Immersa.UniformFlow), [`IBProblem`](@ref Immersa.IBProblem) |
| Build the integrator              | [`CNAB`](@ref Immersa.CNAB)                                    |
| Advance in time                   | [`step!`](@ref Immersa.step!)                                  |
| Body forces                       | [`surface_force!`](@ref Immersa.surface_force!), [`surface_force_sum`](@ref Immersa.surface_force_sum) |

## Module

```@docs
Immersa.Immersa
```
