# Immersa.jl

*Immersa.jl* is a Julia package that implements immersed boundary methods for the
numerical solution of strongly coupled fluid–structure interaction (FSI) problems
governed by the incompressible Navier–Stokes equations.

## Features

- **Three formulations**, selected per problem with a formulation tag:
  - [`FastIBPM`](@ref Immersa.FastIBPM): streamfunction–vorticity, with a
    multi-domain far-field and FFT-based Poisson solves
    ([Colonius & Taira, 2008](https://doi.org/10.1016/j.cma.2007.08.014)).
  - [`IBPM`](@ref Immersa.IBPM): primitive variables (velocity–pressure), on a
    uniform or stretched grid
    ([Taira & Colonius, 2007](https://doi.org/10.1016/j.jcp.2007.03.005)).
  - [`IMAP`](@ref Immersa.IMAP): primitive variables, with no-slip enforced by
    projection instead of a boundary force. Static bodies only for now.
- **Static, prescribed-motion and deformable bodies.** Prescribed deformations
  work in 2D and 3D. Strongly coupled FSI
  ([Goza & Colonius, 2017](https://doi.org/10.1016/j.jcp.2017.02.027)) is
  currently limited to 2D.
- **Several structural models:** geometrically nonlinear beams, lumped
  spring–mass chains and Gaussian membranes, plus extension points for your own.
- **Case files:** a full simulation can be set up in a single `case.toml` and run
  from the shell, with no Julia code needed. See [Case files](@ref).
- **CPU and GPU** execution through
  [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl).

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/ImmersionLab/Immersa.jl")
```

## Quick start

From a clone of the repository:

```bash
bin/immersa --check examples/cylinder_Re200/case.toml   # validate and print a summary
bin/immersa examples/cylinder_Re200/case.toml           # run
```

or from Julia:

```julia
using Immersa
run_case("examples/cylinder_Re200/case.toml")
```

Results are written to `examples/cylinder_Re200/output/`. See [Examples](@ref) for
the other cases and for post-processing in ParaView.

## Where to go next

| If you want to…                                   | Read                       |
|:--------------------------------------------------|:---------------------------|
| set up and run a simulation                       | [Case files](@ref)         |
| see which ready-made cases exist                  | [Examples](@ref)           |
| understand how `src/` is organized                | [Code architecture](@ref)  |
| look up a type or function                        | [API reference](@ref)      |

## References

- Taira, K., & Colonius, T. (2007). An immersed boundary method for incompressible
  flows using primitive variables. *J. Comput. Phys.*, 225(2).
- Colonius, T., & Taira, K. (2008). A fast immersed boundary method using a nullspace
  approach and multi-domain far-field boundary conditions. *Comput. Methods Appl.
  Mech. Eng.*, 197(25–28).
- Goza, A., & Colonius, T. (2017). A strongly-coupled immersed-boundary method for
  thin elastic structures. *J. Comput. Phys.*, 336.
