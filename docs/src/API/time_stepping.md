# [Time stepping](@id api-time)

`src/time_stepping/` advances a [`CNAB`](@ref Immersa.CNAB) solution in time with the
Crank–Nicolson / Adams–Bashforth scheme. See
[Anatomy of a time step](@ref) for the call sequence.

```
time_stepping/
├── ops_common.jl
├── ops_fastibpm.jl
├── ops_ibpm.jl
├── ops_imap.jl
├── cnab_common.jl
├── cnab_fastibpm.jl
├── cnab_ibpm.jl
└── cnab_imap.jl
```

The `ops_*.jl` files hold the operator-level building blocks and the `cnab_*.jl` files
the stages of a time step, with one pair of files per formulation.

## Shared operators

**`time_stepping/ops_common.jl`**: the diffusion coefficient, the `Ainv` entry point, and the
haloed velocity fields and mass division used by both primitive-variable formulations.

```@autodocs
Modules = [Immersa]
Pages   = ["time_stepping/ops_common.jl"]
```

## FastIBPM operators

**`time_stepping/ops_fastibpm.jl`**: `Ainv` (spectral inverse of the implicit viscous
operator) and the body-coupling operators `B_inverse_rigid`, `B_rigid_mul!` and
`B_deform_mul!`.

```@autodocs
Modules = [Immersa]
Pages   = ["time_stepping/ops_fastibpm.jl"]
```

## IBPM operators

**`time_stepping/ops_ibpm.jl`**: `Ainv!` (truncated-Taylor approximation `Bᴺ ≈ A⁻¹`),
`Q_mul!` and `QT_mul!` (`Q = [G Eᵀ]`), and `B_mul!` (`B = QᵀBᴺQ`, the left-hand side of
the modified Poisson equation).

```@autodocs
Modules = [Immersa]
Pages   = ["time_stepping/ops_ibpm.jl"]
```

## IMAP operators

**`time_stepping/ops_imap.jl`**: the constraint projector `ManifoldProjection` and
`P_mul!`, the projected viscous inverse `Ainv_IMAP!`, and the pressure operators
`G_mul!`, `GT_mul!` and `B_mul!` (`B = GᵀBᴺPG`).

```@autodocs
Modules = [Immersa]
Pages   = ["time_stepping/ops_imap.jl"]
```

## Stepping: shared part

**`time_stepping/cnab_common.jl`**: [`step!`](@ref Immersa.step!), the clock, the
Adams–Bashforth coefficients, and the stage entry points that dispatch on the formulation.

```@autodocs
Modules = [Immersa]
Pages   = ["time_stepping/cnab_common.jl"]
```

## Stepping: FastIBPM

**`time_stepping/cnab_fastibpm.jl`**: prediction, coupling (rigid and FSI) and
projection, then the multi-domain velocity recovery.

```@autodocs
Modules = [Immersa]
Pages   = ["time_stepping/cnab_fastibpm.jl"]
```

## Stepping: IBPM

**`time_stepping/cnab_ibpm.jl`**: prediction, coupling and projection in primitive
variables, on uniform and stretched grids.

```@autodocs
Modules = [Immersa]
Pages   = ["time_stepping/cnab_ibpm.jl"]
```

## Stepping: IMAP

**`time_stepping/cnab_imap.jl`**: prediction, pressure solve, correction and force
recovery, on uniform and stretched grids. Static bodies only.

```@autodocs
Modules = [Immersa]
Pages   = ["time_stepping/cnab_imap.jl"]
```
