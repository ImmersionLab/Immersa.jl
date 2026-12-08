# [Time stepping](@id api-time)

`src/time_stepping/` advances a [`CNAB`](@ref Immersa.CNAB) solution in time with the
Crank–Nicolson / Adams–Bashforth scheme. See
[Anatomy of a time step](@ref) for the call sequence.

```
time_stepping/
├── assembly_ops.jl
└── cnab.jl
```

## Assembly operators

**`time_stepping/assembly_ops.jl`**: the operator-level building blocks, organized by
formulation.

- `FastIBPM`: `Ainv` (spectral inverse of the implicit viscous operator) and the
  body-coupling operators `B_inverse_rigid`, `B_rigid_mul!` and `B_deform_mul!`.
- `IBPM`: `Ainv!` (truncated-Taylor approximation `Bᴺ ≈ A⁻¹`), `Q_mul!` and
  `QT_mul!` (`Q = [G Eᵀ]`), and `B_mul!` (`B = QᵀBᴺQ`, the left-hand side of the
  modified Poisson equation).

```@autodocs
Modules = [Immersa]
Pages   = ["time_stepping/assembly_ops.jl"]
```

## CNAB stepping

**`time_stepping/cnab.jl`**: [`step!`](@ref Immersa.step!) and the stages it runs:
prediction, coupling and projection, followed by velocity recovery. Each stage
dispatches on the formulation, and on the grid type for `IBPM`.

```@autodocs
Modules = [Immersa]
Pages   = ["time_stepping/cnab.jl"]
```
